//! HTTP request body: zero-copy parsing, chunked decoding, and streaming.
//!
//! Two modes of operation:
//!
//! - **Complete buffer** — use [`RequestBody::parse`] when the full body is
//!   already in memory (e.g. after [`Request::parse`](crate::request::Request::parse)).
//! - **Streaming** — use [`ReadRequest::stream_body_to`](crate::request::ReadRequest::stream_body_to)
//!   to pipe decoded body data from a reader to any [`Write`](std::io::Write)
//!   destination (file, `Vec<u8>`, `io::sink()`, etc.). No caller-managed
//!   body buffer required.
//!
//! # Complete-buffer example
//!
//! ```
//! use xocomil::body::{BodyKind, RequestBody};
//!
//! let mut buf = *b"5\r\nhello\r\n0\r\n\r\n";
//! let body = RequestBody::parse(&mut buf, BodyKind::Chunked).unwrap();
//! assert_eq!(body.data(), b"hello");
//! ```
//!
//! # Streaming example
//!
//! ```
//! use xocomil::request::Request;
//!
//! let raw = b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\n\r\nhello";
//! let mut buf = [0u8; 1024];
//! let rr = Request::<32>::read(&raw[..], &mut buf).unwrap();
//!
//! let mut body = Vec::new();
//! rr.stream_body_to(&mut &b""[..], &mut body).unwrap();
//! // (In practice the reader would be the TcpStream, not &b""[..])
//! ```

use std::fmt;
use std::io::{self, Read, Write};

use crate::bytes::ByteSearch;

// ---------------------------------------------------------------------------
// BodyKind
// ---------------------------------------------------------------------------

/// How the request body is framed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyKind {
    /// No body expected.
    None,
    /// Body with a known byte length (Content-Length header).
    ContentLength(u64),
    /// Chunked transfer encoding.
    Chunked,
}

// ---------------------------------------------------------------------------
// BodyError
// ---------------------------------------------------------------------------

/// Errors that can occur during body reading or chunked decoding.
#[derive(Debug)]
pub enum BodyError {
    /// An I/O error from the underlying reader or writer.
    Io(io::Error),
    /// The body exceeds the provided buffer size.
    BodyTooLarge,
    /// The connection closed before the complete body was received.
    UnexpectedEof,
    /// A chunk size line contains invalid hex digits.
    InvalidChunkSize,
    /// Chunked encoding is structurally invalid (missing CRLF, etc.).
    MalformedChunkedEncoding,
}

impl fmt::Display for BodyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::BodyTooLarge => write!(f, "body exceeds buffer size"),
            Self::UnexpectedEof => write!(f, "connection closed before body complete"),
            Self::InvalidChunkSize => write!(f, "invalid chunk size"),
            Self::MalformedChunkedEncoding => write!(f, "malformed chunked encoding"),
        }
    }
}

impl std::error::Error for BodyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for BodyError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<BodyError> for io::Error {
    fn from(e: BodyError) -> Self {
        match e {
            BodyError::Io(e) => e,
            other => Self::new(io::ErrorKind::InvalidData, other),
        }
    }
}

// ---------------------------------------------------------------------------
// RequestBody (complete-buffer path)
// ---------------------------------------------------------------------------

/// Zero-copy view of a parsed HTTP request body.
///
/// Borrows directly from the caller's buffer. For chunked
/// Transfer-Encoding, the data has been decoded in-place (chunk framing
/// stripped) before this view is created.
#[derive(Debug)]
pub struct RequestBody<'buf> {
    data: &'buf [u8],
}

impl<'buf> RequestBody<'buf> {
    /// An empty body (no data).
    pub const EMPTY: Self = Self { data: &[] };

    /// Parse a request body from the body region of a buffer.
    ///
    /// For [`BodyKind::ContentLength`], returns a slice of `data[..len]`.
    /// For [`BodyKind::Chunked`], decodes in-place and returns the
    /// decoded slice. The buffer is modified only for chunked encoding.
    ///
    /// # Errors
    ///
    /// Returns [`BodyError::BodyTooLarge`] if the Content-Length exceeds
    /// the buffer. Returns chunked decoding errors for malformed input.
    pub fn parse(data: &'buf mut [u8], kind: BodyKind) -> Result<Self, BodyError> {
        match kind {
            BodyKind::None => Ok(Self::EMPTY),
            BodyKind::ContentLength(len) => {
                let len = usize::try_from(len).map_err(|_| BodyError::BodyTooLarge)?;
                if len > data.len() {
                    return Err(BodyError::BodyTooLarge);
                }
                Ok(Self { data: &data[..len] })
            }
            BodyKind::Chunked => {
                let decoded = decode_chunked(data)?;
                Ok(Self {
                    data: &data[..decoded],
                })
            }
        }
    }

    /// The body data as raw bytes.
    #[inline]
    #[must_use]
    pub const fn data(&self) -> &'buf [u8] {
        self.data
    }

    /// The body data as a UTF-8 string.
    ///
    /// # Errors
    ///
    /// Returns `Utf8Error` if the body is not valid UTF-8.
    #[inline]
    pub const fn as_str(&self) -> Result<&'buf str, std::str::Utf8Error> {
        std::str::from_utf8(self.data)
    }

    /// The body length in bytes.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the body is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

// ---------------------------------------------------------------------------
// PrefetchReader — chains prefetched bytes with a reader
// ---------------------------------------------------------------------------

/// A reader that first yields bytes already in the header buffer
/// (the "prefetch" from the header read overshoot), then reads from
/// the underlying reader. Zero-copy for the prefetched portion.
struct PrefetchReader<'a, R> {
    prefetch: &'a [u8],
    pos: usize,
    reader: &'a mut R,
}

impl<'a, R: Read> PrefetchReader<'a, R> {
    const fn new(prefetch: &'a [u8], reader: &'a mut R) -> Self {
        Self {
            prefetch,
            pos: 0,
            reader,
        }
    }
}

impl<R: Read> Read for PrefetchReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos < self.prefetch.len() {
            let avail = &self.prefetch[self.pos..];
            let n = avail.len().min(buf.len());
            buf[..n].copy_from_slice(&avail[..n]);
            self.pos += n;
            Ok(n)
        } else {
            self.reader.read(buf)
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming body to impl Write
// ---------------------------------------------------------------------------

/// Read a single byte from a reader, mapping EOF to [`BodyError::UnexpectedEof`].
#[inline]
fn read_byte(reader: &mut impl Read) -> Result<u8, BodyError> {
    let mut buf = [0u8; 1];
    reader.read_exact(&mut buf).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            BodyError::UnexpectedEof
        } else {
            BodyError::Io(e)
        }
    })?;
    Ok(buf[0])
}

/// Read a chunk size line (`<hex>[;ext]\r\n`) from a reader.
/// Returns the parsed chunk size.
fn read_chunk_size_line(reader: &mut impl Read) -> Result<u64, BodyError> {
    // Chunk size lines are tiny — a 64-byte stack buffer is generous.
    let mut buf = [0u8; 64];
    let mut pos = 0;

    loop {
        if pos >= buf.len() {
            return Err(BodyError::InvalidChunkSize);
        }
        buf[pos] = read_byte(reader)?;
        pos += 1;
        if pos >= 2 && buf[pos - 2] == b'\r' && buf[pos - 1] == b'\n' {
            return parse_chunk_size(&buf[..pos - 2]);
        }
    }
}

/// Skip trailer headers after the final chunk, consuming through the
/// terminating `\r\n`.
fn skip_trailers(reader: &mut impl Read) -> Result<(), BodyError> {
    let mut at_line_start = true;
    loop {
        let b = read_byte(reader)?;
        if at_line_start && b == b'\r' {
            let b2 = read_byte(reader)?;
            if b2 == b'\n' {
                return Ok(());
            }
            at_line_start = false;
        } else if b == b'\n' {
            // After \r\n from a trailer line — next is a new line start.
            at_line_start = true;
        } else {
            at_line_start = false;
        }
    }
}

/// Stream a Content-Length body from `source` to `writer`.
fn stream_content_length(
    source: &mut impl Read,
    writer: &mut impl Write,
    content_length: u64,
) -> Result<u64, BodyError> {
    if content_length == 0 {
        return Ok(0);
    }
    let copied = io::copy(&mut source.take(content_length), writer)?;
    if copied < content_length {
        return Err(BodyError::UnexpectedEof);
    }
    Ok(content_length)
}

/// Stream a chunked body from `source` to `writer`, decoding on the fly.
fn stream_chunked(
    source: &mut impl Read,
    writer: &mut impl Write,
) -> Result<u64, BodyError> {
    let mut total = 0u64;

    loop {
        let chunk_size = read_chunk_size_line(source)?;
        if chunk_size == 0 {
            skip_trailers(source)?;
            break;
        }

        let copied = io::copy(&mut source.take(chunk_size), writer)?;
        if copied < chunk_size {
            return Err(BodyError::UnexpectedEof);
        }
        total += copied;

        // Verify and consume trailing \r\n after chunk data.
        let cr = read_byte(source)?;
        let lf = read_byte(source)?;
        if cr != b'\r' || lf != b'\n' {
            return Err(BodyError::MalformedChunkedEncoding);
        }
    }

    Ok(total)
}

/// Stream the request body from a reader to a writer.
///
/// Body bytes already in the header buffer (`prefetch`) are written
/// first, then remaining data is read from `reader`. For chunked
/// encoding, chunk framing is stripped on the fly — only decoded body
/// data reaches the writer.
///
/// Returns the number of decoded body bytes written.
///
/// # Errors
///
/// Returns [`BodyError::UnexpectedEof`] if the connection closes before the
/// body is complete. Returns chunked decoding errors for malformed input.
pub fn stream_body(
    reader: &mut impl Read,
    writer: &mut impl Write,
    prefetch: &[u8],
    kind: BodyKind,
) -> Result<u64, BodyError> {
    match kind {
        BodyKind::None => Ok(0),
        BodyKind::ContentLength(len) => {
            let mut source = PrefetchReader::new(prefetch, reader);
            stream_content_length(&mut source, writer, len)
        }
        BodyKind::Chunked => {
            let mut source = PrefetchReader::new(prefetch, reader);
            stream_chunked(&mut source, writer)
        }
    }
}

// ---------------------------------------------------------------------------
// Chunked decoding (complete-buffer, in-place)
// ---------------------------------------------------------------------------

/// Parse a hex chunk size. Stops at `;` (chunk extension) or end of slice.
#[inline]
fn parse_chunk_size(bytes: &[u8]) -> Result<u64, BodyError> {
    let mut n: u64 = 0;
    let mut digits = 0u32;

    for &b in bytes {
        if b == b';' {
            break;
        }
        let digit = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return Err(BodyError::InvalidChunkSize),
        };
        digits += 1;
        n = n
            .checked_mul(16)
            .and_then(|v| v.checked_add(u64::from(digit)))
            .ok_or(BodyError::InvalidChunkSize)?;
    }

    if digits == 0 {
        return Err(BodyError::InvalidChunkSize);
    }
    Ok(n)
}

/// Decode chunked transfer encoding in-place.
///
/// The input must contain a complete chunked body (including the
/// terminating `0\r\n\r\n`). After decoding, `data[..returned_len]`
/// contains the concatenated chunk data. Trailer headers are discarded.
///
/// # Errors
///
/// Returns [`BodyError::InvalidChunkSize`] if a chunk size is not valid hex.
/// Returns [`BodyError::MalformedChunkedEncoding`] if the framing is invalid.
pub fn decode_chunked(data: &mut [u8]) -> Result<usize, BodyError> {
    let len = data.len();
    let mut read_pos = 0;
    let mut write_pos = 0;

    loop {
        let crlf = data[read_pos..]
            .find_crlf(0)
            .ok_or(BodyError::MalformedChunkedEncoding)?;

        let size =
            usize::try_from(parse_chunk_size(&data[read_pos..read_pos + crlf])?)
                .map_err(|_| BodyError::InvalidChunkSize)?;
        read_pos += crlf + 2;

        if size == 0 {
            break;
        }

        if read_pos + size + 2 > len {
            return Err(BodyError::MalformedChunkedEncoding);
        }

        data.copy_within(read_pos..read_pos + size, write_pos);
        write_pos += size;
        read_pos += size;

        if data[read_pos..].find_crlf(0) != Some(0) {
            return Err(BodyError::MalformedChunkedEncoding);
        }
        read_pos += 2;
    }

    Ok(write_pos)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;

    // -- parse_chunk_size ---------------------------------------------------

    #[test]
    fn chunk_size_simple() {
        assert_eq!(parse_chunk_size(b"0").unwrap(), 0);
        assert_eq!(parse_chunk_size(b"5").unwrap(), 5);
        assert_eq!(parse_chunk_size(b"a").unwrap(), 10);
        assert_eq!(parse_chunk_size(b"F").unwrap(), 15);
        assert_eq!(parse_chunk_size(b"1a").unwrap(), 26);
        assert_eq!(parse_chunk_size(b"ff").unwrap(), 255);
        assert_eq!(parse_chunk_size(b"FF").unwrap(), 255);
    }

    #[test]
    fn chunk_size_with_extension() {
        assert_eq!(parse_chunk_size(b"a;ext=val").unwrap(), 10);
        assert_eq!(parse_chunk_size(b"0;ext").unwrap(), 0);
    }

    #[test]
    fn chunk_size_empty() {
        assert!(parse_chunk_size(b"").is_err());
    }

    #[test]
    fn chunk_size_invalid_hex() {
        assert!(parse_chunk_size(b"zz").is_err());
    }

    #[test]
    fn chunk_size_overflow() {
        assert!(parse_chunk_size(b"ffffffffffffffff0").is_err());
    }

    // -- decode_chunked (in-place) ------------------------------------------

    #[test]
    fn decode_single_chunk() {
        let mut data = *b"5\r\nhello\r\n0\r\n\r\n";
        let n = decode_chunked(&mut data).unwrap();
        assert_eq!(&data[..n], b"hello");
    }

    #[test]
    fn decode_multiple_chunks() {
        let mut data = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n".to_vec();
        let n = decode_chunked(&mut data).unwrap();
        assert_eq!(&data[..n], b"hello world");
    }

    #[test]
    fn decode_empty_body() {
        let mut data = *b"0\r\n\r\n";
        let n = decode_chunked(&mut data).unwrap();
        assert_eq!(n, 0);
    }

    #[test]
    fn decode_with_chunk_extension() {
        let mut data = b"5;name=val\r\nhello\r\n0\r\n\r\n".to_vec();
        let n = decode_chunked(&mut data).unwrap();
        assert_eq!(&data[..n], b"hello");
    }

    #[test]
    fn decode_truncated_chunk() {
        let mut data = *b"5\r\nhel";
        assert!(decode_chunked(&mut data).is_err());
    }

    #[test]
    fn decode_missing_crlf_after_chunk() {
        let mut data = *b"5\r\nhelloXX0\r\n\r\n";
        assert!(decode_chunked(&mut data).is_err());
    }

    // -- RequestBody::parse -------------------------------------------------

    #[test]
    fn parse_none() {
        let mut data = [];
        let body = RequestBody::parse(&mut data, BodyKind::None).unwrap();
        assert!(body.is_empty());
        assert_eq!(body.len(), 0);
    }

    #[test]
    fn parse_content_length() {
        let mut data = *b"hello world";
        let body = RequestBody::parse(&mut data, BodyKind::ContentLength(5)).unwrap();
        assert_eq!(body.data(), b"hello");
        assert_eq!(body.as_str().unwrap(), "hello");
        assert_eq!(body.len(), 5);
        assert!(!body.is_empty());
    }

    #[test]
    fn parse_content_length_too_large() {
        let mut data = *b"hi";
        let err = RequestBody::parse(&mut data, BodyKind::ContentLength(100)).unwrap_err();
        assert!(matches!(err, BodyError::BodyTooLarge));
    }

    #[test]
    fn parse_chunked() {
        let mut data = *b"5\r\nhello\r\n0\r\n\r\n";
        let body = RequestBody::parse(&mut data, BodyKind::Chunked).unwrap();
        assert_eq!(body.data(), b"hello");
    }

    // -- stream_body --------------------------------------------------------

    #[test]
    fn stream_none() {
        let mut out = Vec::new();
        let n = stream_body(&mut &b""[..], &mut out, b"", BodyKind::None).unwrap();
        assert_eq!(n, 0);
        assert!(out.is_empty());
    }

    #[test]
    fn stream_content_length_all_prefetch() {
        let mut out = Vec::new();
        let n = stream_body(
            &mut &b""[..],
            &mut out,
            b"hello",
            BodyKind::ContentLength(5),
        )
        .unwrap();
        assert_eq!(n, 5);
        assert_eq!(out, b"hello");
    }

    #[test]
    fn stream_content_length_no_prefetch() {
        let mut out = Vec::new();
        let n = stream_body(
            &mut &b"hello"[..],
            &mut out,
            b"",
            BodyKind::ContentLength(5),
        )
        .unwrap();
        assert_eq!(n, 5);
        assert_eq!(out, b"hello");
    }

    #[test]
    fn stream_content_length_partial_prefetch() {
        let mut out = Vec::new();
        let n = stream_body(
            &mut &b" world"[..],
            &mut out,
            b"hello",
            BodyKind::ContentLength(11),
        )
        .unwrap();
        assert_eq!(n, 11);
        assert_eq!(out, b"hello world");
    }

    #[test]
    fn stream_content_length_eof() {
        let mut out = Vec::new();
        let err = stream_body(
            &mut &b"hi"[..],
            &mut out,
            b"",
            BodyKind::ContentLength(100),
        )
        .unwrap_err();
        assert!(matches!(err, BodyError::UnexpectedEof));
    }

    #[test]
    fn stream_chunked_single() {
        let mut out = Vec::new();
        let n = stream_body(
            &mut &b"5\r\nhello\r\n0\r\n\r\n"[..],
            &mut out,
            b"",
            BodyKind::Chunked,
        )
        .unwrap();
        assert_eq!(n, 5);
        assert_eq!(out, b"hello");
    }

    #[test]
    fn stream_chunked_multiple() {
        let mut out = Vec::new();
        let n = stream_body(
            &mut &b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"[..],
            &mut out,
            b"",
            BodyKind::Chunked,
        )
        .unwrap();
        assert_eq!(n, 11);
        assert_eq!(out, b"hello world");
    }

    #[test]
    fn stream_chunked_with_prefetch() {
        let mut out = Vec::new();
        let n = stream_body(
            &mut &b"llo\r\n0\r\n\r\n"[..],
            &mut out,
            b"5\r\nhe",
            BodyKind::Chunked,
        )
        .unwrap();
        assert_eq!(n, 5);
        assert_eq!(out, b"hello");
    }

    #[test]
    fn stream_chunked_empty() {
        let mut out = Vec::new();
        let n = stream_body(
            &mut &b"0\r\n\r\n"[..],
            &mut out,
            b"",
            BodyKind::Chunked,
        )
        .unwrap();
        assert_eq!(n, 0);
        assert!(out.is_empty());
    }

    #[test]
    fn stream_chunked_with_extension() {
        let mut out = Vec::new();
        let n = stream_body(
            &mut &b"5;ext=val\r\nhello\r\n0\r\n\r\n"[..],
            &mut out,
            b"",
            BodyKind::Chunked,
        )
        .unwrap();
        assert_eq!(n, 5);
        assert_eq!(out, b"hello");
    }

    #[test]
    fn stream_chunked_with_trailers() {
        let mut out = Vec::new();
        let n = stream_body(
            &mut &b"5\r\nhello\r\n0\r\nTrailer: val\r\n\r\n"[..],
            &mut out,
            b"",
            BodyKind::Chunked,
        )
        .unwrap();
        assert_eq!(n, 5);
        assert_eq!(out, b"hello");
    }

    #[test]
    fn stream_chunked_eof() {
        let mut out = Vec::new();
        let err = stream_body(
            &mut &b"5\r\nhe"[..],
            &mut out,
            b"",
            BodyKind::Chunked,
        )
        .unwrap_err();
        assert!(matches!(err, BodyError::UnexpectedEof));
    }

    #[test]
    fn stream_chunked_bad_crlf_after_data() {
        let mut out = Vec::new();
        let err = stream_body(
            &mut &b"5\r\nhelloXX"[..],
            &mut out,
            b"",
            BodyKind::Chunked,
        )
        .unwrap_err();
        assert!(matches!(err, BodyError::MalformedChunkedEncoding));
    }

    // -- PrefetchReader -----------------------------------------------------

    #[test]
    fn prefetch_reader_only_prefetch() {
        let mut inner = &b""[..];
        let mut r = PrefetchReader::new(b"hello", &mut inner);
        let mut out = Vec::new();
        r.read_to_end(&mut out).unwrap();
        assert_eq!(out, b"hello");
    }

    #[test]
    fn prefetch_reader_only_reader() {
        let mut inner = &b"world"[..];
        let mut r = PrefetchReader::new(b"", &mut inner);
        let mut out = Vec::new();
        r.read_to_end(&mut out).unwrap();
        assert_eq!(out, b"world");
    }

    #[test]
    fn prefetch_reader_both() {
        let mut inner = &b" world"[..];
        let mut r = PrefetchReader::new(b"hello", &mut inner);
        let mut out = Vec::new();
        r.read_to_end(&mut out).unwrap();
        assert_eq!(out, b"hello world");
    }

    // -- BodyError ----------------------------------------------------------

    #[test]
    fn error_display() {
        assert_eq!(BodyError::BodyTooLarge.to_string(), "body exceeds buffer size");
        assert_eq!(
            BodyError::UnexpectedEof.to_string(),
            "connection closed before body complete"
        );
        assert_eq!(BodyError::InvalidChunkSize.to_string(), "invalid chunk size");
        assert_eq!(
            BodyError::MalformedChunkedEncoding.to_string(),
            "malformed chunked encoding"
        );
    }

    #[test]
    fn error_converts_to_io_error() {
        let io_err: io::Error = BodyError::InvalidChunkSize.into();
        assert_eq!(io_err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn error_from_io() {
        let io_err = io::Error::new(io::ErrorKind::BrokenPipe, "pipe");
        let body_err = BodyError::from(io_err);
        assert!(matches!(body_err, BodyError::Io(_)));
        assert!(body_err.source().is_some());
    }

    #[test]
    fn error_io_roundtrip() {
        let io_err = io::Error::new(io::ErrorKind::BrokenPipe, "pipe");
        let body_err = BodyError::from(io_err);
        let back: io::Error = body_err.into();
        assert_eq!(back.kind(), io::ErrorKind::BrokenPipe);
    }
}
