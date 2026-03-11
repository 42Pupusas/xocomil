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
//! // (In practice the reader would be a BufReader<TcpStream>)
//! ```

use std::fmt;
use std::io::{self, BufRead, Read, Write};

use crate::ascii::HttpChar;
use crate::bytes::ByteSearch;
use crate::error::{BodyErrorKind, Error};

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
pub(crate) enum BodyError {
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

impl From<BodyError> for Error {
    fn from(e: BodyError) -> Self {
        match e {
            BodyError::Io(e) => Self::Io(e),
            BodyError::BodyTooLarge => Self::Body(BodyErrorKind::BodyTooLarge),
            BodyError::UnexpectedEof => Self::Body(BodyErrorKind::UnexpectedEof),
            BodyError::InvalidChunkSize => Self::Body(BodyErrorKind::InvalidChunkSize),
            BodyError::MalformedChunkedEncoding => {
                Self::Body(BodyErrorKind::MalformedChunkedEncoding)
            }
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
    /// Returns <code>[Error::Body]([BodyErrorKind::BodyTooLarge])</code> if the
    /// Content-Length exceeds the buffer. Returns chunked decoding errors
    /// for malformed input.
    pub fn parse(data: &'buf mut [u8], kind: BodyKind) -> Result<Self, Error> {
        Self::parse_impl(data, kind).map_err(Error::from)
    }

    fn parse_impl(data: &'buf mut [u8], kind: BodyKind) -> Result<Self, BodyError> {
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
                let decoded = decode_chunked_impl(data)?;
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

/// Default maximum body size for streaming (8 MiB).
pub const DEFAULT_MAX_BODY_SIZE: u64 = 8 * 1024 * 1024;

/// Pass as `max_body_size` to disable body size limits.
pub const UNLIMITED_BODY_SIZE: u64 = u64::MAX;

// ---------------------------------------------------------------------------
// Streaming body to impl Write
// ---------------------------------------------------------------------------

/// Map an I/O error to [`BodyError`], translating EOF appropriately.
#[inline]
fn map_io_err(e: io::Error) -> BodyError {
    if e.kind() == io::ErrorKind::UnexpectedEof {
        BodyError::UnexpectedEof
    } else {
        BodyError::Io(e)
    }
}

/// Read a single byte via `fill_buf`/`consume` (no per-byte syscall).
#[inline]
fn read_byte(reader: &mut impl BufRead) -> Result<u8, BodyError> {
    let buf = reader.fill_buf().map_err(map_io_err)?;
    if buf.is_empty() {
        return Err(BodyError::UnexpectedEof);
    }
    let b = buf[0];
    reader.consume(1);
    Ok(b)
}

/// Read a chunk size line (`<hex>[;ext]\r\n`) from a buffered reader.
/// Uses `fill_buf`/`consume` to batch reads from the underlying source.
fn read_chunk_size_line(reader: &mut impl BufRead) -> Result<u64, BodyError> {
    // 512 bytes accommodates arbitrary chunk extensions (RFC 7230 §4.1.1).
    let mut line = [0u8; 512];
    let mut len = 0;

    loop {
        let buf = reader.fill_buf().map_err(map_io_err)?;
        if buf.is_empty() {
            return Err(BodyError::UnexpectedEof);
        }

        // Scan the fill buffer for \n (end of chunk-size line).
        if let Some(pos) = buf.iter().position(|&b| b == HttpChar::LineFeed) {
            let take = pos + 1;
            if len + take > line.len() {
                return Err(BodyError::InvalidChunkSize);
            }
            line[len..len + take].copy_from_slice(&buf[..take]);
            len += take;
            reader.consume(take);

            if len >= 2 && line[len - 2] == HttpChar::CarriageReturn {
                return parse_chunk_size(&line[..len - 2]);
            }
            return Err(BodyError::MalformedChunkedEncoding);
        }

        // No \n yet — consume everything and continue.
        let avail = buf.len();
        if len + avail > line.len() {
            return Err(BodyError::InvalidChunkSize);
        }
        line[len..len + avail].copy_from_slice(buf);
        len += avail;
        reader.consume(avail);
    }
}

/// Skip trailer headers after the final chunk, consuming through the
/// terminating `\r\n`.
///
/// Uses a proper state machine so that `\r` and `\n` arriving in
/// separate reads are handled correctly.
#[allow(clippy::match_same_arms)] // Each state transition is intentionally explicit.
fn skip_trailers(reader: &mut impl BufRead) -> Result<(), BodyError> {
    /// Parser state for consuming trailer headers byte-by-byte.
    enum State {
        /// At the start of a line — if we see `\r\n` here, trailers are done.
        LineStart,
        /// Saw `\r` at line start — expecting `\n` to finish trailers.
        TerminalCr,
        /// Inside a trailer line, consuming until `\r\n`.
        InLine,
        /// Saw `\r` inside a trailer line — expecting `\n` to end this line.
        LineCr,
    }

    let mut state = State::LineStart;
    loop {
        let b = read_byte(reader)?;
        state = match (state, b) {
            (State::LineStart, b'\r') => State::TerminalCr,
            (State::TerminalCr, b'\n') => return Ok(()),
            (State::TerminalCr, b'\r') => State::TerminalCr,
            (State::TerminalCr, _) => State::InLine,
            (State::LineStart, _) => State::InLine,
            (State::InLine, b'\r') => State::LineCr,
            (State::LineCr, b'\n') => State::LineStart,
            (State::LineCr, b'\r') => State::LineCr,
            (State::LineCr, _) => State::InLine,
            (State::InLine, _) => State::InLine,
        };
    }
}

/// Stream a Content-Length body from `source` to `writer`.
fn stream_content_length(
    source: &mut impl Read,
    writer: &mut impl Write,
    content_length: u64,
    max_body_size: u64,
) -> Result<u64, BodyError> {
    if content_length > max_body_size {
        return Err(BodyError::BodyTooLarge);
    }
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
    source: &mut impl BufRead,
    writer: &mut impl Write,
    max_body_size: u64,
) -> Result<u64, BodyError> {
    let mut total = 0u64;

    loop {
        let chunk_size = read_chunk_size_line(source)?;
        if chunk_size == 0 {
            skip_trailers(source)?;
            break;
        }

        if total + chunk_size > max_body_size {
            return Err(BodyError::BodyTooLarge);
        }

        // `Take` borrows `&mut source` and reads through the underlying
        // `BufRead`, preserving buffer state.  The `Take` wrapper is dropped
        // at the end of each iteration but the `BufRead`'s internal buffer
        // is not lost — only the byte-limit bookkeeping is discarded.
        let copied = io::copy(&mut source.take(chunk_size), writer)?;
        if copied < chunk_size {
            return Err(BodyError::UnexpectedEof);
        }
        total += copied;

        // Verify and consume trailing \r\n after chunk data.
        let cr = read_byte(source)?;
        let lf = read_byte(source)?;
        if cr != HttpChar::CarriageReturn || lf != HttpChar::LineFeed {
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
/// For best performance, wrap unbuffered readers (e.g. raw `TcpStream`)
/// in a `BufReader` — chunked decoding reads individual bytes for
/// framing, which would otherwise cause a syscall per byte.
///
/// Returns the number of decoded body bytes written.
///
/// # Errors
///
/// Returns <code>[Error::Body]([BodyErrorKind::BodyTooLarge])</code> if the
/// body exceeds `max_body_size`.
/// Returns <code>[Error::Body]([BodyErrorKind::UnexpectedEof])</code> if the
/// connection closes before the body is complete.
/// Returns chunked decoding errors for malformed input.
pub fn stream_body(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
    prefetch: &[u8],
    kind: BodyKind,
    max_body_size: u64,
) -> Result<u64, Error> {
    stream_body_impl(reader, writer, prefetch, kind, max_body_size).map_err(Error::from)
}

fn stream_body_impl(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
    prefetch: &[u8],
    kind: BodyKind,
    max_body_size: u64,
) -> Result<u64, BodyError> {
    match kind {
        BodyKind::None => Ok(0),
        BodyKind::ContentLength(len) => {
            let mut source = io::Cursor::new(prefetch).chain(reader);
            stream_content_length(&mut source, writer, len, max_body_size)
        }
        BodyKind::Chunked => {
            let mut source = io::Cursor::new(prefetch).chain(reader);
            stream_chunked(&mut source, writer, max_body_size)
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
/// Returns <code>[Error::Body]([BodyErrorKind::InvalidChunkSize])</code> if a
/// chunk size is not valid hex.
/// Returns <code>[Error::Body]([BodyErrorKind::MalformedChunkedEncoding])</code>
/// if the framing is invalid.
pub fn decode_chunked(data: &mut [u8]) -> Result<usize, Error> {
    decode_chunked_impl(data).map_err(Error::from)
}

fn decode_chunked_impl(data: &mut [u8]) -> Result<usize, BodyError> {
    let len = data.len();
    let mut read_pos = 0;
    let mut write_pos = 0;

    loop {
        let crlf = data[read_pos..]
            .find_crlf(0)
            .ok_or(BodyError::MalformedChunkedEncoding)?;

        let size = usize::try_from(parse_chunk_size(&data[read_pos..read_pos + crlf])?)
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
    use crate::error::{BodyErrorKind, Error};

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
        assert!(matches!(err, Error::Body(BodyErrorKind::BodyTooLarge)));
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
        let n = stream_body(
            &mut &b""[..],
            &mut out,
            b"",
            BodyKind::None,
            UNLIMITED_BODY_SIZE,
        )
        .unwrap();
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
            UNLIMITED_BODY_SIZE,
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
            UNLIMITED_BODY_SIZE,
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
            UNLIMITED_BODY_SIZE,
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
            UNLIMITED_BODY_SIZE,
        )
        .unwrap_err();
        assert!(matches!(err, Error::Body(BodyErrorKind::UnexpectedEof)));
    }

    #[test]
    fn stream_chunked_single() {
        let mut out = Vec::new();
        let n = stream_body(
            &mut &b"5\r\nhello\r\n0\r\n\r\n"[..],
            &mut out,
            b"",
            BodyKind::Chunked,
            UNLIMITED_BODY_SIZE,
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
            UNLIMITED_BODY_SIZE,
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
            UNLIMITED_BODY_SIZE,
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
            UNLIMITED_BODY_SIZE,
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
            UNLIMITED_BODY_SIZE,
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
            UNLIMITED_BODY_SIZE,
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
            UNLIMITED_BODY_SIZE,
        )
        .unwrap_err();
        assert!(matches!(err, Error::Body(BodyErrorKind::UnexpectedEof)));
    }

    #[test]
    fn stream_chunked_bad_crlf_after_data() {
        let mut out = Vec::new();
        let err = stream_body(
            &mut &b"5\r\nhelloXX"[..],
            &mut out,
            b"",
            BodyKind::Chunked,
            UNLIMITED_BODY_SIZE,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            Error::Body(BodyErrorKind::MalformedChunkedEncoding)
        ));
    }

    // -- Body size limits ---------------------------------------------------

    #[test]
    fn stream_content_length_too_large() {
        let mut out = Vec::new();
        let err = stream_body(
            &mut &b"hello"[..],
            &mut out,
            b"",
            BodyKind::ContentLength(5),
            4,
        )
        .unwrap_err();
        assert!(matches!(err, Error::Body(BodyErrorKind::BodyTooLarge)));
    }

    #[test]
    fn stream_chunked_too_large() {
        let mut out = Vec::new();
        let err = stream_body(
            &mut &b"5\r\nhello\r\n0\r\n\r\n"[..],
            &mut out,
            b"",
            BodyKind::Chunked,
            4,
        )
        .unwrap_err();
        assert!(matches!(err, Error::Body(BodyErrorKind::BodyTooLarge)));
    }

    // -- Error (unified) ----------------------------------------------------

    #[test]
    fn error_display() {
        assert_eq!(
            BodyErrorKind::BodyTooLarge.to_string(),
            "body exceeds buffer size"
        );
        assert_eq!(
            BodyErrorKind::UnexpectedEof.to_string(),
            "connection closed before body complete"
        );
        assert_eq!(
            BodyErrorKind::InvalidChunkSize.to_string(),
            "invalid chunk size"
        );
        assert_eq!(
            BodyErrorKind::MalformedChunkedEncoding.to_string(),
            "malformed chunked encoding"
        );
    }

    #[test]
    fn error_converts_to_io_error() {
        let err = Error::Body(BodyErrorKind::InvalidChunkSize);
        let io_err: io::Error = err.into();
        assert_eq!(io_err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn error_from_io() {
        let io_err = io::Error::new(io::ErrorKind::BrokenPipe, "pipe");
        let err = Error::from(io_err);
        assert!(matches!(err, Error::Io(_)));
        assert!(std::error::Error::source(&err).is_some());
    }

    #[test]
    fn error_io_roundtrip() {
        let io_err = io::Error::new(io::ErrorKind::BrokenPipe, "pipe");
        let err = Error::from(io_err);
        let back: io::Error = err.into();
        assert_eq!(back.kind(), io::ErrorKind::BrokenPipe);
    }
}
