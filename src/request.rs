use std::fmt;
use std::io::{self, Read};

use crate::ascii::HttpChar;
use crate::bytes::ByteSearch;
use crate::error::{Error, ParseErrorKind, ReadError};
use crate::headers::{Header, HeaderName, HttpVersion, Method, RequestHeader};
use crate::validate::{HttpValidate, TCHAR};

/// Default maximum byte size for HTTP headers (8 KiB).
pub const DEFAULT_MAX_HEADER_SIZE: usize = 8192;

/// Default maximum number of headers to parse.
pub const DEFAULT_MAX_HEADERS: usize = 32;

#[derive(Debug)]
pub(crate) enum RequestError {
    Io(io::Error),
    HeadersTooLarge,
    ConnectionClosed,
    NoRequestLine,
    IncompleteHeaders,
    MalformedRequestLine,
    MalformedRequestTarget,
    MalformedHeader,
    UnsupportedMethod,
    UnsupportedHttpVersion,
    TooManyHeaders,
    MissingHostHeader,
    DuplicateHeader,
    ConflictingHeaders,
    InvalidContentLength,
    UnsupportedTransferEncoding,
}

impl fmt::Display for RequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::HeadersTooLarge => write!(f, "headers too large"),
            Self::ConnectionClosed => write!(f, "connection closed before headers complete"),
            Self::NoRequestLine => write!(f, "no request line"),
            Self::IncompleteHeaders => write!(f, "headers not terminated by \\r\\n\\r\\n"),
            Self::MalformedRequestLine => write!(f, "malformed request line"),
            Self::MalformedRequestTarget => write!(f, "request target contains invalid byte"),
            Self::MalformedHeader => write!(f, "malformed header line"),
            Self::UnsupportedMethod => write!(f, "unsupported method"),
            Self::UnsupportedHttpVersion => write!(f, "unsupported HTTP version"),
            Self::TooManyHeaders => write!(f, "too many headers"),
            Self::MissingHostHeader => write!(f, "missing required Host header"),
            Self::DuplicateHeader => write!(f, "duplicate header not allowed"),
            Self::ConflictingHeaders => {
                write!(f, "conflicting Transfer-Encoding and Content-Length")
            }
            Self::InvalidContentLength => write!(f, "invalid Content-Length value"),
            Self::UnsupportedTransferEncoding => {
                write!(
                    f,
                    "unsupported Transfer-Encoding (only chunked is supported)"
                )
            }
        }
    }
}

impl std::error::Error for RequestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for RequestError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<RequestError> for io::Error {
    fn from(e: RequestError) -> Self {
        match e {
            RequestError::Io(e) => e,
            other => Self::new(io::ErrorKind::InvalidData, other),
        }
    }
}

impl From<RequestError> for Error {
    fn from(e: RequestError) -> Self {
        match e {
            RequestError::Io(e) => Self::Io(e),
            RequestError::HeadersTooLarge => Self::Parse(ParseErrorKind::HeadersTooLarge),
            RequestError::ConnectionClosed => Self::Parse(ParseErrorKind::ConnectionClosed),
            RequestError::NoRequestLine => Self::Parse(ParseErrorKind::NoRequestLine),
            RequestError::IncompleteHeaders => Self::Parse(ParseErrorKind::IncompleteHeaders),
            RequestError::MalformedRequestLine => Self::Parse(ParseErrorKind::MalformedRequestLine),
            RequestError::MalformedRequestTarget => {
                Self::Parse(ParseErrorKind::MalformedRequestTarget)
            }
            RequestError::MalformedHeader => Self::Parse(ParseErrorKind::MalformedHeader),
            RequestError::UnsupportedMethod => Self::Parse(ParseErrorKind::UnsupportedMethod),
            RequestError::UnsupportedHttpVersion => {
                Self::Parse(ParseErrorKind::UnsupportedHttpVersion)
            }
            RequestError::TooManyHeaders => Self::Parse(ParseErrorKind::TooManyHeaders),
            RequestError::MissingHostHeader => Self::Parse(ParseErrorKind::MissingHostHeader),
            RequestError::DuplicateHeader => Self::Parse(ParseErrorKind::DuplicateHeader),
            RequestError::ConflictingHeaders => Self::Parse(ParseErrorKind::ConflictingHeaders),
            RequestError::InvalidContentLength => Self::Parse(ParseErrorKind::InvalidContentLength),
            RequestError::UnsupportedTransferEncoding => {
                Self::Parse(ParseErrorKind::UnsupportedTransferEncoding)
            }
        }
    }
}

/// Result of a fused header-line scan: positions of both the colon and the
/// `\r\n` terminator, found and validated in a single pass.
struct HeaderLineSpan {
    colon: usize,
    line_end: usize,
}

/// Fused single-pass header line scanner. Finds both the colon (`:`) and
/// the `\r\n` terminator while validating:
///   - Header name bytes (before colon) are valid TCHAR
///   - Header value bytes (after colon) contain no NUL, bare CR, or bare LF
///   - The colon is not at position 0 (empty header name)
///
/// This replaces the previous two-pass approach (`find_crlf_validated` then
/// `find_colon_validated`) — eliminating ~13% of parse time by avoiding
/// re-scanning the header name bytes.
/// Scalar header line scanner. Picks up from byte offset `start` with an
/// optional already-discovered colon position (set by the SIMD fast path).
#[inline]
fn scan_header_line_scalar(
    buf: &[u8],
    start: usize,
    mut colon_pos: Option<usize>,
) -> Result<HeaderLineSpan, RequestError> {
    let len = buf.len();
    let mut i = start;
    while i < len {
        let b = buf[i];
        if let Some(colon) = colon_pos {
            if b == HttpChar::CarriageReturn {
                if i + 1 < len && buf[i + 1] == HttpChar::LineFeed {
                    return Ok(HeaderLineSpan { colon, line_end: i });
                }
                return Err(RequestError::MalformedHeader);
            }
            if b == HttpChar::LineFeed || b == HttpChar::Null {
                return Err(RequestError::MalformedHeader);
            }
        } else if b == HttpChar::Colon {
            if i == 0 {
                return Err(RequestError::MalformedHeader);
            }
            colon_pos = Some(i);
        } else if !TCHAR[b as usize] {
            return Err(RequestError::MalformedHeader);
        }
        i += 1;
    }
    Err(RequestError::MalformedHeader)
}

// ---------------------------------------------------------------------------
// Shared bitmask-based scan_header_line (SSE2 + wasm SIMD)
// ---------------------------------------------------------------------------

/// Generates a bitmask-based `scan_header_line` using `simd_splat!`,
/// `simd_load!`, and `simd_mask!` helper macros defined by each call site.
/// `simd_mask!(chunk, vec)` must return a `u32` bitmask of matching lanes.
macro_rules! impl_bitmask_scan_header_line {
    () => {
        /// Safety: all SIMD loads stay within `buf[i..i+16]`
        /// where `i + 16 <= buf.len()`.
        #[inline]
        pub(super) fn scan_header_line(buf: &[u8]) -> Result<HeaderLineSpan, RequestError> {
            let len = buf.len();
            unsafe {
                let v_cr = simd_splat!(HttpChar::CarriageReturn.as_u8());
                let v_lf = simd_splat!(HttpChar::LineFeed.as_u8());
                let v_nul = simd_splat!(HttpChar::Null.as_u8());
                let v_colon = simd_splat!(HttpChar::Colon.as_u8());
                let mut i = 0;
                let mut colon_pos: Option<usize> = None;

                while i + 16 <= len {
                    let chunk = simd_load!(buf.as_ptr().add(i));
                    let cr_mask = simd_mask!(chunk, v_cr);
                    let lf_mask = simd_mask!(chunk, v_lf);
                    let nul_mask = simd_mask!(chunk, v_nul);

                    if colon_pos.is_none() {
                        let colon_mask = simd_mask!(chunk, v_colon);

                        if colon_mask != 0 {
                            let colon_bit = colon_mask.trailing_zeros() as usize;
                            let cpos = i + colon_bit;

                            if cpos == 0 {
                                return Err(RequestError::MalformedHeader);
                            }

                            for j in i..cpos {
                                if !TCHAR[*buf.get_unchecked(j) as usize] {
                                    return Err(RequestError::MalformedHeader);
                                }
                            }

                            colon_pos = Some(cpos);

                            if cr_mask != 0 {
                                let cr_bit = cr_mask.trailing_zeros() as usize;
                                if cr_bit > colon_bit {
                                    let pos = i + cr_bit;
                                    let before_cr = (1u32 << cr_bit) - 1;
                                    let after_colon = !((1u32 << (colon_bit + 1)) - 1);
                                    let value_mask = before_cr & after_colon;
                                    if ((nul_mask | lf_mask) & value_mask) != 0 {
                                        return Err(RequestError::MalformedHeader);
                                    }
                                    if pos + 1 < len
                                        && *buf.get_unchecked(pos + 1) == HttpChar::LineFeed
                                    {
                                        return Ok(HeaderLineSpan {
                                            colon: cpos,
                                            line_end: pos,
                                        });
                                    }
                                    return Err(RequestError::MalformedHeader);
                                }
                                return Err(RequestError::MalformedHeader);
                            }

                            let after_colon = !((1u32 << (colon_bit + 1)) - 1);
                            if ((nul_mask | lf_mask) & after_colon) != 0 {
                                return Err(RequestError::MalformedHeader);
                            }

                            i += 16;
                            continue;
                        }

                        if (cr_mask | lf_mask | nul_mask) != 0 {
                            return Err(RequestError::MalformedHeader);
                        }
                        for j in i..i + 16 {
                            if !TCHAR[*buf.get_unchecked(j) as usize] {
                                return Err(RequestError::MalformedHeader);
                            }
                        }
                    } else {
                        if cr_mask != 0 {
                            let cr_bit = cr_mask.trailing_zeros();
                            let pos = i + cr_bit as usize;

                            let before_mask = (1u32 << cr_bit) - 1;
                            if ((nul_mask | lf_mask) & before_mask) != 0 {
                                return Err(RequestError::MalformedHeader);
                            }

                            if pos + 1 < len && *buf.get_unchecked(pos + 1) == HttpChar::LineFeed {
                                return Ok(HeaderLineSpan {
                                    colon: colon_pos.unwrap_unchecked(),
                                    line_end: pos,
                                });
                            }
                            return Err(RequestError::MalformedHeader);
                        }

                        if (nul_mask | lf_mask) != 0 {
                            return Err(RequestError::MalformedHeader);
                        }
                    }

                    i += 16;
                }

                scan_header_line_scalar(buf, i, colon_pos)
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Architecture-specific scan_header_line implementations
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_ptr_alignment
)]
mod scan_sse2 {
    use std::arch::x86_64::{
        __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
    };

    use super::{HeaderLineSpan, RequestError, scan_header_line_scalar};
    use crate::ascii::HttpChar;
    use crate::validate::TCHAR;

    macro_rules! simd_splat {
        ($val:expr) => {
            _mm_set1_epi8($val as i8)
        };
    }
    macro_rules! simd_load {
        ($ptr:expr) => {
            _mm_loadu_si128(($ptr).cast::<__m128i>())
        };
    }
    macro_rules! simd_mask {
        ($chunk:expr, $vec:expr) => {
            _mm_movemask_epi8(_mm_cmpeq_epi8($chunk, $vec)) as u32
        };
    }

    impl_bitmask_scan_header_line!();
}

#[cfg(target_arch = "aarch64")]
mod scan_neon {
    use std::arch::aarch64::{vceqq_u8, vdupq_n_u8, vld1q_u8, vmaxvq_u8};

    use super::{HeaderLineSpan, RequestError, scan_header_line_scalar};
    use crate::ascii::HttpChar;
    use crate::validate::TCHAR;

    /// NEON fused header line scanner. Uses `vmaxvq_u8` to detect whether
    /// interesting bytes (CR, LF, NUL, colon) exist in each 16-byte chunk,
    /// then scans the 16-byte window byte-by-byte to extract exact
    /// positions before continuing SIMD on the next chunk. This avoids
    /// the NEON movemask gap while still processing multiple SIMD chunks
    /// per header line (unlike the previous version that bailed to scalar
    /// for the entire remainder on the first interesting byte).
    ///
    /// Safety: NEON is guaranteed on all aarch64 processors.
    /// All loads stay within `buf[i..i+16]` where `i + 16 <= buf.len()`.
    #[inline]
    #[allow(clippy::cast_sign_loss)]
    pub(super) fn scan_header_line(buf: &[u8]) -> Result<HeaderLineSpan, RequestError> {
        let len = buf.len();
        unsafe {
            let v_cr = vdupq_n_u8(HttpChar::CarriageReturn.as_u8());
            let v_lf = vdupq_n_u8(HttpChar::LineFeed.as_u8());
            let v_nul = vdupq_n_u8(HttpChar::Null.as_u8());
            let v_colon = vdupq_n_u8(HttpChar::Colon.as_u8());
            let mut i = 0;
            let mut colon_pos: Option<usize> = None;

            while i + 16 <= len {
                let chunk = vld1q_u8(buf.as_ptr().add(i));
                let has_cr = vmaxvq_u8(vceqq_u8(chunk, v_cr)) != 0;
                let has_lf = vmaxvq_u8(vceqq_u8(chunk, v_lf)) != 0;
                let has_nul = vmaxvq_u8(vceqq_u8(chunk, v_nul)) != 0;

                if colon_pos.is_none() {
                    let has_colon = vmaxvq_u8(vceqq_u8(chunk, v_colon)) != 0;
                    if !has_cr && !has_lf && !has_nul && !has_colon {
                        // No interesting bytes — validate TCHAR for all 16.
                        for j in i..i + 16 {
                            if !TCHAR[*buf.get_unchecked(j) as usize] {
                                return Err(RequestError::MalformedHeader);
                            }
                        }
                        i += 16;
                        continue;
                    }

                    // Interesting bytes in this chunk — scan inline to find
                    // the colon (and possibly CR+LF) within the 16-byte
                    // window, then continue SIMD on subsequent chunks.
                    let chunk_end = i + 16;
                    let mut j = i;

                    // Phase 1: find the colon within this chunk.
                    if has_colon {
                        while j < chunk_end {
                            let b = *buf.get_unchecked(j);
                            if b == HttpChar::Colon {
                                if j == 0 {
                                    return Err(RequestError::MalformedHeader);
                                }
                                colon_pos = Some(j);
                                j += 1;
                                break;
                            }
                            if !TCHAR[b as usize] {
                                return Err(RequestError::MalformedHeader);
                            }
                            j += 1;
                        }
                    } else {
                        // No colon but has CR/LF/NUL — all are invalid
                        // before the colon.
                        return Err(RequestError::MalformedHeader);
                    }

                    // Phase 2: scan value bytes in the rest of this chunk.
                    while j < chunk_end {
                        let b = *buf.get_unchecked(j);
                        if b == HttpChar::CarriageReturn {
                            if j + 1 < len && *buf.get_unchecked(j + 1) == HttpChar::LineFeed {
                                return Ok(HeaderLineSpan {
                                    colon: colon_pos.unwrap_unchecked(),
                                    line_end: j,
                                });
                            }
                            return Err(RequestError::MalformedHeader);
                        }
                        if b == HttpChar::LineFeed || b == HttpChar::Null {
                            return Err(RequestError::MalformedHeader);
                        }
                        j += 1;
                    }

                    i = chunk_end;
                    continue;
                }

                // Already have colon — scanning value bytes.
                if has_cr || has_lf || has_nul {
                    // Scan the 16-byte window to find exact CR position.
                    for j in i..i + 16 {
                        let b = *buf.get_unchecked(j);
                        if b == HttpChar::CarriageReturn {
                            if j + 1 < len && *buf.get_unchecked(j + 1) == HttpChar::LineFeed {
                                return Ok(HeaderLineSpan {
                                    colon: colon_pos.unwrap_unchecked(),
                                    line_end: j,
                                });
                            }
                            return Err(RequestError::MalformedHeader);
                        }
                        if b == HttpChar::LineFeed || b == HttpChar::Null {
                            return Err(RequestError::MalformedHeader);
                        }
                    }
                    // vmaxvq_u8 detected a match, so we must have found it
                    // and returned/errored above. If not, there is a logic
                    // error — fall through to scalar as a safety net.
                    return scan_header_line_scalar(buf, i, colon_pos);
                }

                i += 16;
            }

            scan_header_line_scalar(buf, i, colon_pos)
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::cast_sign_loss)]
mod scan_wasm {
    use std::arch::wasm32::{u8x16_bitmask, u8x16_eq, u8x16_splat, v128_load};

    use super::{HeaderLineSpan, RequestError, scan_header_line_scalar};
    use crate::ascii::HttpChar;
    use crate::validate::TCHAR;

    macro_rules! simd_splat {
        ($val:expr) => {
            u8x16_splat($val)
        };
    }
    macro_rules! simd_load {
        ($ptr:expr) => {
            v128_load(($ptr).cast())
        };
    }
    macro_rules! simd_mask {
        ($chunk:expr, $vec:expr) => {
            u8x16_bitmask(u8x16_eq($chunk, $vec)) as u32
        };
    }

    impl_bitmask_scan_header_line!();
}

/// Fused single-pass header line scanner. Finds both the colon (`:`) and
/// the `\r\n` terminator while validating:
///   - Header name bytes (before colon) are valid TCHAR
///   - Header value bytes (after colon) contain no NUL, bare CR, or bare LF
///   - The colon is not at position 0 (empty header name)
///
/// Dispatches to SSE2, NEON, wasm SIMD, or pure scalar depending on target.
#[inline]
fn scan_header_line(buf: &[u8]) -> Result<HeaderLineSpan, RequestError> {
    #[cfg(target_arch = "x86_64")]
    {
        scan_sse2::scan_header_line(buf)
    }
    #[cfg(target_arch = "aarch64")]
    {
        scan_neon::scan_header_line(buf)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        scan_wasm::scan_header_line(buf)
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        scan_header_line_scalar(buf, 0, None)
    }
}

/// Result of [`Request::read`]: the parsed request plus metadata about
/// how many bytes were consumed from the reader.
///
/// Body bytes that arrived in the same read as the headers are stored
/// in `prefetch` — pass them (along with the original reader) to
/// [`stream_body_to`](Self::stream_body_to) to write the decoded body
/// to any [`Write`](std::io::Write) destination.
#[derive(Debug)]
pub struct ReadRequest<'buf, const MAX_HDRS: usize = DEFAULT_MAX_HEADERS> {
    /// The parsed HTTP request.
    pub request: Request<'buf, MAX_HDRS>,
    /// Body bytes already in the header buffer (from the read overshoot).
    pub prefetch: &'buf [u8],
    /// Byte offset in the buffer where the request body begins
    /// (immediately after the `\r\n\r\n` header terminator).
    pub body_offset: usize,
    /// Total number of bytes read into the buffer.
    pub bytes_read: usize,
}

impl<const MAX_HDRS: usize> ReadRequest<'_, MAX_HDRS> {
    /// Stream the request body from `reader` to `writer`.
    ///
    /// Uses [`DEFAULT_MAX_BODY_SIZE`](crate::body::DEFAULT_MAX_BODY_SIZE)
    /// (8 MiB) as the body size limit. Use [`stream_body_to_limited`](Self::stream_body_to_limited)
    /// to specify a custom limit.
    ///
    /// Writes any body bytes already in the header buffer (the prefetch),
    /// then continues reading from `reader` and writing decoded body data
    /// to `writer`. For chunked Transfer-Encoding, chunk framing is
    /// stripped on the fly — only decoded data reaches the writer.
    ///
    /// For best performance, wrap unbuffered readers (e.g. raw `TcpStream`)
    /// in a [`BufReader`](std::io::BufReader) before calling this method.
    ///
    /// Returns the number of decoded body bytes written.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if the body is malformed, exceeds the default
    /// limit, or the connection closes prematurely.
    ///
    /// # Examples
    ///
    /// ```
    /// use xocomil::request::Request;
    ///
    /// let raw = b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\n\r\nhello";
    /// let mut buf = [0u8; 1024];
    /// let rr = Request::<32>::read(&raw[..], &mut buf).unwrap();
    ///
    /// let mut body = Vec::new();
    /// let n = rr.stream_body_to(&mut &b""[..], &mut body).unwrap();
    /// assert_eq!(body, b"hello");
    /// assert_eq!(n, 5);
    /// ```
    pub fn stream_body_to(
        &self,
        reader: &mut impl io::BufRead,
        writer: &mut impl io::Write,
    ) -> Result<u64, Error> {
        self.stream_body_to_limited(reader, writer, crate::body::DEFAULT_MAX_BODY_SIZE)
    }

    /// Stream the request body with an explicit size limit.
    ///
    /// Like [`stream_body_to`](Self::stream_body_to) but with a
    /// caller-specified maximum body size. Pass
    /// [`UNLIMITED_BODY_SIZE`](crate::body::UNLIMITED_BODY_SIZE) to
    /// disable the limit.
    ///
    /// # Errors
    ///
    /// Returns <code>[Error::Body]([BodyErrorKind::BodyTooLarge])</code>
    /// if the body exceeds `max_body_size`.
    pub fn stream_body_to_limited(
        &self,
        reader: &mut impl io::BufRead,
        writer: &mut impl io::Write,
        max_body_size: u64,
    ) -> Result<u64, Error> {
        crate::body::stream_body(
            reader,
            writer,
            self.prefetch,
            self.request.body_kind(),
            max_body_size,
        )
    }
}

/// Parse a Content-Length header value as a decimal u64.
/// Returns `None` for empty, non-numeric, or overflowing values.
///
/// Leading zeros are accepted (e.g. `007` → `7`). RFC 7230 does not
/// forbid them, but be aware that some intermediary proxies may
/// interpret leading-zero values differently (e.g. as octal). We
/// accept them because real-world clients occasionally send them and
/// rejecting would cause unnecessary 400 errors.
#[inline]
fn parse_content_length(value: &[u8]) -> Option<u64> {
    if value.is_empty() {
        return None;
    }
    let mut n: u64 = 0;
    for &b in value {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        n = n.checked_mul(10)?.checked_add(u64::from(d))?;
    }
    Some(n)
}

/// Parsed HTTP/1.1 request (headers only — body is NOT consumed).
/// Zero-copy: all slices borrow directly from the caller's buffer.
///
/// The const generic `MAX_HDRS` controls the maximum number of headers
/// stored. Defaults to [`DEFAULT_MAX_HEADERS`] (32).
#[must_use]
pub struct Request<'buf, const MAX_HDRS: usize = DEFAULT_MAX_HEADERS> {
    method: Method,
    version: HttpVersion,
    path: &'buf [u8],
    headers: [Header<'buf>; MAX_HDRS],
    header_count: usize,
    /// O(1) lookup table: maps `RequestHeader` discriminant → index in
    /// `headers`. `u8::MAX` means "not present".
    known: [u8; RequestHeader::COUNT],
}

impl<const MAX_HDRS: usize> std::fmt::Debug for Request<'_, MAX_HDRS> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Request")
            .field("method", &self.method)
            .field("version", &self.version)
            .field("path", &self.path_str())
            .field("header_count", &self.header_count)
            .finish()
    }
}

impl<'buf, const MAX_HDRS: usize> Request<'buf, MAX_HDRS> {
    /// Returns the parsed HTTP method.
    #[inline]
    #[must_use]
    pub const fn method(&self) -> Method {
        self.method
    }

    /// Returns the parsed HTTP version.
    #[inline]
    #[must_use]
    pub const fn version(&self) -> HttpVersion {
        self.version
    }

    /// Returns the request path as raw bytes.
    #[inline]
    #[must_use]
    pub const fn path(&self) -> &'buf [u8] {
        self.path
    }

    /// Returns the request path as a UTF-8 string.
    ///
    /// # Errors
    ///
    /// Returns `std::str::Utf8Error` if the path is not valid UTF-8.
    #[inline]
    pub const fn path_str(&self) -> Result<&'buf str, std::str::Utf8Error> {
        std::str::from_utf8(self.path)
    }

    /// Look up a header value by name (case-insensitive).
    /// Returns the raw bytes of the value.
    ///
    /// When called with a [`RequestHeader`](crate::headers::RequestHeader)
    /// enum variant, this is an O(1) table lookup. For dynamic `&str` names
    /// it falls back to a linear scan.
    #[inline]
    pub fn header<'name>(&self, name: impl HeaderName<'name>) -> Option<&'buf [u8]> {
        // Fast path: known header enum → O(1) table lookup
        if let Some(slot) = name.known_index() {
            let idx = self.known[slot];
            return if idx == u8::MAX {
                None
            } else {
                Some(self.headers[idx as usize].value())
            };
        }

        // Slow path: dynamic string → linear scan
        let name_bytes = name.as_header_bytes();
        for i in 0..self.header_count {
            if self.headers[i].name().eq_ignore_ascii_case(name_bytes) {
                return Some(self.headers[i].value());
            }
        }
        None
    }

    /// Look up a header value by name (case-insensitive) as a UTF-8 string.
    ///
    /// # Errors
    ///
    /// Returns `std::str::Utf8Error` if the header value is not valid UTF-8.
    #[inline]
    pub fn header_str<'name>(
        &self,
        name: impl HeaderName<'name>,
    ) -> Result<Option<&'buf str>, std::str::Utf8Error> {
        self.header(name)
            .map_or(Ok(None), |v| std::str::from_utf8(v).map(Some))
    }

    /// Returns the number of parsed headers.
    #[inline]
    #[must_use]
    pub const fn header_count(&self) -> usize {
        self.header_count
    }

    /// Returns all parsed headers as a slice.
    #[inline]
    #[must_use]
    pub fn headers(&self) -> &[Header<'buf>] {
        &self.headers[..self.header_count]
    }

    /// Returns the Content-Length value if the header is present.
    ///
    /// The value is guaranteed valid (validated at parse time). Returns
    /// `None` only when the header is absent.
    #[inline]
    #[must_use]
    pub fn content_length(&self) -> Option<u64> {
        let value = self.header(RequestHeader::ContentLength)?;
        // Safety: parse() validates this is a valid decimal at parse time.
        parse_content_length(value)
    }

    /// Returns how the request body is framed.
    ///
    /// Inspects Transfer-Encoding and Content-Length headers to determine
    /// whether the body uses chunked encoding, a known length, or is absent.
    #[inline]
    #[must_use]
    pub fn body_kind(&self) -> crate::body::BodyKind {
        use crate::body::BodyKind;

        if self.header(RequestHeader::TransferEncoding).is_some() {
            return BodyKind::Chunked;
        }
        self.content_length()
            .map_or(BodyKind::None, BodyKind::ContentLength)
    }

    /// Read HTTP headers from a reader into the caller-provided buffer.
    /// Returns a [`ReadRequest`] containing the parsed request, the byte
    /// offset where the body begins, and the total bytes read.
    ///
    /// Any body bytes that arrived in the same read as the headers are
    /// available in `buf[result.body_offset..result.bytes_read]`.
    ///
    /// Both `BUF_SIZE` and `MAX_HDRS` can be customised via const generics.
    /// Defaults are [`DEFAULT_MAX_HEADER_SIZE`] and [`DEFAULT_MAX_HEADERS`].
    ///
    /// **Note:** This function does not enforce any timeout. Callers should
    /// set a read timeout on the underlying reader (e.g.
    /// [`TcpStream::set_read_timeout`](std::net::TcpStream::set_read_timeout))
    /// to defend against slowloris-style attacks where a client sends data
    /// very slowly to hold connections open.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError`] which contains both the underlying
    /// [`RequestError`] and the number of bytes already read into `buf`.
    /// This allows callers to inspect partial data for logging or to
    /// reuse the connection after draining bad input.
    pub fn read<const BUF_SIZE: usize>(
        mut reader: impl Read,
        buf: &'buf mut [u8; BUF_SIZE],
    ) -> Result<ReadRequest<'buf, MAX_HDRS>, ReadError> {
        let mut filled = 0;

        let header_end = loop {
            if filled >= BUF_SIZE {
                return Err(ReadError {
                    error: RequestError::HeadersTooLarge.into(),
                    bytes_read: filled,
                });
            }

            let n = match reader.read(&mut buf[filled..]) {
                Ok(0) => {
                    return Err(ReadError {
                        error: RequestError::ConnectionClosed.into(),
                        bytes_read: filled,
                    });
                }
                Ok(n) => n,
                Err(e) => {
                    return Err(ReadError {
                        error: Error::Io(e),
                        bytes_read: filled,
                    });
                }
            };
            filled += n;

            let search_start = filled.saturating_sub(n + 3);
            if let Some(pos) = buf[..filled].find_header_end(search_start) {
                break pos;
            }
        };

        let request = Self::parse(&buf[..header_end]).map_err(|error| ReadError {
            error,
            bytes_read: filled,
        })?;
        Ok(ReadRequest {
            request,
            prefetch: &buf[header_end..filled],
            body_offset: header_end,
            bytes_read: filled,
        })
    }

    /// Parse raw HTTP header bytes into a `Request`.
    ///
    /// The input **must** contain the `\r\n\r\n` header terminator.
    /// No UTF-8 validation is performed — all fields are returned as byte
    /// slices. Use [`Request::path_str`] / [`Request::header_str`] to
    /// convert to `&str` on demand.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if the request is malformed, the method is
    /// unsupported, or the `\r\n\r\n` terminator is missing.
    #[inline]
    pub fn parse(header_bytes: &'buf [u8]) -> Result<Self, Error> {
        Self::parse_impl(header_bytes).map_err(Error::from)
    }

    /// Internal parse returning the crate-internal `RequestError`.
    fn parse_impl(header_bytes: &'buf [u8]) -> Result<Self, RequestError> {
        // Compile-time guarantee that header indices fit in u8.
        const { assert!(MAX_HDRS < u8::MAX as usize, "MAX_HDRS must be <= 254") }
        let line_end = header_bytes
            .find_crlf(0)
            .ok_or(RequestError::NoRequestLine)?;

        let request_line = &header_bytes[..line_end];

        let first_space = request_line
            .find_byte(HttpChar::Space.as_u8())
            .ok_or(RequestError::MalformedRequestLine)?;

        let method_bytes = &request_line[..first_space];
        let rest = &request_line[first_space + 1..];

        let second_space = rest
            .find_byte(HttpChar::Space.as_u8())
            .ok_or(RequestError::MalformedRequestLine)?;

        let method = Method::from_bytes(method_bytes).ok_or(RequestError::UnsupportedMethod)?;

        let path = &request_line[first_space + 1..first_space + 1 + second_space];

        // Reject empty paths and paths with leading/trailing spaces.
        // A leading space would indicate a double-space in the request line
        // (e.g. "GET  /path"), which causes path interpretation differences
        // between parsers — a classic routing-level security issue.
        if path.is_empty() || path[0] == HttpChar::Space || path[path.len() - 1] == HttpChar::Space
        {
            return Err(RequestError::MalformedRequestTarget);
        }

        // Reject control characters in the request target (RFC 7230 §3.1.1).
        if !path.is_valid_request_target() {
            return Err(RequestError::MalformedRequestTarget);
        }

        let version_bytes = &rest[second_space + 1..];
        let version =
            HttpVersion::from_bytes(version_bytes).ok_or(RequestError::UnsupportedHttpVersion)?;

        let mut headers = [Header::EMPTY; MAX_HDRS];
        let mut known = [u8::MAX; RequestHeader::COUNT];
        let mut header_count: usize = 0;
        let mut pos = line_end + 2;
        let mut found_end = false;

        while pos < header_bytes.len() {
            let remaining = &header_bytes[pos..];

            // Check for empty line (header terminator \r\n).
            // The length check above guarantees [0] and [1] are in bounds;
            // LLVM elides the bounds checks anyway.
            if remaining.len() >= 2
                && remaining[0] == HttpChar::CarriageReturn
                && remaining[1] == HttpChar::LineFeed
            {
                found_end = true;
                break;
            }

            // Fused single-pass: find colon + \r\n + validate TCHAR/value in one scan
            let span = scan_header_line(remaining)?;

            let name = &remaining[..span.colon];
            let value = remaining[span.colon + 1..span.line_end].trim_ows();

            if header_count >= MAX_HDRS {
                return Err(RequestError::TooManyHeaders);
            }
            headers[header_count] = Header::new(name, value);

            // Populate O(1) lookup table for known headers.
            // Reject duplicate Host, Content-Length, and Transfer-Encoding
            // headers (RFC 7230 §5.4, §3.3.3). Duplicate TE is a request
            // smuggling vector (RFC 7230 §3.3.3 item 3).
            #[allow(clippy::cast_possible_truncation)]
            if let Some(rh) = RequestHeader::from_bytes_ignore_case(name) {
                let slot = rh as usize;
                if known[slot] == u8::MAX {
                    known[slot] = header_count as u8;
                } else if matches!(
                    rh,
                    RequestHeader::Host
                        | RequestHeader::ContentLength
                        | RequestHeader::TransferEncoding
                ) {
                    return Err(RequestError::DuplicateHeader);
                }
            }

            header_count += 1;

            pos += span.line_end + 2;
        }

        if !found_end {
            return Err(RequestError::IncompleteHeaders);
        }

        // Use the O(1) lookup table for conflict detection — no extra scans.
        let has_te = known[RequestHeader::TransferEncoding as usize] != u8::MAX;
        let has_cl = known[RequestHeader::ContentLength as usize] != u8::MAX;

        // Validate Content-Length is a valid decimal number at parse time.
        // An invalid value that a proxy might interpret differently is a
        // request smuggling vector — reject it early rather than silently
        // treating it as "no body".
        if has_cl {
            let cl_idx = known[RequestHeader::ContentLength as usize] as usize;
            let cl_value = headers[cl_idx].value();
            if parse_content_length(cl_value).is_none() {
                return Err(RequestError::InvalidContentLength);
            }
        }

        // Validate Transfer-Encoding is "chunked" (case-insensitive).
        // RFC 7230 §3.3.3: if a TE we don't understand is received, we
        // MUST respond with 501 and close. Silently treating an unknown
        // TE as chunked would cause a desync with proxies.
        if has_te {
            let te_idx = known[RequestHeader::TransferEncoding as usize] as usize;
            if !headers[te_idx].value().eq_ignore_ascii_case(b"chunked") {
                return Err(RequestError::UnsupportedTransferEncoding);
            }
        }

        // RFC 7230 §3.3.3: reject requests with both Transfer-Encoding
        // and Content-Length, as this is a classic request smuggling vector.
        if has_te && has_cl {
            return Err(RequestError::ConflictingHeaders);
        }

        // Methods without body semantics should not carry Transfer-Encoding.
        // A TE header on these methods is a smuggling vector: a proxy may
        // forward the TE header while the origin ignores the body, causing
        // desync.
        if has_te && !method.can_have_body() {
            return Err(RequestError::ConflictingHeaders);
        }

        // RFC 7230 §5.4: HTTP/1.1 requests MUST include exactly one Host header.
        if matches!(version, HttpVersion::Http11) && known[RequestHeader::Host as usize] == u8::MAX
        {
            return Err(RequestError::MissingHostHeader);
        }

        Ok(Request {
            method,
            version,
            path,
            headers,
            header_count,
            known,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{Error, ParseErrorKind};
    use crate::headers::RequestHeader;

    // -----------------------------------------------------------------------
    // Basic parsing
    // -----------------------------------------------------------------------

    #[test]
    fn parse_simple_get() {
        let raw = b"GET /some/path HTTP/1.1\r\nHost: localhost:8080\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.method(), Method::Get);
        assert_eq!(req.version(), HttpVersion::Http11);
        assert_eq!(req.path(), b"/some/path");
        assert_eq!(req.header("Host"), Some(&b"localhost:8080"[..]));
        assert_eq!(req.header_count(), 1);
    }

    #[test]
    fn parse_root_path() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.path(), b"/");
    }

    #[test]
    fn parse_path_with_query_string() {
        let raw = b"GET /search?q=hello&lang=en HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.path(), b"/search?q=hello&lang=en");
    }

    #[test]
    fn parse_path_with_fragment() {
        let raw = b"GET /page#section HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.path(), b"/page#section");
    }

    #[test]
    fn parse_path_with_percent_encoding() {
        let raw = b"GET /hello%20world HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.path(), b"/hello%20world");
    }

    #[test]
    fn parse_long_path() {
        let path = "/articles/".to_string() + &"a".repeat(500);
        let raw = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let req: Request = Request::parse(raw.as_bytes()).unwrap();
        assert_eq!(req.path(), path.as_bytes());
    }

    #[test]
    fn parse_multiple_headers() {
        let raw = b"GET / HTTP/1.1\r\n\
                     Host: localhost\r\n\
                     Accept: text/html\r\n\
                     Connection: keep-alive\r\n\
                     \r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.header_count(), 3);
        assert_eq!(req.header("Host"), Some(&b"localhost"[..]));
        assert_eq!(req.header("Accept"), Some(&b"text/html"[..]));
        assert_eq!(req.header("Connection"), Some(&b"keep-alive"[..]));
    }

    // -----------------------------------------------------------------------
    // Header lookup
    // -----------------------------------------------------------------------

    #[test]
    fn headers_case_insensitive() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\nX-Custom: value\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.header("x-custom"), Some(&b"value"[..]));
        assert_eq!(req.header("X-CUSTOM"), Some(&b"value"[..]));
        assert_eq!(req.header("X-Custom"), Some(&b"value"[..]));
    }

    #[test]
    fn header_with_typed_enum() {
        let raw = b"GET / HTTP/1.1\r\nHost: example.com\r\nUser-Agent: test/1.0\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.header(RequestHeader::Host), Some(&b"example.com"[..]));
        assert_eq!(req.header(RequestHeader::UserAgent), Some(&b"test/1.0"[..]));
    }

    #[test]
    fn missing_header_returns_none() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.header("X-Missing"), None);
        assert_eq!(req.header(RequestHeader::Authorization), None);
    }

    #[test]
    fn header_value_with_colon() {
        let raw =
            b"GET / HTTP/1.1\r\nHost: localhost\r\nX-Url: http://example.com:8080/path\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(
            req.header("X-Url"),
            Some(&b"http://example.com:8080/path"[..])
        );
    }

    #[test]
    fn duplicate_unknown_headers_returns_first() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\nX-Dup: first\r\nX-Dup: second\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.header("X-Dup"), Some(&b"first"[..]));
        assert_eq!(req.header_count(), 3);
    }

    #[test]
    fn rejects_duplicate_host() {
        let raw = b"GET / HTTP/1.1\r\nHost: a.com\r\nHost: b.com\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(err, Error::Parse(ParseErrorKind::DuplicateHeader)));
    }

    #[test]
    fn rejects_duplicate_content_length() {
        let raw =
            b"GET / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nContent-Length: 5\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(err, Error::Parse(ParseErrorKind::DuplicateHeader)));
    }

    // -----------------------------------------------------------------------
    // String helpers
    // -----------------------------------------------------------------------

    #[test]
    fn path_str_valid_utf8() {
        let raw = b"GET /hello HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.path_str().unwrap(), "/hello");
    }

    #[test]
    fn path_str_invalid_utf8() {
        let mut raw = b"GET /".to_vec();
        raw.extend_from_slice(&[0xFF, 0xFE]);
        raw.extend_from_slice(b" HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let req: Request = Request::parse(&raw).unwrap();
        assert!(req.path_str().is_err());
    }

    #[test]
    fn header_str_valid_utf8() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.header_str("Host").unwrap(), Some("localhost"));
    }

    #[test]
    fn header_str_missing() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.header_str("X-Missing").unwrap(), None);
    }

    #[test]
    fn header_str_invalid_utf8() {
        let mut raw = b"GET / HTTP/1.1\r\nHost: localhost\r\nX-Bad: ".to_vec();
        raw.extend_from_slice(&[0xFF, 0xFE]);
        raw.extend_from_slice(b"\r\n\r\n");
        let req: Request = Request::parse(&raw).unwrap();
        assert!(req.header_str("X-Bad").is_err());
    }

    // -----------------------------------------------------------------------
    // Whitespace trimming (RFC 7230 §3.2.6)
    // -----------------------------------------------------------------------

    #[test]
    fn trims_leading_whitespace_from_value() {
        let raw = b"GET / HTTP/1.1\r\nHost:   localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.header("Host"), Some(&b"localhost"[..]));
    }

    #[test]
    fn trims_trailing_whitespace_from_value() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost   \r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.header("Host"), Some(&b"localhost"[..]));
    }

    #[test]
    fn trims_both_leading_and_trailing_whitespace() {
        let raw = b"GET / HTTP/1.1\r\nHost: \t localhost \t \r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.header("Host"), Some(&b"localhost"[..]));
    }

    #[test]
    fn header_with_empty_value_after_colon() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\nX-Empty:\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.header("X-Empty"), Some(&b""[..]));
    }

    #[test]
    fn header_with_only_whitespace_value() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\nX-Blank:   \r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.header("X-Blank"), Some(&b""[..]));
    }

    // -----------------------------------------------------------------------
    // Method and version
    // -----------------------------------------------------------------------

    #[test]
    fn method_is_get() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.method(), Method::Get);
        assert_eq!(req.method().as_str(), "GET");
    }

    #[test]
    fn version_http11() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.version(), HttpVersion::Http11);
    }

    #[test]
    fn version_http10() {
        let raw = b"GET / HTTP/1.0\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.version(), HttpVersion::Http10);
    }

    // -----------------------------------------------------------------------
    // Error cases
    // -----------------------------------------------------------------------

    #[test]
    fn rejects_unsupported_methods() {
        for method in [b"CONNECT" as &[u8], b"TRACE", b"FOOBAR"] {
            let raw = [method, b" /path HTTP/1.1\r\nHost: localhost\r\n\r\n"].concat();
            let err = Request::<DEFAULT_MAX_HEADERS>::parse(&raw).unwrap_err();
            assert!(matches!(
                err,
                Error::Parse(ParseErrorKind::UnsupportedMethod)
            ));
        }
    }

    #[test]
    fn parse_all_methods() {
        let cases: &[(&[u8], Method)] = &[
            (b"GET", Method::Get),
            (b"HEAD", Method::Head),
            (b"POST", Method::Post),
            (b"PUT", Method::Put),
            (b"DELETE", Method::Delete),
            (b"PATCH", Method::Patch),
            (b"OPTIONS", Method::Options),
        ];
        for (method_bytes, expected) in cases {
            let raw = [*method_bytes, b" /path HTTP/1.1\r\nHost: localhost\r\n\r\n"].concat();
            let req: Request = Request::parse(&raw).unwrap();
            assert_eq!(req.method(), *expected);
        }
    }

    #[test]
    fn parse_head_request() {
        let raw = b"HEAD /resource HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.method(), Method::Head);
        assert_eq!(req.method().as_str(), "HEAD");
        assert_eq!(req.path(), b"/resource");
    }

    #[test]
    fn empty_input() {
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(b"").unwrap_err();
        assert!(matches!(err, Error::Parse(ParseErrorKind::NoRequestLine)));
    }

    #[test]
    fn no_crlf_in_input() {
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(b"GET / HTTP/1.1").unwrap_err();
        assert!(matches!(err, Error::Parse(ParseErrorKind::NoRequestLine)));
    }

    #[test]
    fn request_line_no_spaces() {
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(b"GARBAGE\r\n\r\n").unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::MalformedRequestLine)
        ));
    }

    #[test]
    fn request_line_one_space_only() {
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(b"GET /path\r\n\r\n").unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::MalformedRequestLine)
        ));
    }

    #[test]
    fn rejects_invalid_http_version() {
        let raw = b"GET / HTTP/2.0\r\nHost: localhost\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::UnsupportedHttpVersion)
        ));
    }

    #[test]
    fn rejects_non_http_protocol() {
        let raw = b"GET / SMTP/1.0\r\nHost: localhost\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::UnsupportedHttpVersion)
        ));
    }

    #[test]
    fn accepts_http_1_0() {
        let raw = b"GET / HTTP/1.0\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.path(), b"/");
    }

    #[test]
    fn binary_path_high_bytes_allowed() {
        let mut raw = b"GET /".to_vec();
        raw.extend_from_slice(&[0xFF, 0xFE]);
        raw.extend_from_slice(b" HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let req: Request = Request::parse(&raw).unwrap();
        assert_eq!(&req.path()[..1], b"/");
        assert!(req.path_str().is_err());
    }

    #[test]
    fn rejects_path_with_null_byte() {
        let raw = b"GET /file.txt\x00.jpg HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::MalformedRequestTarget)
        ));
    }

    #[test]
    fn rejects_path_with_control_chars() {
        let raw = b"GET /bad\x01path HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::MalformedRequestTarget)
        ));
    }

    #[test]
    fn rejects_incomplete_headers() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::IncompleteHeaders)
        ));
    }

    // -----------------------------------------------------------------------
    // Header validation (RFC 7230)
    // -----------------------------------------------------------------------

    #[test]
    fn rejects_header_without_colon() {
        let raw = b"GET / HTTP/1.1\r\nNoColonHere\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(err, Error::Parse(ParseErrorKind::MalformedHeader)));
    }

    #[test]
    fn rejects_header_name_with_space() {
        let raw = b"GET / HTTP/1.1\r\nBad Name: value\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(err, Error::Parse(ParseErrorKind::MalformedHeader)));
    }

    #[test]
    fn rejects_empty_header_name() {
        let raw = b"GET / HTTP/1.1\r\n: value\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(err, Error::Parse(ParseErrorKind::MalformedHeader)));
    }

    #[test]
    fn rejects_header_name_with_control_char() {
        let raw = b"GET / HTTP/1.1\r\nBad\x01Name: value\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(err, Error::Parse(ParseErrorKind::MalformedHeader)));
    }

    #[test]
    fn rejects_header_value_with_nul() {
        let raw = b"GET / HTTP/1.1\r\nHost: bad\x00value\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(err, Error::Parse(ParseErrorKind::MalformedHeader)));
    }

    #[test]
    fn accepts_valid_tchar_header_names() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\nX-My_Header.v2: ok\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.header("X-My_Header.v2"), Some(&b"ok"[..]));
    }

    // -----------------------------------------------------------------------
    // Const generic MAX_HDRS
    // -----------------------------------------------------------------------

    #[test]
    fn headers_returns_parsed_slice() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\nAccept: text/html\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        let hdrs = req.headers();
        assert_eq!(hdrs.len(), 2);
        assert_eq!(hdrs[0].name(), b"Host");
        assert_eq!(hdrs[0].value(), b"localhost");
        assert_eq!(hdrs[1].name(), b"Accept");
        assert_eq!(hdrs[1].value(), b"text/html");
    }

    #[test]
    fn custom_small_header_capacity_exact_fit() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\nA: 1\r\n\r\n";
        let req: Request<'_, 2> = Request::parse(raw).unwrap();
        assert_eq!(req.header_count(), 2);
        assert_eq!(req.header(RequestHeader::Host), Some(&b"localhost"[..]));
        assert_eq!(req.header("A"), Some(&b"1"[..]));
    }

    #[test]
    fn too_many_headers_returns_error() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\nA: 1\r\nB: 2\r\n\r\n";
        let err = Request::<2>::parse(raw).unwrap_err();
        assert!(matches!(err, Error::Parse(ParseErrorKind::TooManyHeaders)));
    }

    #[test]
    fn custom_large_header_capacity() {
        let mut raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n".to_vec();
        for i in 0..63 {
            raw.extend_from_slice(format!("X-H-{i}: v{i}\r\n").as_bytes());
        }
        raw.extend_from_slice(b"\r\n");
        let req: Request<'_, 64> = Request::parse(&raw).unwrap();
        assert_eq!(req.header_count(), 64);
        assert_eq!(req.header("X-H-0"), Some(&b"v0"[..]));
        assert_eq!(req.header("X-H-62"), Some(&b"v62"[..]));
    }

    // -----------------------------------------------------------------------
    // Request::read (from a reader)
    // -----------------------------------------------------------------------

    #[test]
    fn read_from_cursor() {
        let data = b"GET /hello HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let mut cursor = std::io::Cursor::new(&data[..]);
        let mut buf = [0u8; DEFAULT_MAX_HEADER_SIZE];
        let result: ReadRequest = Request::read(&mut cursor, &mut buf).unwrap();
        assert_eq!(result.request.path(), b"/hello");
        assert_eq!(result.request.header("Host"), Some(&b"localhost"[..]));
        assert_eq!(result.body_offset, data.len());
        assert_eq!(result.bytes_read, data.len());
    }

    #[test]
    fn read_returns_body_offset_and_prefetch() {
        let data = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\nbody data here";
        let mut cursor = std::io::Cursor::new(&data[..]);
        let mut buf = [0u8; DEFAULT_MAX_HEADER_SIZE];
        let result: ReadRequest = Request::read(&mut cursor, &mut buf).unwrap();
        let header_len = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n".len();
        assert_eq!(result.body_offset, header_len);
        assert_eq!(result.prefetch, b"body data here");
    }

    #[test]
    fn read_connection_closed() {
        let mut cursor = std::io::Cursor::new(b"" as &[u8]);
        let mut buf = [0u8; DEFAULT_MAX_HEADER_SIZE];
        let err = Request::<DEFAULT_MAX_HEADERS>::read(&mut cursor, &mut buf).unwrap_err();
        assert!(matches!(
            err.error,
            Error::Parse(ParseErrorKind::ConnectionClosed)
        ));
        assert_eq!(err.bytes_read, 0);
    }

    #[test]
    fn read_headers_too_large() {
        let data = b"GET /path HTTP/1.1\r\nHost: localhost:8080\r\n\r\n";
        let mut cursor = std::io::Cursor::new(&data[..]);
        let mut buf = [0u8; 32];
        let err = Request::<DEFAULT_MAX_HEADERS>::read(&mut cursor, &mut buf).unwrap_err();
        assert!(matches!(
            err.error,
            Error::Parse(ParseErrorKind::HeadersTooLarge)
        ));
        assert_eq!(err.bytes_read, 32);
    }

    // -----------------------------------------------------------------------
    // Error display
    // -----------------------------------------------------------------------

    #[test]
    fn error_display_messages() {
        assert_eq!(
            ParseErrorKind::HeadersTooLarge.to_string(),
            "headers too large"
        );
        assert_eq!(
            ParseErrorKind::ConnectionClosed.to_string(),
            "connection closed before headers complete"
        );
        assert_eq!(ParseErrorKind::NoRequestLine.to_string(), "no request line");
        assert_eq!(
            ParseErrorKind::IncompleteHeaders.to_string(),
            "headers not terminated by \\r\\n\\r\\n"
        );
        assert_eq!(
            ParseErrorKind::MalformedRequestLine.to_string(),
            "malformed request line"
        );
        assert_eq!(
            ParseErrorKind::MalformedRequestTarget.to_string(),
            "request target contains invalid byte"
        );
        assert_eq!(
            ParseErrorKind::UnsupportedMethod.to_string(),
            "unsupported method"
        );
        assert_eq!(
            ParseErrorKind::UnsupportedHttpVersion.to_string(),
            "unsupported HTTP version"
        );
        assert_eq!(
            ParseErrorKind::TooManyHeaders.to_string(),
            "too many headers"
        );
        assert_eq!(
            ParseErrorKind::MalformedHeader.to_string(),
            "malformed header line"
        );
        assert_eq!(
            ParseErrorKind::MissingHostHeader.to_string(),
            "missing required Host header"
        );
        assert_eq!(
            ParseErrorKind::DuplicateHeader.to_string(),
            "duplicate header not allowed"
        );
        assert_eq!(
            ParseErrorKind::ConflictingHeaders.to_string(),
            "conflicting Transfer-Encoding and Content-Length"
        );
        assert_eq!(
            ParseErrorKind::InvalidContentLength.to_string(),
            "invalid Content-Length value"
        );
        assert_eq!(
            ParseErrorKind::UnsupportedTransferEncoding.to_string(),
            "unsupported Transfer-Encoding (only chunked is supported)"
        );
    }

    // -----------------------------------------------------------------------
    // Security: Host header requirement (RFC 7230 §5.4)
    // -----------------------------------------------------------------------

    #[test]
    fn http11_requires_host_header() {
        let raw = b"GET / HTTP/1.1\r\nAccept: text/html\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::MissingHostHeader)
        ));
    }

    #[test]
    fn http10_allows_missing_host() {
        let raw = b"GET / HTTP/1.0\r\nAccept: text/html\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.header(RequestHeader::Host), None);
    }

    // -----------------------------------------------------------------------
    // Security: Transfer-Encoding / Content-Length conflict (RFC 7230 §3.3.3)
    // -----------------------------------------------------------------------

    #[test]
    fn rejects_transfer_encoding_with_content_length() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 10\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::ConflictingHeaders)
        ));
    }

    #[test]
    fn rejects_duplicate_transfer_encoding() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: identity\r\nTransfer-Encoding: chunked\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(err, Error::Parse(ParseErrorKind::DuplicateHeader)));
    }

    #[test]
    fn rejects_transfer_encoding_on_bodyless_methods() {
        for method in [b"GET" as &[u8], b"HEAD"] {
            let raw = [
                method,
                b" / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n",
            ]
            .concat();
            let err = Request::<DEFAULT_MAX_HEADERS>::parse(&raw).unwrap_err();
            assert!(
                matches!(err, Error::Parse(ParseErrorKind::ConflictingHeaders)),
                "{} should reject Transfer-Encoding",
                std::str::from_utf8(method).unwrap()
            );
        }
    }

    #[test]
    fn allows_transfer_encoding_on_body_methods() {
        for method in [b"POST" as &[u8], b"PUT", b"DELETE", b"PATCH", b"OPTIONS"] {
            let raw = [
                method,
                b" / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n",
            ]
            .concat();
            let req: Request = Request::parse(&raw).unwrap();
            assert_eq!(
                req.header(RequestHeader::TransferEncoding),
                Some(&b"chunked"[..])
            );
        }
    }

    // -----------------------------------------------------------------------
    // Security: Content-Length and Transfer-Encoding validation
    // -----------------------------------------------------------------------

    #[test]
    fn rejects_invalid_content_length() {
        let raw = b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: abc\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::InvalidContentLength)
        ));
    }

    #[test]
    fn rejects_negative_content_length() {
        let raw = b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: -1\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::InvalidContentLength)
        ));
    }

    #[test]
    fn rejects_empty_content_length() {
        let raw = b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: \r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::InvalidContentLength)
        ));
    }

    #[test]
    fn rejects_unsupported_transfer_encoding() {
        let raw = b"POST / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::UnsupportedTransferEncoding)
        ));
    }

    #[test]
    fn accepts_chunked_case_insensitive() {
        let raw = b"POST / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: Chunked\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.body_kind(), crate::body::BodyKind::Chunked);
    }

    // -----------------------------------------------------------------------
    // Security: request line double-space / path confusion
    // -----------------------------------------------------------------------

    #[test]
    fn rejects_double_space_in_request_line() {
        let raw = b"GET  /path HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::MalformedRequestTarget)
        ));
    }

    #[test]
    fn rejects_trailing_space_in_path() {
        let raw = b"GET /path  HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let err = Request::<DEFAULT_MAX_HEADERS>::parse(raw).unwrap_err();
        assert!(matches!(
            err,
            Error::Parse(ParseErrorKind::MalformedRequestTarget)
                | Error::Parse(ParseErrorKind::UnsupportedHttpVersion)
        ));
    }

    // -----------------------------------------------------------------------
    // O(1) lookup: If-Modified-Since regression
    // -----------------------------------------------------------------------

    #[test]
    fn if_modified_since_o1_lookup() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\nIf-Modified-Since: Sat, 29 Oct 2024 19:43:31 GMT\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(
            req.header(RequestHeader::IfModifiedSince),
            Some(&b"Sat, 29 Oct 2024 19:43:31 GMT"[..])
        );
    }

    #[test]
    fn error_converts_to_io_error() {
        let err = Error::Parse(ParseErrorKind::UnsupportedMethod);
        let io_err: std::io::Error = err.into();
        assert_eq!(io_err.kind(), std::io::ErrorKind::InvalidData);
    }

    // -----------------------------------------------------------------------
    // content_length() and body_kind()
    // -----------------------------------------------------------------------

    #[test]
    fn content_length_present() {
        let raw = b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 42\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.content_length(), Some(42));
    }

    #[test]
    fn content_length_zero() {
        let raw = b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.content_length(), Some(0));
    }

    #[test]
    fn content_length_absent() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.content_length(), None);
    }

    #[test]
    fn body_kind_none_for_get() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.body_kind(), crate::body::BodyKind::None);
    }

    #[test]
    fn body_kind_content_length() {
        let raw = b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.body_kind(), crate::body::BodyKind::ContentLength(5));
    }

    #[test]
    fn body_kind_chunked() {
        let raw = b"POST / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n";
        let req: Request = Request::parse(raw).unwrap();
        assert_eq!(req.body_kind(), crate::body::BodyKind::Chunked);
    }

    // -----------------------------------------------------------------------
    // stream_body_to()
    // -----------------------------------------------------------------------

    #[test]
    fn stream_body_get_no_body() {
        let data = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let mut buf = [0u8; 1024];
        let rr = Request::<DEFAULT_MAX_HEADERS>::read(&data[..], &mut buf).unwrap();

        let mut body = Vec::new();
        let n = rr.stream_body_to(&mut &b""[..], &mut body).unwrap();
        assert_eq!(n, 0);
        assert!(body.is_empty());
    }

    #[test]
    fn stream_body_content_length_all_in_prefetch() {
        let data = b"POST /api HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\n\r\nhello";
        let mut buf = [0u8; 1024];
        let rr = Request::<DEFAULT_MAX_HEADERS>::read(&data[..], &mut buf).unwrap();
        assert_eq!(rr.request.method(), Method::Post);
        assert_eq!(rr.prefetch, b"hello");

        let mut body = Vec::new();
        let n = rr.stream_body_to(&mut &b""[..], &mut body).unwrap();
        assert_eq!(n, 5);
        assert_eq!(body, b"hello");
    }

    #[test]
    fn stream_body_content_length_from_reader() {
        // Only headers in the buffer, body comes from reader.
        let data = b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 11\r\n\r\n";
        let mut buf = [0u8; 1024];
        let rr = Request::<DEFAULT_MAX_HEADERS>::read(&data[..], &mut buf).unwrap();
        assert!(rr.prefetch.is_empty());

        let mut body = Vec::new();
        let n = rr
            .stream_body_to(&mut &b"hello world"[..], &mut body)
            .unwrap();
        assert_eq!(n, 11);
        assert_eq!(body, b"hello world");
    }

    #[test]
    fn stream_body_chunked() {
        let data = b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n";
        let mut buf = [0u8; 1024];
        let rr = Request::<DEFAULT_MAX_HEADERS>::read(&data[..], &mut buf).unwrap();

        let chunks = &b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"[..];
        let mut body = Vec::new();
        let n = rr.stream_body_to(&mut &*chunks, &mut body).unwrap();
        assert_eq!(n, 11);
        assert_eq!(body, b"hello world");
    }

    #[test]
    fn stream_body_to_file_like_writer() {
        // Demonstrate streaming to any Write — here, io::sink().
        let data = b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\n\r\nhello";
        let mut buf = [0u8; 1024];
        let rr = Request::<DEFAULT_MAX_HEADERS>::read(&data[..], &mut buf).unwrap();

        let n = rr
            .stream_body_to(&mut &b""[..], &mut std::io::sink())
            .unwrap();
        assert_eq!(n, 5);
    }
}
