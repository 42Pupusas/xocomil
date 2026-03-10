use std::fmt;
use std::io::{self, Read};

use super::HeaderName;

/// Default maximum byte size for HTTP headers (8 KiB).
pub const DEFAULT_MAX_HEADER_SIZE: usize = 8192;

/// Default maximum number of headers to parse.
pub const DEFAULT_MAX_HEADERS: usize = 32;

#[derive(Debug)]
pub enum RequestError {
    Io(io::Error),
    HeadersTooLarge,
    ConnectionClosed,
    NoRequestLine,
    IncompleteHeaders,
    MalformedRequestLine,
    UnsupportedMethod,
    UnsupportedHttpVersion,
    TooManyHeaders,
    InvalidEncoding,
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
            Self::UnsupportedMethod => write!(f, "unsupported method"),
            Self::UnsupportedHttpVersion => write!(f, "unsupported HTTP version"),
            Self::TooManyHeaders => write!(f, "too many headers"),
            Self::InvalidEncoding => write!(f, "invalid UTF-8 in request"),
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

/// Parsed HTTP/1.1 request (headers only — body is NOT consumed).
/// Zero-copy: all slices borrow directly from the caller's buffer.
///
/// The const generic `MAX_HDRS` controls the maximum number of headers
/// stored. Defaults to [`DEFAULT_MAX_HEADERS`] (32).
#[must_use]
pub struct Request<'a, const MAX_HDRS: usize = DEFAULT_MAX_HEADERS> {
    path: &'a [u8],
    headers: [(&'a [u8], &'a [u8]); MAX_HDRS],
    header_count: usize,
}

impl<const MAX_HDRS: usize> std::fmt::Debug for Request<'_, MAX_HDRS> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Request")
            .field("path", &self.path_str())
            .field("header_count", &self.header_count)
            .finish()
    }
}

impl<'a, const MAX_HDRS: usize> Request<'a, MAX_HDRS> {
    /// Returns the request path as raw bytes.
    #[inline]
    #[must_use]
    pub const fn path(&self) -> &'a [u8] {
        self.path
    }

    /// Returns the request path as a UTF-8 string.
    ///
    /// # Errors
    ///
    /// Returns `std::str::Utf8Error` if the path is not valid UTF-8.
    #[inline]
    pub const fn path_str(&self) -> Result<&'a str, std::str::Utf8Error> {
        std::str::from_utf8(self.path)
    }

    /// Look up a header value by name (case-insensitive).
    /// Returns the raw bytes of the value.
    #[inline]
    #[allow(clippy::needless_pass_by_value)]
    pub fn header(&self, name: impl HeaderName) -> Option<&'a [u8]> {
        let name_bytes = name.as_header_bytes();
        for i in 0..self.header_count {
            let (hdr_name, _) = self.headers[i];
            if hdr_name.eq_ignore_ascii_case(name_bytes) {
                return Some(self.headers[i].1);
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
    #[allow(clippy::needless_pass_by_value)]
    pub fn header_str(
        &self,
        name: impl HeaderName,
    ) -> Result<Option<&'a str>, std::str::Utf8Error> {
        self.header(name)
            .map_or(Ok(None), |v| std::str::from_utf8(v).map(Some))
    }

    /// Returns the number of parsed headers.
    #[inline]
    #[must_use]
    pub const fn header_count(&self) -> usize {
        self.header_count
    }
}

/// Read HTTP headers from a reader into the caller-provided buffer.
/// Returns the parsed request borrowing from `buf`.
///
/// Both `BUF_SIZE` and `MAX_HDRS` can be customised via const generics.
/// Defaults are [`DEFAULT_MAX_HEADER_SIZE`] and [`DEFAULT_MAX_HEADERS`].
///
/// # Errors
///
/// Returns `RequestError` if the reader closes prematurely, headers exceed
/// `BUF_SIZE`, or the request is malformed.
pub fn read_request<'a, const BUF_SIZE: usize, const MAX_HDRS: usize>(
    reader: &mut impl Read,
    buf: &'a mut [u8; BUF_SIZE],
) -> Result<Request<'a, MAX_HDRS>, RequestError> {
    let mut filled = 0;

    let header_end = loop {
        if filled >= BUF_SIZE {
            return Err(RequestError::HeadersTooLarge);
        }

        let n = reader.read(&mut buf[filled..])?;
        if n == 0 {
            return Err(RequestError::ConnectionClosed);
        }
        filled += n;

        let search_start = filled.saturating_sub(n + 3);
        if let Some(pos) = find_header_end(&buf[..filled], search_start) {
            break pos;
        }
    };

    parse_headers(&buf[..header_end])
}

fn find_header_end(buf: &[u8], start: usize) -> Option<usize> {
    let len = buf.len();
    if len < 4 {
        return None;
    }
    let end = len - 3;
    let mut i = start;
    while i < end {
        if buf[i] == b'\r' && buf[i + 1] == b'\n' && buf[i + 2] == b'\r' && buf[i + 3] == b'\n' {
            return Some(i + 4);
        }
        i += 1;
    }
    None
}

/// Find the first occurrence of `needle` in `buf`.
#[inline]
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_ptr_alignment
)]
fn find_byte(buf: &[u8], needle: u8) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{
            __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
        };
        let len = buf.len();
        // Safety: SSE2 is guaranteed on all x86-64 processors.
        // All loads stay within `buf[i..i+16]` where `i + 16 <= len`.
        // `_mm_loadu_si128` performs an unaligned load, so the cast is safe.
        unsafe {
            let nv = _mm_set1_epi8(needle as i8);
            let mut i = 0;

            while i + 16 <= len {
                let chunk = _mm_loadu_si128(buf.as_ptr().add(i).cast::<__m128i>());
                let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(chunk, nv)) as u32;
                if mask != 0 {
                    return Some(i + mask.trailing_zeros() as usize);
                }
                i += 16;
            }

            // Scalar tail
            while i < len {
                if *buf.get_unchecked(i) == needle {
                    return Some(i);
                }
                i += 1;
            }

            None
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        buf.iter().position(|&b| b == needle)
    }
}

/// Find the position of the next `\r\n` starting from `start`.
#[inline]
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_ptr_alignment
)]
fn find_crlf(buf: &[u8], start: usize) -> Option<usize> {
    let len = buf.len();
    if len < 2 {
        return None;
    }
    let end = len - 1;

    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{
            __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
        };
        // Safety: SSE2 is guaranteed on all x86-64 processors.
        // All loads stay within `buf[i..i+16]` where `i + 16 <= len`.
        // `_mm_loadu_si128` performs an unaligned load, so the cast is safe.
        unsafe {
            let cr = _mm_set1_epi8(b'\r' as i8);
            let mut i = start;

            while i + 16 <= len {
                let chunk = _mm_loadu_si128(buf.as_ptr().add(i).cast::<__m128i>());
                let mut mask = _mm_movemask_epi8(_mm_cmpeq_epi8(chunk, cr)) as u32;

                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    let pos = i + bit;
                    if pos < end && *buf.get_unchecked(pos + 1) == b'\n' {
                        return Some(pos);
                    }
                    mask &= mask - 1;
                }

                i += 16;
            }

            // Scalar tail for remaining < 16 bytes.
            while i < end {
                if *buf.get_unchecked(i) == b'\r' && *buf.get_unchecked(i + 1) == b'\n' {
                    return Some(i);
                }
                i += 1;
            }

            None
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut i = start;
        while i < end {
            if buf[i] == b'\r' && buf[i + 1] == b'\n' {
                return Some(i);
            }
            i += 1;
        }
        None
    }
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
/// Returns `RequestError` if the request is malformed, the method is not
/// GET, or the `\r\n\r\n` terminator is missing.
pub fn parse_headers<const MAX_HDRS: usize>(
    header_bytes: &[u8],
) -> Result<Request<'_, MAX_HDRS>, RequestError> {
    let line_end = find_crlf(header_bytes, 0).ok_or(RequestError::NoRequestLine)?;

    let request_line = &header_bytes[..line_end];

    let first_space = find_byte(request_line, b' ').ok_or(RequestError::MalformedRequestLine)?;

    let method_bytes = &request_line[..first_space];
    let rest = &request_line[first_space + 1..];

    let second_space = find_byte(rest, b' ').ok_or(RequestError::MalformedRequestLine)?;

    // Only accept GET requests
    if method_bytes != b"GET" {
        return Err(RequestError::UnsupportedMethod);
    }

    // Validate HTTP version
    let version = &rest[second_space + 1..];
    if version != b"HTTP/1.1" && version != b"HTTP/1.0" {
        return Err(RequestError::UnsupportedHttpVersion);
    }

    let path = &request_line[first_space + 1..first_space + 1 + second_space];

    let mut headers = [(&b""[..], &b""[..]); MAX_HDRS];
    let mut header_count: usize = 0;
    let mut pos = line_end + 2;
    let mut found_end = false;

    while pos < header_bytes.len() {
        let remaining = &header_bytes[pos..];

        let Some(hdr_end) = find_crlf(remaining, 0) else {
            break; // no \r\n → incomplete
        };

        if hdr_end == 0 {
            found_end = true;
            break;
        }

        let line = &remaining[..hdr_end];
        if let Some(colon) = find_byte(line, b':') {
            let name = &remaining[..colon];
            let value_raw = &remaining[colon + 1..hdr_end];

            // Trim leading OWS
            let value_start = value_raw
                .iter()
                .position(|&b| b != b' ' && b != b'\t')
                .unwrap_or(value_raw.len());

            // Trim trailing OWS (RFC 7230 §3.2.6)
            let value_end = value_raw[value_start..]
                .iter()
                .rposition(|&b| b != b' ' && b != b'\t')
                .map_or(value_start, |p| value_start + p + 1);

            let value = &value_raw[value_start..value_end];

            if header_count >= MAX_HDRS {
                return Err(RequestError::TooManyHeaders);
            }
            headers[header_count] = (name, value);
            header_count += 1;
        }

        pos += hdr_end + 2;
    }

    if !found_end {
        return Err(RequestError::IncompleteHeaders);
    }

    Ok(Request {
        path,
        headers,
        header_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::RequestHeader;

    // -----------------------------------------------------------------------
    // Basic parsing
    // -----------------------------------------------------------------------

    #[test]
    fn parse_simple_get() {
        let raw = b"GET /some/path HTTP/1.1\r\nHost: localhost:8080\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.path(), b"/some/path");
        assert_eq!(req.header("Host"), Some(&b"localhost:8080"[..]));
        assert_eq!(req.header_count(), 1);
    }

    #[test]
    fn parse_root_path() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.path(), b"/");
    }

    #[test]
    fn parse_path_with_query_string() {
        let raw = b"GET /search?q=hello&lang=en HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.path(), b"/search?q=hello&lang=en");
    }

    #[test]
    fn parse_path_with_fragment() {
        let raw = b"GET /page#section HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.path(), b"/page#section");
    }

    #[test]
    fn parse_path_with_percent_encoding() {
        let raw = b"GET /hello%20world HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.path(), b"/hello%20world");
    }

    #[test]
    fn parse_long_path() {
        let path = "/articles/".to_string() + &"a".repeat(500);
        let raw = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let req: Request = parse_headers(raw.as_bytes()).unwrap();
        assert_eq!(req.path(), path.as_bytes());
    }

    #[test]
    fn parse_multiple_headers() {
        let raw = b"GET / HTTP/1.1\r\n\
                     Host: localhost\r\n\
                     Accept: text/html\r\n\
                     Connection: keep-alive\r\n\
                     \r\n";
        let req: Request = parse_headers(raw).unwrap();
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
        let raw = b"GET / HTTP/1.1\r\nX-Custom: value\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.header("x-custom"), Some(&b"value"[..]));
        assert_eq!(req.header("X-CUSTOM"), Some(&b"value"[..]));
        assert_eq!(req.header("X-Custom"), Some(&b"value"[..]));
    }

    #[test]
    fn header_with_typed_enum() {
        let raw = b"GET / HTTP/1.1\r\nHost: example.com\r\nUser-Agent: test/1.0\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.header(RequestHeader::Host), Some(&b"example.com"[..]));
        assert_eq!(req.header(RequestHeader::UserAgent), Some(&b"test/1.0"[..]));
    }

    #[test]
    fn missing_header_returns_none() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.header("X-Missing"), None);
        assert_eq!(req.header(RequestHeader::Authorization), None);
    }

    #[test]
    fn header_value_with_colon() {
        let raw = b"GET / HTTP/1.1\r\nX-Url: http://example.com:8080/path\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(
            req.header("X-Url"),
            Some(&b"http://example.com:8080/path"[..])
        );
    }

    #[test]
    fn duplicate_headers_returns_first() {
        let raw = b"GET / HTTP/1.1\r\nX-Dup: first\r\nX-Dup: second\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.header("X-Dup"), Some(&b"first"[..]));
        assert_eq!(req.header_count(), 2);
    }

    // -----------------------------------------------------------------------
    // String helpers
    // -----------------------------------------------------------------------

    #[test]
    fn path_str_valid_utf8() {
        let raw = b"GET /hello HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.path_str().unwrap(), "/hello");
    }

    #[test]
    fn path_str_invalid_utf8() {
        let mut raw = b"GET /".to_vec();
        raw.extend_from_slice(&[0xFF, 0xFE]);
        raw.extend_from_slice(b" HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let req: Request = parse_headers(&raw).unwrap();
        assert!(req.path_str().is_err());
    }

    #[test]
    fn header_str_valid_utf8() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.header_str("Host").unwrap(), Some("localhost"));
    }

    #[test]
    fn header_str_missing() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.header_str("X-Missing").unwrap(), None);
    }

    #[test]
    fn header_str_invalid_utf8() {
        let mut raw = b"GET / HTTP/1.1\r\nX-Bad: ".to_vec();
        raw.extend_from_slice(&[0xFF, 0xFE]);
        raw.extend_from_slice(b"\r\n\r\n");
        let req: Request = parse_headers(&raw).unwrap();
        assert!(req.header_str("X-Bad").is_err());
    }

    // -----------------------------------------------------------------------
    // Whitespace trimming (RFC 7230 §3.2.6)
    // -----------------------------------------------------------------------

    #[test]
    fn trims_leading_whitespace_from_value() {
        let raw = b"GET / HTTP/1.1\r\nHost:   localhost\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.header("Host"), Some(&b"localhost"[..]));
    }

    #[test]
    fn trims_trailing_whitespace_from_value() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost   \r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.header("Host"), Some(&b"localhost"[..]));
    }

    #[test]
    fn trims_both_leading_and_trailing_whitespace() {
        let raw = b"GET / HTTP/1.1\r\nHost: \t localhost \t \r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.header("Host"), Some(&b"localhost"[..]));
    }

    #[test]
    fn header_with_empty_value_after_colon() {
        let raw = b"GET / HTTP/1.1\r\nX-Empty:\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.header("X-Empty"), Some(&b""[..]));
    }

    #[test]
    fn header_with_only_whitespace_value() {
        let raw = b"GET / HTTP/1.1\r\nX-Blank:   \r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.header("X-Blank"), Some(&b""[..]));
    }

    // -----------------------------------------------------------------------
    // Error cases
    // -----------------------------------------------------------------------

    #[test]
    fn rejects_non_get() {
        for method in [
            b"POST" as &[u8],
            b"PUT",
            b"DELETE",
            b"PATCH",
            b"HEAD",
            b"OPTIONS",
        ] {
            let raw = [method, b" /path HTTP/1.1\r\n\r\n"].concat();
            let err = parse_headers::<DEFAULT_MAX_HEADERS>(&raw).unwrap_err();
            assert!(matches!(err, RequestError::UnsupportedMethod));
        }
    }

    #[test]
    fn empty_input() {
        let err = parse_headers::<DEFAULT_MAX_HEADERS>(b"").unwrap_err();
        assert!(matches!(err, RequestError::NoRequestLine));
    }

    #[test]
    fn no_crlf_in_input() {
        let err = parse_headers::<DEFAULT_MAX_HEADERS>(b"GET / HTTP/1.1").unwrap_err();
        assert!(matches!(err, RequestError::NoRequestLine));
    }

    #[test]
    fn request_line_no_spaces() {
        let err = parse_headers::<DEFAULT_MAX_HEADERS>(b"GARBAGE\r\n\r\n").unwrap_err();
        assert!(matches!(err, RequestError::MalformedRequestLine));
    }

    #[test]
    fn request_line_one_space_only() {
        let err = parse_headers::<DEFAULT_MAX_HEADERS>(b"GET /path\r\n\r\n").unwrap_err();
        assert!(matches!(err, RequestError::MalformedRequestLine));
    }

    #[test]
    fn rejects_invalid_http_version() {
        let raw = b"GET / HTTP/2.0\r\nHost: localhost\r\n\r\n";
        let err = parse_headers::<DEFAULT_MAX_HEADERS>(raw).unwrap_err();
        assert!(matches!(err, RequestError::UnsupportedHttpVersion));
    }

    #[test]
    fn rejects_non_http_protocol() {
        let raw = b"GET / SMTP/1.0\r\nHost: localhost\r\n\r\n";
        let err = parse_headers::<DEFAULT_MAX_HEADERS>(raw).unwrap_err();
        assert!(matches!(err, RequestError::UnsupportedHttpVersion));
    }

    #[test]
    fn accepts_http_1_0() {
        let raw = b"GET / HTTP/1.0\r\nHost: localhost\r\n\r\n";
        let req: Request = parse_headers(raw).unwrap();
        assert_eq!(req.path(), b"/");
    }

    #[test]
    fn binary_path_parses_successfully() {
        let mut raw = b"GET /".to_vec();
        raw.extend_from_slice(&[0xFF, 0xFE]);
        raw.extend_from_slice(b" HTTP/1.1\r\n\r\n");
        let req: Request = parse_headers(&raw).unwrap();
        assert_eq!(&req.path()[..1], b"/");
        assert!(req.path_str().is_err());
    }

    #[test]
    fn rejects_incomplete_headers() {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n";
        let err = parse_headers::<DEFAULT_MAX_HEADERS>(raw).unwrap_err();
        assert!(matches!(err, RequestError::IncompleteHeaders));
    }

    // -----------------------------------------------------------------------
    // Const generic MAX_HDRS
    // -----------------------------------------------------------------------

    #[test]
    fn custom_small_header_capacity_exact_fit() {
        let raw = b"GET / HTTP/1.1\r\nA: 1\r\nB: 2\r\n\r\n";
        let req: Request<'_, 2> = parse_headers(raw).unwrap();
        assert_eq!(req.header_count(), 2);
        assert_eq!(req.header("A"), Some(&b"1"[..]));
        assert_eq!(req.header("B"), Some(&b"2"[..]));
    }

    #[test]
    fn too_many_headers_returns_error() {
        let raw = b"GET / HTTP/1.1\r\nA: 1\r\nB: 2\r\nC: 3\r\n\r\n";
        let err = parse_headers::<2>(raw).unwrap_err();
        assert!(matches!(err, RequestError::TooManyHeaders));
    }

    #[test]
    fn custom_large_header_capacity() {
        let mut raw = b"GET / HTTP/1.1\r\n".to_vec();
        for i in 0..64 {
            raw.extend_from_slice(format!("X-H-{i}: v{i}\r\n").as_bytes());
        }
        raw.extend_from_slice(b"\r\n");
        let req: Request<'_, 64> = parse_headers(&raw).unwrap();
        assert_eq!(req.header_count(), 64);
        assert_eq!(req.header("X-H-0"), Some(&b"v0"[..]));
        assert_eq!(req.header("X-H-63"), Some(&b"v63"[..]));
    }

    // -----------------------------------------------------------------------
    // read_request (from a reader)
    // -----------------------------------------------------------------------

    #[test]
    fn read_request_from_cursor() {
        let data = b"GET /hello HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let mut cursor = std::io::Cursor::new(&data[..]);
        let mut buf = [0u8; DEFAULT_MAX_HEADER_SIZE];
        let req: Request = read_request(&mut cursor, &mut buf).unwrap();
        assert_eq!(req.path(), b"/hello");
        assert_eq!(req.header("Host"), Some(&b"localhost"[..]));
    }

    #[test]
    fn read_request_connection_closed() {
        let mut cursor = std::io::Cursor::new(b"" as &[u8]);
        let mut buf = [0u8; DEFAULT_MAX_HEADER_SIZE];
        let err =
            read_request::<DEFAULT_MAX_HEADER_SIZE, DEFAULT_MAX_HEADERS>(&mut cursor, &mut buf)
                .unwrap_err();
        assert!(matches!(err, RequestError::ConnectionClosed));
    }

    #[test]
    fn read_request_headers_too_large() {
        let data = b"GET /path HTTP/1.1\r\nHost: localhost:8080\r\n\r\n";
        let mut cursor = std::io::Cursor::new(&data[..]);
        let mut buf = [0u8; 32];
        let err = read_request::<32, DEFAULT_MAX_HEADERS>(&mut cursor, &mut buf).unwrap_err();
        assert!(matches!(err, RequestError::HeadersTooLarge));
    }

    // -----------------------------------------------------------------------
    // Error display
    // -----------------------------------------------------------------------

    #[test]
    fn error_display_messages() {
        assert_eq!(
            RequestError::HeadersTooLarge.to_string(),
            "headers too large"
        );
        assert_eq!(
            RequestError::ConnectionClosed.to_string(),
            "connection closed before headers complete"
        );
        assert_eq!(RequestError::NoRequestLine.to_string(), "no request line");
        assert_eq!(
            RequestError::IncompleteHeaders.to_string(),
            "headers not terminated by \\r\\n\\r\\n"
        );
        assert_eq!(
            RequestError::MalformedRequestLine.to_string(),
            "malformed request line"
        );
        assert_eq!(
            RequestError::UnsupportedMethod.to_string(),
            "unsupported method"
        );
        assert_eq!(
            RequestError::UnsupportedHttpVersion.to_string(),
            "unsupported HTTP version"
        );
        assert_eq!(RequestError::TooManyHeaders.to_string(), "too many headers");
        assert_eq!(
            RequestError::InvalidEncoding.to_string(),
            "invalid UTF-8 in request"
        );
    }

    #[test]
    fn error_converts_to_io_error() {
        let io_err: std::io::Error = RequestError::UnsupportedMethod.into();
        assert_eq!(io_err.kind(), std::io::ErrorKind::InvalidData);
    }
}
