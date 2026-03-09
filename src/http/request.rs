use std::fmt;
use std::io::{self, Read};
use std::net::TcpStream;

use super::HeaderName;

pub const MAX_HEADER_SIZE: usize = 8192;
const MAX_HEADERS: usize = 32;

#[derive(Debug)]
pub enum RequestError {
    Io(io::Error),
    HeadersTooLarge,
    ConnectionClosed,
    NoRequestLine,
    MalformedRequestLine,
    UnsupportedMethod,
    InvalidPathEncoding,
    OffsetOverflow,
}

impl fmt::Display for RequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::HeadersTooLarge => write!(f, "headers too large"),
            Self::ConnectionClosed => write!(f, "connection closed before headers complete"),
            Self::NoRequestLine => write!(f, "no request line"),
            Self::MalformedRequestLine => write!(f, "malformed request line"),
            Self::UnsupportedMethod => write!(f, "unsupported method"),
            Self::InvalidPathEncoding => write!(f, "invalid path encoding"),
            Self::OffsetOverflow => write!(f, "header offset exceeds u16 range"),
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
/// Zero-allocation: borrows directly from the caller's read buffer.
#[must_use]
pub struct Request<'a> {
    raw: &'a [u8],
    path_range: (u16, u16),
    headers: [(u16, u16, u16, u16); MAX_HEADERS],
    header_count: u8,
}

impl std::fmt::Debug for Request<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Request")
            .field("path", &self.path())
            .field("header_count", &self.header_count)
            .finish()
    }
}

impl<'a> Request<'a> {
    #[inline]
    #[must_use]
    pub fn path(&self) -> &'a str {
        let (s, e) = self.path_range;
        // SAFETY: validated as UTF-8 during parsing in parse_headers
        unsafe { std::str::from_utf8_unchecked(&self.raw[s as usize..e as usize]) }
    }

    #[inline]
    #[allow(clippy::needless_pass_by_value)]
    pub fn header(&self, name: impl HeaderName) -> Option<&'a str> {
        let name_bytes = name.as_header_bytes();
        for i in 0..self.header_count as usize {
            let (ns, ne, vs, ve) = self.headers[i];
            let hdr_name = &self.raw[ns as usize..ne as usize];
            if hdr_name.eq_ignore_ascii_case(name_bytes) {
                // SAFETY: validated as UTF-8 during parsing in parse_headers
                return Some(unsafe {
                    std::str::from_utf8_unchecked(&self.raw[vs as usize..ve as usize])
                });
            }
        }
        None
    }
}

/// Read HTTP headers from a `TcpStream` into the caller-provided buffer.
/// Returns the parsed request borrowing from `buf`.
///
/// # Errors
///
/// Returns `RequestError` if the stream closes prematurely, headers exceed
/// `MAX_HEADER_SIZE`, or the request is malformed.
pub fn read_request<'a>(
    stream: &mut TcpStream,
    buf: &'a mut [u8; MAX_HEADER_SIZE],
) -> Result<Request<'a>, RequestError> {
    let mut filled = 0;

    let header_end = loop {
        if filled >= MAX_HEADER_SIZE {
            return Err(RequestError::HeadersTooLarge);
        }

        let n = stream.read(&mut buf[filled..])?;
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
    if buf.len() < 4 {
        return None;
    }
    for i in start..buf.len().saturating_sub(3) {
        if &buf[i..i + 4] == b"\r\n\r\n" {
            return Some(i + 4);
        }
    }
    None
}

#[inline]
fn off(n: usize) -> Result<u16, RequestError> {
    u16::try_from(n).map_err(|_| RequestError::OffsetOverflow)
}

/// Parse raw HTTP header bytes into a `Request`.
///
/// # Errors
///
/// Returns `RequestError` if the request line is missing or malformed,
/// the method is not GET, or the path is not valid UTF-8.
pub fn parse_headers(header_bytes: &[u8]) -> Result<Request<'_>, RequestError> {
    let line_end = header_bytes
        .windows(2)
        .position(|w| w == b"\r\n")
        .ok_or(RequestError::NoRequestLine)?;

    let request_line = &header_bytes[..line_end];

    let first_space = request_line
        .iter()
        .position(|&b| b == b' ')
        .ok_or(RequestError::MalformedRequestLine)?;

    let method_bytes = &request_line[..first_space];
    let rest = &request_line[first_space + 1..];

    let second_space = rest
        .iter()
        .position(|&b| b == b' ')
        .ok_or(RequestError::MalformedRequestLine)?;

    // Only accept GET requests
    if method_bytes != b"GET" {
        return Err(RequestError::UnsupportedMethod);
    }

    let path_start = first_space + 1;
    let path_end = path_start + second_space;

    std::str::from_utf8(&header_bytes[path_start..path_end])
        .map_err(|_| RequestError::InvalidPathEncoding)?;

    let mut headers = [(0u16, 0u16, 0u16, 0u16); MAX_HEADERS];
    let mut header_count: u8 = 0;
    let mut pos = line_end + 2;

    while pos < header_bytes.len() {
        let remaining = &header_bytes[pos..];
        let hdr_end = remaining
            .windows(2)
            .position(|w| w == b"\r\n")
            .unwrap_or(remaining.len());

        if hdr_end == 0 {
            break;
        }

        let line = &remaining[..hdr_end];
        if let Some(colon) = line.iter().position(|&b| b == b':') {
            let name_start = pos;
            let name_end = pos + colon;
            let value_raw_start = pos + colon + 1;
            let value_end = pos + hdr_end;

            let ws_skip = header_bytes[value_raw_start..value_end]
                .iter()
                .position(|&b| b != b' ' && b != b'\t')
                .unwrap_or(0);
            let value_start = value_raw_start + ws_skip;

            // Trim trailing OWS (RFC 7230 §3.2.6)
            let value_end = value_start
                + header_bytes[value_start..value_end]
                    .iter()
                    .rposition(|&b| b != b' ' && b != b'\t')
                    .map_or(0, |p| p + 1);

            if std::str::from_utf8(&header_bytes[name_start..name_end]).is_ok()
                && std::str::from_utf8(&header_bytes[value_start..value_end]).is_ok()
                && (header_count as usize) < MAX_HEADERS
                && let (Ok(ns), Ok(ne), Ok(vs), Ok(ve)) = (
                    off(name_start),
                    off(name_end),
                    off(value_start),
                    off(value_end),
                )
            {
                headers[header_count as usize] = (ns, ne, vs, ve);
                header_count += 1;
            }
        }

        pos += hdr_end + 2;
    }

    Ok(Request {
        raw: header_bytes,
        path_range: (off(path_start)?, off(path_end)?),
        headers,
        header_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_simple_get() {
        let raw = b"GET /some/path HTTP/1.1\r\nHost: localhost:8080\r\n";
        let req = parse_headers(raw).unwrap();
        assert_eq!(req.path(), "/some/path");
        assert_eq!(req.header("host"), Some("localhost:8080"));
    }

    #[test]
    fn rejects_non_get() {
        let raw = b"POST /path HTTP/1.1\r\n\r\n";
        let err = parse_headers(raw).unwrap_err();
        assert!(matches!(err, RequestError::UnsupportedMethod));
    }

    #[test]
    fn headers_case_insensitive() {
        let raw = b"GET / HTTP/1.1\r\nX-Custom: value\r\n";
        let req = parse_headers(raw).unwrap();
        assert_eq!(req.header("x-custom"), Some("value"));
        assert_eq!(req.header("X-CUSTOM"), Some("value"));
    }
}
