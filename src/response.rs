use std::io::{self, Read, Write};

use crate::headers::{Header, HeaderName, StatusCode};

/// Default maximum number of response headers.
pub const DEFAULT_MAX_RESPONSE_HEADERS: usize = 16;

/// Write a `u16` as ASCII decimal digits directly to a writer.
#[inline]
fn write_u16(writer: &mut impl Write, n: u16) -> io::Result<()> {
    let mut tmp = [0u8; 5];
    let mut v = n;
    let len = if v == 0 {
        tmp[0] = b'0';
        1
    } else {
        let mut l = 0;
        while v > 0 {
            tmp[l] = b'0' + (v % 10) as u8;
            v /= 10;
            l += 1;
        }
        tmp[..l].reverse();
        l
    };
    writer.write_all(&tmp[..len])
}

/// An HTTP response builder (status + headers only, no body).
///
/// The body is passed directly to the write method that needs it,
/// keeping the struct free of body lifetime concerns.
///
/// The const generic `MAX_HDRS` controls header capacity
/// (default [`DEFAULT_MAX_RESPONSE_HEADERS`]).
///
/// # Writing modes
///
/// - [`write`](Self::write) — headers + in-memory body (`&[u8]`)
/// - [`write_streaming`](Self::write_streaming) — headers + body from a reader
/// - [`write_headers_to`](Self::write_headers_to) — headers only, caller writes body
///
/// # Examples
///
/// In-memory body:
///
/// ```
/// use xocomil::headers::{StatusCode, ResponseHeader};
/// use xocomil::response::Response;
///
/// let mut output = Vec::new();
/// Response::<16>::new(StatusCode::Ok)
///     .header(ResponseHeader::ContentType, b"text/html").unwrap()
///     .write(&mut output, b"<h1>Hello</h1>")
///     .unwrap();
/// ```
///
/// Streaming from a reader:
///
/// ```
/// use xocomil::headers::{StatusCode, ResponseHeader};
/// use xocomil::response::Response;
///
/// let body_data = b"file contents here";
/// let mut reader = &body_data[..];
/// let mut output = Vec::new();
///
/// Response::<16>::new(StatusCode::Ok)
///     .header(ResponseHeader::ContentType, b"application/octet-stream").unwrap()
///     .header(ResponseHeader::ContentLength, b"18").unwrap()
///     .write_streaming(&mut output, &mut reader)
///     .unwrap();
/// ```
///
/// Headers only (manual body writing):
///
/// ```
/// use std::io::Write;
/// use xocomil::headers::{StatusCode, ResponseHeader};
/// use xocomil::response::Response;
///
/// let mut output = Vec::new();
/// Response::<16>::new(StatusCode::Ok)
///     .header(ResponseHeader::ContentType, b"text/plain").unwrap()
///     .write_headers_to(&mut output)
///     .unwrap();
///
/// // Write body manually
/// output.write_all(b"streamed content").unwrap();
/// ```
#[must_use]
pub struct Response<'resp, const MAX_HDRS: usize = DEFAULT_MAX_RESPONSE_HEADERS> {
    status: StatusCode,
    headers: [Header<'resp>; MAX_HDRS],
    header_count: usize,
}

impl<'resp, const MAX_HDRS: usize> Response<'resp, MAX_HDRS> {
    /// Create a new response with the given status code.
    pub const fn new(status: StatusCode) -> Self {
        Self {
            status,
            headers: [Header::EMPTY; MAX_HDRS],
            header_count: 0,
        }
    }

    /// Add a header to the response.
    ///
    /// Accepts any [`HeaderName`] — pass `ResponseHeader::ContentType`
    /// for type-safe names, or a raw `&str`.
    ///
    /// # Errors
    ///
    /// Returns `io::Error` if the number of headers exceeds `MAX_HDRS`.
    pub fn header(mut self, name: impl HeaderName<'resp>, value: &'resp [u8]) -> io::Result<Self> {
        if self.header_count >= MAX_HDRS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "response header capacity exceeded",
            ));
        }
        self.headers[self.header_count] = Header::new(name.as_header_bytes(), value);
        self.header_count += 1;
        Ok(self)
    }

    /// Write only the status line and headers to the writer.
    ///
    /// After calling this, the caller is responsible for writing the body
    /// and flushing. This enables streaming bodies from files, iterators,
    /// or any other source without buffering the entire response in memory.
    ///
    /// For best performance with unbuffered writers (e.g. raw `TcpStream`),
    /// wrap them in a `BufWriter` before calling this.
    ///
    /// # Errors
    ///
    /// Returns `io::Error` if writing fails.
    pub fn write_headers_to(&self, writer: &mut impl Write) -> io::Result<()> {
        // Status line: "HTTP/1.1 {code} {reason}\r\n"
        writer.write_all(b"HTTP/1.1 ")?;
        write_u16(writer, self.status.code())?;
        writer.write_all(b" ")?;
        writer.write_all(self.status.reason().as_bytes())?;
        writer.write_all(b"\r\n")?;

        // Headers
        for i in 0..self.header_count {
            let hdr = &self.headers[i];
            writer.write_all(hdr.name())?;
            writer.write_all(b": ")?;
            writer.write_all(hdr.value())?;
            writer.write_all(b"\r\n")?;
        }

        // End of headers
        writer.write_all(b"\r\n")
    }

    /// Write the full response (headers + in-memory body).
    ///
    /// Does **not** flush the writer — the caller controls flushing.
    ///
    /// # Errors
    ///
    /// Returns `io::Error` if writing to the writer fails.
    pub fn write(self, writer: &mut impl Write, body: &[u8]) -> io::Result<()> {
        self.write_headers_to(writer)?;
        if !body.is_empty() {
            writer.write_all(body)?;
        }
        Ok(())
    }

    /// Write headers, then stream the body from a reader.
    ///
    /// The caller must set `Content-Length` (or use chunked encoding)
    /// before calling this — the response doesn't infer it from the reader.
    /// Does **not** flush — the caller controls flushing.
    ///
    /// # Errors
    ///
    /// Returns `io::Error` if writing or reading fails.
    pub fn write_streaming(self, writer: &mut impl Write, body: &mut impl Read) -> io::Result<()> {
        self.write_headers_to(writer)?;
        io::copy(body, writer)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headers::ResponseHeader;

    /// Helper: write response with body to a Vec and return as String.
    fn render(response: Response, body: &[u8]) -> String {
        let mut out = Vec::new();
        response.write(&mut out, body).unwrap();
        String::from_utf8(out).unwrap()
    }

    /// Helper: write response with no body.
    fn render_empty(response: Response) -> String {
        render(response, b"")
    }

    // -----------------------------------------------------------------------
    // write (headers + in-memory body)
    // -----------------------------------------------------------------------

    #[test]
    fn basic_200_response() {
        let resp = render(
            Response::new(StatusCode::Ok)
                .header("Content-Type", b"text/plain")
                .unwrap(),
            b"hello",
        );
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp.contains("Content-Type: text/plain\r\n"));
        assert!(resp.contains("\r\n\r\nhello"));
    }

    #[test]
    fn basic_404_response() {
        let resp = render(Response::new(StatusCode::NotFound), b"not found");
        assert!(resp.starts_with("HTTP/1.1 404 Not Found\r\n"));
        assert!(resp.ends_with("not found"));
    }

    #[test]
    fn response_with_no_body() {
        let resp = render_empty(Response::new(StatusCode::Ok));
        assert!(resp.ends_with("\r\n\r\n"));
    }

    #[test]
    fn response_with_binary_body() {
        let body = &[0u8, 1, 2, 255, 254, 253];
        let mut out = Vec::new();
        Response::<16>::new(StatusCode::Ok)
            .write(&mut out, body)
            .unwrap();
        assert!(out.ends_with(body));
    }

    #[test]
    fn multiple_headers() {
        let resp = render(
            Response::new(StatusCode::Ok)
                .header("Content-Type", b"text/html")
                .unwrap()
                .header("Cache-Control", b"no-cache")
                .unwrap()
                .header("X-Custom", b"value")
                .unwrap(),
            b"",
        );
        assert!(resp.contains("Content-Type: text/html\r\n"));
        assert!(resp.contains("Cache-Control: no-cache\r\n"));
        assert!(resp.contains("X-Custom: value\r\n"));
    }

    #[test]
    fn typed_response_headers() {
        let resp = render(
            Response::new(StatusCode::Ok)
                .header(ResponseHeader::ContentType, b"text/html")
                .unwrap()
                .header(ResponseHeader::CacheControl, b"no-store")
                .unwrap()
                .header(ResponseHeader::Connection, b"close")
                .unwrap(),
            b"",
        );
        assert!(resp.contains("Content-Type: text/html\r\n"));
        assert!(resp.contains("Cache-Control: no-store\r\n"));
        assert!(resp.contains("Connection: close\r\n"));
    }

    #[test]
    fn all_status_codes() {
        for (status, expected) in [
            (StatusCode::Ok, "200 OK"),
            (StatusCode::NotFound, "404 Not Found"),
            (StatusCode::MethodNotAllowed, "405 Method Not Allowed"),
            (StatusCode::ServiceUnavailable, "503 Service Unavailable"),
        ] {
            let resp = render_empty(Response::new(status));
            assert!(
                resp.starts_with(&format!("HTTP/1.1 {expected}\r\n")),
                "expected {expected}, got: {resp}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // write_headers_to (headers only)
    // -----------------------------------------------------------------------

    #[test]
    fn write_headers_only() {
        let mut out = Vec::new();
        Response::<16>::new(StatusCode::Ok)
            .header("Content-Type", b"text/plain")
            .unwrap()
            .write_headers_to(&mut out)
            .unwrap();
        let headers = String::from_utf8(out).unwrap();
        assert!(headers.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(headers.contains("Content-Type: text/plain\r\n"));
        assert!(headers.ends_with("\r\n\r\n"));
    }

    #[test]
    fn write_headers_then_manual_body() {
        let mut out = Vec::new();
        Response::<16>::new(StatusCode::Ok)
            .header("Content-Type", b"text/plain")
            .unwrap()
            .write_headers_to(&mut out)
            .unwrap();
        out.extend_from_slice(b"manual body");

        let resp = String::from_utf8(out).unwrap();
        assert!(resp.ends_with("manual body"));
    }

    // -----------------------------------------------------------------------
    // write_streaming (headers + reader body)
    // -----------------------------------------------------------------------

    #[test]
    fn write_streaming_from_reader() {
        let body = b"streamed content";
        let mut reader = &body[..];
        let mut out = Vec::new();

        Response::<16>::new(StatusCode::Ok)
            .header("Content-Type", b"application/octet-stream")
            .unwrap()
            .write_streaming(&mut out, &mut reader)
            .unwrap();

        let resp = String::from_utf8(out).unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp.ends_with("streamed content"));
    }

    #[test]
    fn write_streaming_empty_reader() {
        let mut reader = std::io::empty();
        let mut out = Vec::new();

        Response::<16>::new(StatusCode::Ok)
            .write_streaming(&mut out, &mut reader)
            .unwrap();

        let resp = String::from_utf8(out).unwrap();
        assert!(resp.ends_with("\r\n\r\n"));
    }

    // -----------------------------------------------------------------------
    // Const generic MAX_HDRS
    // -----------------------------------------------------------------------

    #[test]
    fn custom_small_response_capacity() {
        let mut out = Vec::new();
        Response::<2>::new(StatusCode::Ok)
            .header("A", b"1")
            .unwrap()
            .header("B", b"2")
            .unwrap()
            .write(&mut out, b"")
            .unwrap();
        let s = String::from_utf8(out).unwrap();
        assert!(s.contains("A: 1\r\n"));
        assert!(s.contains("B: 2\r\n"));
    }

    #[test]
    fn exceeding_header_capacity_returns_error() {
        let result = Response::<2>::new(StatusCode::Ok)
            .header("A", b"1")
            .unwrap()
            .header("B", b"2")
            .unwrap()
            .header("C", b"3");
        assert!(result.is_err());
    }
}
