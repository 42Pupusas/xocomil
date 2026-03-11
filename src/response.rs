use std::io::{self, Read, Write};

use crate::ascii::HttpChar;
use crate::headers::{Header, HeaderName, StatusCode};
use crate::validate::HttpValidate;

/// Format a `usize` as decimal digits on the stack (no heap allocation).
/// Returns a `(buffer, start)` pair; the formatted bytes are `buffer[start..]`.
#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn format_usize(n: usize) -> FormattedUsize {
    let mut buf = [0u8; 20]; // usize::MAX is at most 20 digits
    let mut pos = buf.len();
    if n == 0 {
        pos -= 1;
        buf[pos] = HttpChar::Zero as u8;
    } else {
        let mut rem = n;
        while rem > 0 {
            pos -= 1;
            buf[pos] = HttpChar::Zero as u8 + (rem % 10) as u8;
            rem /= 10;
        }
    }
    FormattedUsize { buf, start: pos }
}

struct FormattedUsize {
    buf: [u8; 20],
    start: usize,
}

impl FormattedUsize {
    fn as_bytes(&self) -> &[u8] {
        &self.buf[self.start..]
    }
}

/// Default maximum number of response headers.
pub const DEFAULT_MAX_RESPONSE_HEADERS: usize = 16;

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
    /// Index of the Content-Length header in `headers`, or `None` if absent.
    content_length_idx: Option<usize>,
}

impl<'resp, const MAX_HDRS: usize> Response<'resp, MAX_HDRS> {
    /// Create a new response with the given status code.
    pub const fn new(status: StatusCode) -> Self {
        Self {
            status,
            headers: [Header::EMPTY; MAX_HDRS],
            header_count: 0,
            content_length_idx: None,
        }
    }

    /// Add a header to the response.
    ///
    /// Accepts any [`HeaderName`] — pass `ResponseHeader::ContentType`
    /// for type-safe names, or a raw `&str`.
    ///
    /// Header names must consist of valid HTTP token characters (RFC 7230
    /// §3.2.6) and values must not contain NUL, CR, or LF bytes.
    ///
    /// # Errors
    ///
    /// Returns `io::Error` if the number of headers exceeds `MAX_HDRS`,
    /// or if the header name or value contains forbidden bytes.
    pub fn header(mut self, name: impl HeaderName<'resp>, value: &'resp [u8]) -> io::Result<Self> {
        if self.header_count >= MAX_HDRS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "response header capacity exceeded",
            ));
        }
        let name_bytes = name.as_header_bytes();
        if !name_bytes.is_valid_token() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "response header name contains invalid byte",
            ));
        }
        if !value.is_valid_header_value() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "response header value contains forbidden byte (NUL, CR, or LF)",
            ));
        }
        // Reject duplicate Content-Length headers — ambiguous framing that
        // downstream parsers may resolve inconsistently. O(1) via index.
        if name_bytes.eq_ignore_ascii_case(b"Content-Length") {
            if self.content_length_idx.is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "duplicate Content-Length header",
                ));
            }
            self.content_length_idx = Some(self.header_count);
        }
        self.headers[self.header_count] = Header::new(name_bytes, value);
        self.header_count += 1;
        Ok(self)
    }

    /// Write the status line and all user-supplied headers (without the
    /// terminal blank line). Used by both `write_headers_to` and `write`.
    fn write_status_and_headers(&self, writer: &mut impl Write) -> io::Result<()> {
        writer.write_all(self.status.status_line())?;
        for i in 0..self.header_count {
            let hdr = &self.headers[i];
            writer.write_all(hdr.name())?;
            writer.write_all(b": ")?;
            writer.write_all(hdr.value())?;
            writer.write_all(b"\r\n")?;
        }
        Ok(())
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
        self.write_status_and_headers(writer)?;
        writer.write_all(b"\r\n")
    }

    /// Write the full response (headers + in-memory body).
    ///
    /// Automatically appends a `Content-Length` header matching `body.len()`
    /// unless the caller already set one. If a manual `Content-Length` was
    /// set, it **must** match `body.len()` or an error is returned (a
    /// mismatch would produce malformed HTTP framing).
    ///
    /// Does **not** flush the writer — the caller controls flushing.
    ///
    /// # Errors
    ///
    /// Returns `io::Error` if writing to the writer fails, or if a
    /// manually-set `Content-Length` does not match the body length.
    pub fn write(self, writer: &mut impl Write, body: &[u8]) -> io::Result<()> {
        // Validate Content-Length mismatch before writing anything. O(1) via stored index.
        if let Some(cl_idx) = self.content_length_idx {
            let expected = format_usize(body.len());
            if self.headers[cl_idx].value() != expected.as_bytes() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Content-Length header does not match body length",
                ));
            }
        }

        // Status line + user-supplied headers
        self.write_status_and_headers(writer)?;

        // Auto Content-Length when not manually set
        if self.content_length_idx.is_none() {
            writer.write_all(b"Content-Length: ")?;
            writer.write_all(format_usize(body.len()).as_bytes())?;
            writer.write_all(b"\r\n")?;
        }

        // End of headers + body
        writer.write_all(b"\r\n")?;
        if !body.is_empty() {
            writer.write_all(body)?;
        }
        Ok(())
    }

    /// Write headers, then stream the body from a reader.
    ///
    /// The caller **must** set `Content-Length` or `Transfer-Encoding`
    /// before calling this — the response cannot infer framing from the
    /// reader. Returns an error if neither is present, since the resulting
    /// response would have ambiguous message boundaries.
    ///
    /// Does **not** flush — the caller controls flushing.
    ///
    /// # Errors
    ///
    /// Returns `io::Error` if writing or reading fails, or if neither
    /// `Content-Length` nor `Transfer-Encoding` is set.
    pub fn write_streaming(self, writer: &mut impl Write, body: &mut impl Read) -> io::Result<()> {
        let mut content_length: Option<u64> = None;
        let mut has_transfer_encoding = false;

        // O(1) Content-Length lookup via stored index.
        if let Some(cl_idx) = self.content_length_idx {
            let val = std::str::from_utf8(self.headers[cl_idx].value())
                .ok()
                .and_then(|s| s.parse::<u64>().ok());
            content_length = Some(val.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Content-Length is not a valid integer",
                )
            })?);
        }

        // Still need a linear scan for Transfer-Encoding (no stored index).
        for i in 0..self.header_count {
            if self.headers[i]
                .name()
                .eq_ignore_ascii_case(b"Transfer-Encoding")
            {
                has_transfer_encoding = true;
                break;
            }
        }

        if content_length.is_none() && !has_transfer_encoding {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "streaming response requires Content-Length or Transfer-Encoding header",
            ));
        }

        self.write_headers_to(writer)?;

        // When Content-Length is set, limit the reader to exactly that many
        // bytes to prevent writing more data than declared (response desync).
        if let Some(limit) = content_length {
            let copied = io::copy(&mut body.take(limit), writer)?;
            if copied < limit {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "body reader produced fewer bytes than Content-Length",
                ));
            }
        } else {
            io::copy(body, writer)?;
        }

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
            (StatusCode::Continue, "100 Continue"),
            (StatusCode::SwitchingProtocols, "101 Switching Protocols"),
            (StatusCode::Ok, "200 OK"),
            (StatusCode::Created, "201 Created"),
            (StatusCode::Accepted, "202 Accepted"),
            (StatusCode::NoContent, "204 No Content"),
            (StatusCode::MovedPermanently, "301 Moved Permanently"),
            (StatusCode::Found, "302 Found"),
            (StatusCode::SeeOther, "303 See Other"),
            (StatusCode::NotModified, "304 Not Modified"),
            (StatusCode::TemporaryRedirect, "307 Temporary Redirect"),
            (StatusCode::PermanentRedirect, "308 Permanent Redirect"),
            (StatusCode::BadRequest, "400 Bad Request"),
            (StatusCode::Unauthorized, "401 Unauthorized"),
            (StatusCode::Forbidden, "403 Forbidden"),
            (StatusCode::NotFound, "404 Not Found"),
            (StatusCode::MethodNotAllowed, "405 Method Not Allowed"),
            (StatusCode::Conflict, "409 Conflict"),
            (StatusCode::Gone, "410 Gone"),
            (StatusCode::LengthRequired, "411 Length Required"),
            (StatusCode::PayloadTooLarge, "413 Payload Too Large"),
            (StatusCode::UriTooLong, "414 URI Too Long"),
            (
                StatusCode::UnsupportedMediaType,
                "415 Unsupported Media Type",
            ),
            (StatusCode::UnprocessableEntity, "422 Unprocessable Entity"),
            (StatusCode::TooManyRequests, "429 Too Many Requests"),
            (StatusCode::InternalServerError, "500 Internal Server Error"),
            (StatusCode::NotImplemented, "501 Not Implemented"),
            (StatusCode::BadGateway, "502 Bad Gateway"),
            (StatusCode::ServiceUnavailable, "503 Service Unavailable"),
            (StatusCode::GatewayTimeout, "504 Gateway Timeout"),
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
            .header("Content-Length", b"16")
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
            .header("Content-Length", b"0")
            .unwrap()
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

    // -----------------------------------------------------------------------
    // Header validation (response splitting prevention)
    // -----------------------------------------------------------------------

    #[test]
    fn rejects_value_with_crlf_injection() {
        let result = Response::<16>::new(StatusCode::Ok)
            .header("Content-Type", b"text/html\r\nX-Injected: evil");
        assert!(result.is_err());
    }

    #[test]
    fn rejects_value_with_nul() {
        let result = Response::<16>::new(StatusCode::Ok).header("X-Bad", b"val\x00ue");
        assert!(result.is_err());
    }

    #[test]
    fn rejects_value_with_bare_cr() {
        let result = Response::<16>::new(StatusCode::Ok).header("X-Bad", b"val\rue");
        assert!(result.is_err());
    }

    #[test]
    fn rejects_value_with_bare_lf() {
        let result = Response::<16>::new(StatusCode::Ok).header("X-Bad", b"val\nue");
        assert!(result.is_err());
    }

    #[test]
    fn rejects_invalid_header_name() {
        let result = Response::<16>::new(StatusCode::Ok).header("Bad Name", b"value");
        assert!(result.is_err());
    }

    #[test]
    fn rejects_header_name_with_crlf() {
        let result = Response::<16>::new(StatusCode::Ok).header("Bad\r\nName", b"value");
        assert!(result.is_err());
    }

    #[test]
    fn rejects_empty_header_name() {
        let result = Response::<16>::new(StatusCode::Ok).header("", b"value");
        assert!(result.is_err());
    }

    #[test]
    fn allows_valid_header_value_with_high_bytes() {
        let result = Response::<16>::new(StatusCode::Ok).header("X-Custom", &[0x80, 0xFF, 0xFE]);
        assert!(result.is_ok());
    }

    // -----------------------------------------------------------------------
    // Auto Content-Length
    // -----------------------------------------------------------------------

    #[test]
    fn auto_content_length_added() {
        let resp = render(Response::new(StatusCode::Ok), b"hello");
        assert!(resp.contains("Content-Length: 5\r\n"));
    }

    #[test]
    fn auto_content_length_zero() {
        let resp = render_empty(Response::new(StatusCode::Ok));
        assert!(resp.contains("Content-Length: 0\r\n"));
    }

    #[test]
    fn manual_content_length_not_duplicated() {
        let resp = render(
            Response::new(StatusCode::Ok)
                .header("Content-Length", b"5")
                .unwrap(),
            b"hello",
        );
        assert_eq!(resp.matches("Content-Length").count(), 1);
    }

    // -----------------------------------------------------------------------
    // Content-Length mismatch prevention
    // -----------------------------------------------------------------------

    #[test]
    fn rejects_content_length_mismatch() {
        let mut out = Vec::new();
        let err = Response::<16>::new(StatusCode::Ok)
            .header("Content-Length", b"999")
            .unwrap()
            .write(&mut out, b"hello")
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn accepts_correct_manual_content_length() {
        let mut out = Vec::new();
        Response::<16>::new(StatusCode::Ok)
            .header("Content-Length", b"5")
            .unwrap()
            .write(&mut out, b"hello")
            .unwrap();
        let resp = String::from_utf8(out).unwrap();
        assert!(resp.contains("Content-Length: 5\r\n"));
        assert!(resp.ends_with("hello"));
    }

    // -----------------------------------------------------------------------
    // Streaming framing requirement
    // -----------------------------------------------------------------------

    #[test]
    fn streaming_rejects_missing_framing() {
        let mut reader = &b"body"[..];
        let mut out = Vec::new();
        let err = Response::<16>::new(StatusCode::Ok)
            .write_streaming(&mut out, &mut reader)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn streaming_accepts_content_length() {
        let mut reader = &b"body"[..];
        let mut out = Vec::new();
        Response::<16>::new(StatusCode::Ok)
            .header("Content-Length", b"4")
            .unwrap()
            .write_streaming(&mut out, &mut reader)
            .unwrap();
        let resp = String::from_utf8(out).unwrap();
        assert!(resp.ends_with("body"));
    }

    #[test]
    fn streaming_accepts_transfer_encoding() {
        let mut reader = &b"4\r\nbody\r\n0\r\n\r\n"[..];
        let mut out = Vec::new();
        Response::<16>::new(StatusCode::Ok)
            .header("Transfer-Encoding", b"chunked")
            .unwrap()
            .write_streaming(&mut out, &mut reader)
            .unwrap();
        assert!(!out.is_empty());
    }

    #[test]
    fn streaming_limits_body_to_content_length() {
        // Reader has 10 bytes but Content-Length says 4
        let mut reader = &b"bodySECRET"[..];
        let mut out = Vec::new();
        Response::<16>::new(StatusCode::Ok)
            .header("Content-Length", b"4")
            .unwrap()
            .write_streaming(&mut out, &mut reader)
            .unwrap();
        let resp = String::from_utf8(out).unwrap();
        assert!(resp.ends_with("body"));
        assert!(!resp.contains("SECRET"));
    }

    #[test]
    fn streaming_rejects_short_body() {
        // Reader has 2 bytes but Content-Length says 10
        let mut reader = &b"hi"[..];
        let mut out = Vec::new();
        let err = Response::<16>::new(StatusCode::Ok)
            .header("Content-Length", b"10")
            .unwrap()
            .write_streaming(&mut out, &mut reader)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn streaming_rejects_invalid_content_length() {
        let mut reader = &b"body"[..];
        let mut out = Vec::new();
        let err = Response::<16>::new(StatusCode::Ok)
            .header("Content-Length", b"not-a-number")
            .unwrap()
            .write_streaming(&mut out, &mut reader)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    // -----------------------------------------------------------------------
    // Duplicate Content-Length prevention
    // -----------------------------------------------------------------------

    #[test]
    fn rejects_duplicate_content_length_header() {
        let result = Response::<16>::new(StatusCode::Ok)
            .header("Content-Length", b"5")
            .unwrap()
            .header("Content-Length", b"10");
        assert!(result.is_err());
    }

    #[test]
    fn rejects_duplicate_content_length_case_insensitive() {
        let result = Response::<16>::new(StatusCode::Ok)
            .header("Content-Length", b"5")
            .unwrap()
            .header("content-length", b"5");
        assert!(result.is_err());
    }
}
