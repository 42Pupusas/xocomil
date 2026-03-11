use std::io::{self, Read};

use crate::ascii::HttpChar;
use crate::bytes::ByteSearch;
use crate::error::{Error, ParseErrorKind, ReadError};
use crate::headers::{Header, HeaderName, HttpVersion, Method, RequestHeader};
use crate::scan::scan_header_line;
use crate::validate::HttpValidate;

/// Default maximum byte size for HTTP headers (8 KiB).
pub const DEFAULT_MAX_HEADER_SIZE: usize = 8192;

/// Default maximum number of headers to parse.
pub const DEFAULT_MAX_HEADERS: usize = 32;

/// Result of [`Request::read`]: the parsed request plus metadata about
/// how many bytes were consumed from the reader.
///
/// Body bytes that arrived in the same read as the headers are stored
/// internally — pass them (along with the original reader) to
/// [`stream_body_to`](Self::stream_body_to) to write the decoded body
/// to any [`Write`](std::io::Write) destination.
#[derive(Debug)]
pub struct ReadRequest<'buf, const MAX_HDRS: usize = DEFAULT_MAX_HEADERS> {
    request: Request<'buf, MAX_HDRS>,
    prefetch: &'buf [u8],
    body_offset: usize,
    bytes_read: usize,
}

impl<'buf, const MAX_HDRS: usize> ReadRequest<'buf, MAX_HDRS> {
    /// The parsed HTTP request.
    #[inline]
    pub const fn request(&self) -> &Request<'buf, MAX_HDRS> {
        &self.request
    }

    /// Body bytes already in the header buffer (from the read overshoot).
    ///
    /// When using [`stream_body_to`](Self::stream_body_to), these bytes are
    /// consumed automatically. This accessor is useful for manual body
    /// handling or inspection.
    #[inline]
    #[must_use]
    pub const fn prefetch(&self) -> &'buf [u8] {
        self.prefetch
    }

    /// Byte offset in the buffer where the request body begins
    /// (immediately after the `\r\n\r\n` header terminator).
    #[inline]
    #[must_use]
    pub const fn body_offset(&self) -> usize {
        self.body_offset
    }

    /// Total number of bytes read into the buffer.
    #[inline]
    #[must_use]
    pub const fn bytes_read(&self) -> usize {
        self.bytes_read
    }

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

    /// Stream the request body with compile-time configuration.
    ///
    /// Like [`stream_body_to`](Self::stream_body_to) but all tunables
    /// are const generics:
    ///
    /// - `CHUNK_LINE_BUF` — stack buffer size for chunk size lines
    /// - `MAX_BODY_SIZE` — maximum decoded body bytes
    ///
    /// See [`stream_body_with`](crate::body::stream_body_with) for details.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if the body is malformed, exceeds `MAX_BODY_SIZE`,
    /// or the connection closes prematurely.
    pub fn stream_body_to_with<const CHUNK_LINE_BUF: usize, const MAX_BODY_SIZE: u64>(
        &self,
        reader: &mut impl io::BufRead,
        writer: &mut impl io::Write,
    ) -> Result<u64, Error> {
        crate::body::stream_body_with::<CHUNK_LINE_BUF, MAX_BODY_SIZE>(
            reader,
            writer,
            self.prefetch,
            self.request.body_kind(),
        )
    }
}

/// Parse a Content-Length header value as a decimal u64.
/// Returns `None` for empty, non-numeric, or overflowing values.
///
/// Leading zeros are rejected (e.g. `007`). Some intermediary proxies
/// interpret leading-zero values as octal, creating a request smuggling
/// vector where different parties disagree on the body length.
#[inline]
fn parse_content_length(value: &[u8]) -> Option<u64> {
    if value.is_empty() {
        return None;
    }
    // Reject leading zeros — ambiguous between decimal and octal.
    if value.len() > 1 && value[0] == b'0' {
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
    /// Cached parsed Content-Length value. Validated at parse time.
    content_length: Option<u64>,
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
    /// The value was parsed and validated at parse time. Returns
    /// `None` only when the header is absent.
    #[inline]
    #[must_use]
    pub const fn content_length(&self) -> Option<u64> {
        self.content_length
    }

    /// Returns how the request body is framed.
    ///
    /// Inspects Transfer-Encoding and Content-Length headers to determine
    /// whether the body uses chunked encoding, a known length, or is absent.
    ///
    /// **Invariant:** This assumes Transfer-Encoding has been validated as
    /// "chunked" at parse time (`parse_impl` rejects unknown TE values).
    /// Do not call on a `Request` constructed outside `parse()`.
    #[inline]
    #[must_use]
    pub const fn body_kind(&self) -> crate::body::BodyKind {
        use crate::body::BodyKind;

        if self.known[RequestHeader::TransferEncoding as usize] != u8::MAX {
            return BodyKind::Chunked;
        }
        match self.content_length {
            Some(len) => BodyKind::ContentLength(len),
            None => BodyKind::None,
        }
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
    /// [`ParseErrorKind`] and the number of bytes already read into `buf`.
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
                    error: ParseErrorKind::HeadersTooLarge.into(),
                    bytes_read: filled,
                });
            }

            let n = match reader.read(&mut buf[filled..]) {
                Ok(0) => {
                    return Err(ReadError {
                        error: ParseErrorKind::ConnectionClosed.into(),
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

    /// Internal parse returning the crate-internal `ParseErrorKind`.
    fn parse_impl(header_bytes: &'buf [u8]) -> Result<Self, ParseErrorKind> {
        // Compile-time guarantee that header indices fit in u8.
        const { assert!(MAX_HDRS < u8::MAX as usize, "MAX_HDRS must be <= 254") }

        let (method, path, version, request_line_len) = Self::parse_request_line(header_bytes)?;

        let (headers, known, header_count) = Self::parse_headers(header_bytes, request_line_len)?;

        let content_length = Self::validate_semantics(method, version, &headers, &known)?;

        Ok(Request {
            method,
            version,
            path,
            headers,
            header_count,
            known,
            content_length,
        })
    }

    /// Parse the first line: `METHOD SP path SP HTTP/x.y CRLF`.
    /// Returns (method, path, version, bytes consumed including CRLF).
    fn parse_request_line(
        header_bytes: &'buf [u8],
    ) -> Result<(Method, &'buf [u8], HttpVersion, usize), ParseErrorKind> {
        let line_end = header_bytes
            .find_crlf(0)
            .ok_or(ParseErrorKind::NoRequestLine)?;

        let request_line = &header_bytes[..line_end];

        let first_space = request_line
            .find_byte(HttpChar::Space.as_u8())
            .ok_or(ParseErrorKind::MalformedRequestLine)?;

        let method_bytes = &request_line[..first_space];
        let rest = &request_line[first_space + 1..];

        let second_space = rest
            .find_byte(HttpChar::Space.as_u8())
            .ok_or(ParseErrorKind::MalformedRequestLine)?;

        let method = Method::from_bytes(method_bytes).ok_or(ParseErrorKind::UnsupportedMethod)?;

        let path = &request_line[first_space + 1..first_space + 1 + second_space];

        // Reject empty paths and paths with leading/trailing spaces.
        // A leading space would indicate a double-space in the request line
        // (e.g. "GET  /path"), which causes path interpretation differences
        // between parsers — a classic routing-level security issue.
        if path.is_empty() || path[0] == HttpChar::Space || path[path.len() - 1] == HttpChar::Space
        {
            return Err(ParseErrorKind::MalformedRequestTarget);
        }

        // Reject control characters in the request target (RFC 7230 §3.1.1).
        if !path.is_valid_request_target() {
            return Err(ParseErrorKind::MalformedRequestTarget);
        }

        let version_bytes = &rest[second_space + 1..];
        let version =
            HttpVersion::from_bytes(version_bytes).ok_or(ParseErrorKind::UnsupportedHttpVersion)?;

        Ok((method, path, version, line_end + 2))
    }

    /// Parse all header lines after the request line.
    /// Returns (headers array, known-header index table, header count).
    fn parse_headers(
        header_bytes: &'buf [u8],
        start: usize,
    ) -> Result<([Header<'buf>; MAX_HDRS], [u8; RequestHeader::COUNT], usize), ParseErrorKind> {
        let mut headers = [Header::EMPTY; MAX_HDRS];
        let mut known = [u8::MAX; RequestHeader::COUNT];
        let mut header_count: usize = 0;
        let mut pos = start;
        let mut found_end = false;

        while pos < header_bytes.len() {
            let remaining = &header_bytes[pos..];

            // Check for empty line (header terminator \r\n).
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
                return Err(ParseErrorKind::TooManyHeaders);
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
                    return Err(ParseErrorKind::DuplicateHeader);
                }
            }

            header_count += 1;
            pos += span.line_end + 2;
        }

        if !found_end {
            return Err(ParseErrorKind::IncompleteHeaders);
        }

        Ok((headers, known, header_count))
    }

    /// Validate header semantics: TE/CL conflicts, Content-Length parsing,
    /// Host requirement. Returns cached `content_length`.
    fn validate_semantics(
        method: Method,
        version: HttpVersion,
        headers: &[Header<'buf>; MAX_HDRS],
        known: &[u8; RequestHeader::COUNT],
    ) -> Result<Option<u64>, ParseErrorKind> {
        let has_te = known[RequestHeader::TransferEncoding as usize] != u8::MAX;
        let has_cl = known[RequestHeader::ContentLength as usize] != u8::MAX;

        // Parse and cache Content-Length at parse time. An invalid value
        // that a proxy might interpret differently is a request smuggling
        // vector — reject it early rather than silently treating it as
        // "no body".
        let content_length = if has_cl {
            let cl_idx = known[RequestHeader::ContentLength as usize] as usize;
            let cl_value = headers[cl_idx].value();
            Some(parse_content_length(cl_value).ok_or(ParseErrorKind::InvalidContentLength)?)
        } else {
            None
        };

        // Validate Transfer-Encoding is "chunked" (case-insensitive).
        // RFC 7230 §3.3.3: if a TE we don't understand is received, we
        // MUST respond with 501 and close. Silently treating an unknown
        // TE as chunked would cause a desync with proxies.
        if has_te {
            let te_idx = known[RequestHeader::TransferEncoding as usize] as usize;
            if !headers[te_idx].value().eq_ignore_ascii_case(b"chunked") {
                return Err(ParseErrorKind::UnsupportedTransferEncoding);
            }
        }

        // RFC 7230 §3.3.3: reject requests with both Transfer-Encoding
        // and Content-Length, as this is a classic request smuggling vector.
        if has_te && has_cl {
            return Err(ParseErrorKind::ConflictingHeaders);
        }

        // Methods without body semantics should not carry Transfer-Encoding.
        // A TE header on these methods is a smuggling vector: a proxy may
        // forward the TE header while the origin ignores the body, causing
        // desync.
        if has_te && !method.can_have_body() {
            return Err(ParseErrorKind::ConflictingHeaders);
        }

        // RFC 7230 §5.4: HTTP/1.1 requests MUST include exactly one Host header.
        if matches!(version, HttpVersion::Http11) && known[RequestHeader::Host as usize] == u8::MAX
        {
            return Err(ParseErrorKind::MissingHostHeader);
        }

        Ok(content_length)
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
        assert_eq!(result.request().path(), b"/hello");
        assert_eq!(result.request().header("Host"), Some(&b"localhost"[..]));
        assert_eq!(result.body_offset(), data.len());
        assert_eq!(result.bytes_read(), data.len());
    }

    #[test]
    fn read_returns_body_offset_and_prefetch() {
        let data = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\nbody data here";
        let mut cursor = std::io::Cursor::new(&data[..]);
        let mut buf = [0u8; DEFAULT_MAX_HEADER_SIZE];
        let result: ReadRequest = Request::read(&mut cursor, &mut buf).unwrap();
        let header_len = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n".len();
        assert_eq!(result.body_offset(), header_len);
        assert_eq!(result.prefetch(), b"body data here");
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
            Error::Parse(
                ParseErrorKind::MalformedRequestTarget | ParseErrorKind::UnsupportedHttpVersion,
            )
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
        assert_eq!(rr.request().method(), Method::Post);
        assert_eq!(rr.prefetch(), b"hello");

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
        assert!(rr.prefetch().is_empty());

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
