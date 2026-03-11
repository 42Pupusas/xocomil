use crate::ascii::HttpChar;
use crate::bytes::ByteSearch;
use crate::error::ParseErrorKind;
use crate::headers::{Header, HttpVersion, Method, RequestHeader};
use crate::scan::scan_header_line;
use crate::validate::HttpValidate;

use super::Request;

use super::HeaderSlot;

/// Parsed header fields: (headers array, known-header index, count).
type ParsedHeaders<'buf, const N: usize> =
    ([Header<'buf>; N], [HeaderSlot; RequestHeader::COUNT], usize);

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

impl<'buf, const MAX_HDRS: usize> Request<'buf, MAX_HDRS> {
    /// Parse raw HTTP header bytes into a `Request`.
    ///
    /// The input **must** contain the `\r\n\r\n` header terminator.
    /// No UTF-8 validation is performed — all fields are returned as byte
    /// slices. Use [`Request::path_str`] / [`Request::header_str`] to
    /// convert to `&str` on demand.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error`] if the request is malformed, the method is
    /// unsupported, or the `\r\n\r\n` terminator is missing.
    #[inline]
    pub fn parse(header_bytes: &'buf [u8]) -> Result<Self, crate::error::Error> {
        Self::parse_impl(header_bytes).map_err(crate::error::Error::from)
    }

    /// Internal parse returning the crate-internal `ParseErrorKind`.
    pub(super) fn parse_impl(header_bytes: &'buf [u8]) -> Result<Self, ParseErrorKind> {
        // Compile-time guarantee that header indices fit in u8.
        const { assert!(MAX_HDRS <= u8::MAX as usize, "MAX_HDRS must be <= 255") }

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
    ) -> Result<ParsedHeaders<'buf, MAX_HDRS>, ParseErrorKind> {
        let mut headers = [Header::EMPTY; MAX_HDRS];
        let mut known = [HeaderSlot::EMPTY; RequestHeader::COUNT];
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
                if known[slot].is_none() {
                    known[slot] = HeaderSlot::new(header_count as u8);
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
        known: &[HeaderSlot; RequestHeader::COUNT],
    ) -> Result<Option<u64>, ParseErrorKind> {
        let te = known[RequestHeader::TransferEncoding as usize];
        let cl = known[RequestHeader::ContentLength as usize];

        // Parse and cache Content-Length at parse time. An invalid value
        // that a proxy might interpret differently is a request smuggling
        // vector — reject it early rather than silently treating it as
        // "no body".
        let content_length = if let Some(idx) = cl.get() {
            let cl_value = headers[idx as usize].value();
            Some(parse_content_length(cl_value).ok_or(ParseErrorKind::InvalidContentLength)?)
        } else {
            None
        };

        // Validate Transfer-Encoding is "chunked" (case-insensitive).
        // RFC 7230 §3.3.3: if a TE we don't understand is received, we
        // MUST respond with 501 and close. Silently treating an unknown
        // TE as chunked would cause a desync with proxies.
        if let Some(idx) = te.get()
            && !headers[idx as usize]
                .value()
                .eq_ignore_ascii_case(b"chunked")
        {
            return Err(ParseErrorKind::UnsupportedTransferEncoding);
        }

        // RFC 7230 §3.3.3: reject requests with both Transfer-Encoding
        // and Content-Length, as this is a classic request smuggling vector.
        if te.is_some() && cl.is_some() {
            return Err(ParseErrorKind::ConflictingHeaders);
        }

        // Methods without body semantics should not carry Transfer-Encoding.
        // A TE header on these methods is a smuggling vector: a proxy may
        // forward the TE header while the origin ignores the body, causing
        // desync.
        if te.is_some() && !method.can_have_body() {
            return Err(ParseErrorKind::ConflictingHeaders);
        }

        // RFC 7230 §5.4: HTTP/1.1 requests MUST include exactly one Host header.
        if matches!(version, HttpVersion::Http11) && known[RequestHeader::Host as usize].is_none() {
            return Err(ParseErrorKind::MissingHostHeader);
        }

        Ok(content_length)
    }
}
