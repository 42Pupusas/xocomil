use std::io::{self, Write};
use std::net::TcpStream;

use super::{ResponseHeader, StatusCode};

/// Write an HTML response with the given status and body.
///
/// # Errors
///
/// Returns `io::Error` if writing to the stream fails.
pub fn write_html(stream: &mut TcpStream, status: StatusCode, body: &str) -> io::Result<()> {
    let mut buf = Vec::with_capacity(256 + body.len());
    write!(
        buf,
        "HTTP/1.1 {} {}\r\n\
         {}: text/html; charset=utf-8\r\n\
         {}: {}\r\n\
         {}: no-cache\r\n\
         {}: close\r\n\
         \r\n",
        status.code(),
        status.reason(),
        ResponseHeader::ContentType.as_str(),
        ResponseHeader::ContentLength.as_str(),
        body.len(),
        ResponseHeader::CacheControl.as_str(),
        ResponseHeader::Connection.as_str(),
    )?;
    buf.extend_from_slice(body.as_bytes());
    stream.write_all(&buf)?;
    stream.flush()
}

/// Write a 200 OK HTML response.
///
/// # Errors
///
/// Returns `io::Error` if writing to the stream fails.
pub fn ok(stream: &mut TcpStream, body: &str) -> io::Result<()> {
    write_html(stream, StatusCode::Ok, body)
}

/// Write a 404 Not Found HTML response.
///
/// # Errors
///
/// Returns `io::Error` if writing to the stream fails.
pub fn not_found(stream: &mut TcpStream, body: &str) -> io::Result<()> {
    write_html(stream, StatusCode::NotFound, body)
}

/// Write a static asset response with aggressive caching.
///
/// # Errors
///
/// Returns `io::Error` if writing to the stream fails.
pub fn asset(stream: &mut TcpStream, body: &[u8], mime: &str) -> io::Result<()> {
    let mut buf = Vec::with_capacity(256 + body.len());
    write!(
        buf,
        "HTTP/1.1 {} {}\r\n\
         {}: {mime}\r\n\
         {}: {}\r\n\
         {}: public, max-age=31536000, immutable\r\n\
         {}: close\r\n\
         \r\n",
        StatusCode::Ok.code(),
        StatusCode::Ok.reason(),
        ResponseHeader::ContentType.as_str(),
        ResponseHeader::ContentLength.as_str(),
        body.len(),
        ResponseHeader::CacheControl.as_str(),
        ResponseHeader::Connection.as_str(),
    )?;
    buf.extend_from_slice(body);
    stream.write_all(&buf)?;
    stream.flush()
}

/// Write a 405 Method Not Allowed response.
///
/// # Errors
///
/// Returns `io::Error` if writing to the stream fails.
pub fn method_not_allowed(stream: &mut TcpStream) -> io::Result<()> {
    write_html(
        stream,
        StatusCode::MethodNotAllowed,
        "<h1>405 Method Not Allowed</h1>",
    )
}

/// Write a 503 Service Unavailable response.
///
/// # Errors
///
/// Returns `io::Error` if writing to the stream fails.
pub fn service_unavailable(stream: &mut TcpStream) -> io::Result<()> {
    write_html(stream, StatusCode::ServiceUnavailable, "")
}
