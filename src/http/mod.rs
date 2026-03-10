//! HTTP request parsing and response writing primitives.
//!
//! This module provides:
//! - [`RequestHeader`] / [`ResponseHeader`] — type-safe header name enums
//! - [`HeaderName`] — trait for generic header name lookup
//! - [`StatusCode`] — HTTP status codes
//! - [`request`] — zero-allocation request parsing
//! - [`response`] — zero-allocation response writing

pub mod request;
pub mod response;

/// Trait for types that can be used as an HTTP header name.
///
/// Implemented for [`RequestHeader`], [`ResponseHeader`], and `&str`,
/// enabling both type-safe and dynamic header lookups with zero overhead.
pub trait HeaderName {
    fn as_header_str(&self) -> &str;

    #[inline]
    fn as_header_bytes(&self) -> &[u8] {
        self.as_header_str().as_bytes()
    }
}

impl HeaderName for &str {
    #[inline]
    fn as_header_str(&self) -> &str {
        self
    }
}

impl HeaderName for RequestHeader {
    #[inline]
    fn as_header_str(&self) -> &str {
        self.as_str()
    }
}

impl HeaderName for ResponseHeader {
    #[inline]
    fn as_header_str(&self) -> &str {
        self.as_str()
    }
}

/// Standard HTTP request header names.
///
/// Use with [`request::Request::header`] for type-safe, zero-cost lookups.
/// Each variant maps to its canonical HTTP header string via [`as_str`](Self::as_str).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestHeader {
    Host,
    Accept,
    AcceptEncoding,
    AcceptLanguage,
    Authorization,
    CacheControl,
    Connection,
    ContentType,
    ContentLength,
    Cookie,
    IfNoneMatch,
    IfModifiedSince,
    Origin,
    Referer,
    UserAgent,
    Upgrade,
    UpgradeInsecureRequests,
}

impl RequestHeader {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Host => "Host",
            Self::Accept => "Accept",
            Self::AcceptEncoding => "Accept-Encoding",
            Self::AcceptLanguage => "Accept-Language",
            Self::Authorization => "Authorization",
            Self::CacheControl => "Cache-Control",
            Self::Connection => "Connection",
            Self::ContentType => "Content-Type",
            Self::ContentLength => "Content-Length",
            Self::Cookie => "Cookie",
            Self::IfNoneMatch => "If-None-Match",
            Self::IfModifiedSince => "If-Modified-Since",
            Self::Origin => "Origin",
            Self::Referer => "Referer",
            Self::UserAgent => "User-Agent",
            Self::Upgrade => "Upgrade",
            Self::UpgradeInsecureRequests => "Upgrade-Insecure-Requests",
        }
    }
}

/// Standard HTTP response header names.
///
/// Use with [`response::Response::header`] via [`as_str`](Self::as_str),
/// or pass raw `&str` for non-standard headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponseHeader {
    ContentType,
    ContentLength,
    CacheControl,
    Connection,
    Location,
    SetCookie,
    Vary,
    ETag,
    LastModified,
    Allow,
    Server,
    AccessControlAllowOrigin,
}

impl ResponseHeader {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ContentType => "Content-Type",
            Self::ContentLength => "Content-Length",
            Self::CacheControl => "Cache-Control",
            Self::Connection => "Connection",
            Self::Location => "Location",
            Self::SetCookie => "Set-Cookie",
            Self::Vary => "Vary",
            Self::ETag => "ETag",
            Self::LastModified => "Last-Modified",
            Self::Allow => "Allow",
            Self::Server => "Server",
            Self::AccessControlAllowOrigin => "Access-Control-Allow-Origin",
        }
    }
}

/// HTTP response status codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatusCode {
    Ok,
    NotFound,
    MethodNotAllowed,
    ServiceUnavailable,
}

impl StatusCode {
    #[must_use]
    pub const fn code(self) -> u16 {
        match self {
            Self::Ok => 200,
            Self::NotFound => 404,
            Self::MethodNotAllowed => 405,
            Self::ServiceUnavailable => 503,
        }
    }

    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::NotFound => "Not Found",
            Self::MethodNotAllowed => "Method Not Allowed",
            Self::ServiceUnavailable => "Service Unavailable",
        }
    }
}
