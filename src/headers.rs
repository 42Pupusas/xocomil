//! HTTP header name types and the [`HeaderName`] trait.
//!
//! Provides type-safe header enums ([`RequestHeader`], [`ResponseHeader`])
//! and the generic [`HeaderName`] trait that unifies enum and `&str` lookups.

/// Trait for types that can be used as an HTTP header name.
///
/// Implemented for [`RequestHeader`], [`ResponseHeader`], and `&str`,
/// enabling both type-safe and dynamic header lookups with zero overhead.
///
/// The lifetime parameter ensures that enum variants (which return
/// `&'static str`) and string slices both work correctly when the
/// name needs to be stored.
pub trait HeaderName<'name>: Copy {
    /// Return the header name as bytes.
    fn as_header_bytes(self) -> &'name [u8];

    /// Return the header name as a string slice.
    #[inline]
    fn as_header_str(self) -> &'name str {
        // Safety: all implementations produce valid UTF-8 (enum variants
        // return static strings, and &str is always valid UTF-8).
        unsafe { std::str::from_utf8_unchecked(self.as_header_bytes()) }
    }
}

impl<'name> HeaderName<'name> for &'name str {
    #[inline]
    fn as_header_bytes(self) -> &'name [u8] {
        self.as_bytes()
    }

    #[inline]
    fn as_header_str(self) -> &'name str {
        self
    }
}

impl<'name> HeaderName<'name> for &'name [u8] {
    #[inline]
    fn as_header_bytes(self) -> &'name [u8] {
        self
    }
}

impl<'name> HeaderName<'name> for RequestHeader {
    #[inline]
    fn as_header_bytes(self) -> &'name [u8] {
        self.as_str().as_bytes()
    }
}

impl<'name> HeaderName<'name> for ResponseHeader {
    #[inline]
    fn as_header_bytes(self) -> &'name [u8] {
        self.as_str().as_bytes()
    }
}

/// Standard HTTP request header names.
///
/// Use with [`crate::request::Request::header`] for type-safe, zero-cost lookups.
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
/// Use with [`crate::response::Response::header`] via [`as_str`](Self::as_str),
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
