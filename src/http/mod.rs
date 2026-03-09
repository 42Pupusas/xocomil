pub mod request;
pub mod response;

#[derive(Clone, Copy)]
pub enum RequestHeader {
    HxRequest,
    HxHistoryRestoreRequest,
}

impl RequestHeader {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HxRequest => "HX-Request",
            Self::HxHistoryRestoreRequest => "HX-History-Restore-Request",
        }
    }
}

#[derive(Clone, Copy)]
pub enum ResponseHeader {
    ContentType,
    ContentLength,
    CacheControl,
    Vary,
    Connection,
}

impl ResponseHeader {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ContentType => "Content-Type",
            Self::ContentLength => "Content-Length",
            Self::CacheControl => "Cache-Control",
            Self::Vary => "Vary",
            Self::Connection => "Connection",
        }
    }
}

#[derive(Clone, Copy)]
pub enum StatusCode {
    Ok,
    NotFound,
    MethodNotAllowed,
    ServiceUnavailable,
}

impl StatusCode {
    pub const fn code(self) -> u16 {
        match self {
            Self::Ok => 200,
            Self::NotFound => 404,
            Self::MethodNotAllowed => 405,
            Self::ServiceUnavailable => 503,
        }
    }

    pub const fn reason(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::NotFound => "Not Found",
            Self::MethodNotAllowed => "Method Not Allowed",
            Self::ServiceUnavailable => "Service Unavailable",
        }
    }
}
