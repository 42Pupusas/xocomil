//! # xocomil
//!
//! A lightweight, zero-allocation HTTP/1.1 request parser and response writer
//! for **GET and HEAD requests only**.
//!
//! Designed for static file servers, reverse proxies, and read-only HTTP
//! endpoints where every allocation counts. Methods other than GET and HEAD
//! are rejected at parse time — this is not a general-purpose HTTP library.
//!
//! Request parsing borrows directly from the caller's read buffer, and
//! response headers are serialized to a stack buffer — no heap allocations
//! on the hot path.
//!
//! ## Parsing requests
//!
//! ```
//! use xocomil::request::Request;
//! use xocomil::headers::RequestHeader;
//!
//! let raw = b"GET /index.html HTTP/1.1\r\nHost: example.com\r\n\r\n";
//! let req: Request = Request::parse(raw).unwrap();
//!
//! assert_eq!(req.path(), b"/index.html");
//!
//! // Type-safe header lookup (zero-cost, static dispatch)
//! assert_eq!(req.header(RequestHeader::Host), Some(&b"example.com"[..]));
//!
//! // Convert to &str on demand
//! assert_eq!(req.header_str("Host").unwrap(), Some("example.com"));
//! ```
//!
//! ## Writing responses
//!
//! ```
//! use xocomil::headers::{StatusCode, ResponseHeader};
//! use xocomil::response::Response;
//!
//! let mut output = Vec::new();
//!
//! Response::<16>::new(StatusCode::Ok)
//!     .header(ResponseHeader::ContentType, b"text/plain").unwrap()
//!     .write(&mut output, b"hello")
//!     .unwrap();
//!
//! let response = String::from_utf8(output).unwrap();
//! assert!(response.starts_with("HTTP/1.1 200 OK\r\n"));
//! assert!(response.ends_with("hello"));
//! ```

pub mod ascii;
pub(crate) mod bytes;
pub mod headers;
pub mod request;
pub mod response;
pub(crate) mod validate;
