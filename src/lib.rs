//! # xocomil
//!
//! A lightweight, zero-allocation HTTP/1.1 request parser and response writer.
//!
//! Designed for high-performance web servers where every allocation counts.
//! Request parsing borrows directly from the caller's read buffer, and
//! response headers are serialized to a stack buffer — no heap allocations
//! on the hot path.
//!
//! ## Parsing requests
//!
//! ```
//! use xocomil::http::request::{self, parse_headers, Request};
//! use xocomil::http::RequestHeader;
//!
//! let raw = b"GET /index.html HTTP/1.1\r\nHost: example.com\r\n\r\n";
//! let req: Request = parse_headers(raw).unwrap();
//!
//! assert_eq!(req.path(), "/index.html");
//!
//! // Type-safe header lookup (zero-cost, static dispatch)
//! assert_eq!(req.header(RequestHeader::Host), Some("example.com"));
//!
//! // Dynamic header lookup
//! assert_eq!(req.header("Host"), Some("example.com"));
//! ```
//!
//! ## Writing responses
//!
//! ```
//! use xocomil::http::StatusCode;
//! use xocomil::http::response::Response;
//!
//! let mut output = Vec::new();
//! Response::<16>::new(StatusCode::Ok)
//!     .header("Content-Type", "text/plain").unwrap()
//!     .write(&mut output, b"hello")
//!     .unwrap();
//!
//! let response = String::from_utf8(output).unwrap();
//! assert!(response.starts_with("HTTP/1.1 200 OK\r\n"));
//! assert!(response.ends_with("hello"));
//! ```

pub mod http;
