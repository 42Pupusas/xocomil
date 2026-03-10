use criterion::{Criterion, black_box, criterion_group, criterion_main};

use xocomil::headers::{ResponseHeader, StatusCode};
use xocomil::request::Request;
use xocomil::response::Response;

// ---------------------------------------------------------------------------
// HTTP request parsing
// ---------------------------------------------------------------------------

fn bench_parse_headers(c: &mut Criterion) {
    let mut group = c.benchmark_group("http_parsing");

    // Minimal GET request
    group.bench_function("minimal_get", |b| {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        b.iter(|| Request::<32>::parse(black_box(raw)).unwrap());
    });

    // Typical HTMX request with several headers
    group.bench_function("htmx_request", |b| {
        let raw = b"GET /about HTTP/1.1\r\n\
            Host: localhost:8080\r\n\
            Accept: text/html\r\n\
            HX-Request: true\r\n\
            HX-Target: #content\r\n\
            HX-Current-URL: http://localhost:8080/\r\n\
            User-Agent: Mozilla/5.0\r\n\
            Accept-Language: en-US,en;q=0.9\r\n\
            Connection: keep-alive\r\n\
            \r\n";
        b.iter(|| Request::<32>::parse(black_box(raw)).unwrap());
    });

    // Request with many headers (stress test)
    group.bench_function("many_headers", |b| {
        let mut raw = b"GET /features HTTP/1.1\r\nHost: localhost\r\n".to_vec();
        for i in 0..30 {
            raw.extend_from_slice(format!("X-Header-{i}: value-{i}\r\n").as_bytes());
        }
        raw.extend_from_slice(b"\r\n");
        b.iter(|| Request::<32>::parse(black_box(&raw)).unwrap());
    });

    // Long path
    group.bench_function("long_path", |b| {
        let path = "/articles/".to_string() + &"a".repeat(200);
        let raw = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let raw = raw.as_bytes();
        b.iter(|| Request::<32>::parse(black_box(raw)).unwrap());
    });

    group.finish();
}

fn bench_header_lookup(c: &mut Criterion) {
    let mut group = c.benchmark_group("header_lookup");

    let raw = b"GET / HTTP/1.1\r\n\
        Host: localhost:8080\r\n\
        Accept: text/html\r\n\
        HX-Request: true\r\n\
        HX-History-Restore-Request: false\r\n\
        User-Agent: Mozilla/5.0\r\n\
        Accept-Language: en-US\r\n\
        Cache-Control: no-cache\r\n\
        Connection: keep-alive\r\n\
        \r\n";
    let req: Request = Request::parse(raw).unwrap();

    // First header (best case)
    group.bench_function("first_header", |b| {
        b.iter(|| req.header(black_box("Host")));
    });

    // Middle header
    group.bench_function("middle_header", |b| {
        b.iter(|| req.header(black_box("HX-Request")));
    });

    // Last header
    group.bench_function("last_header", |b| {
        b.iter(|| req.header(black_box("Connection")));
    });

    // Case-insensitive match
    group.bench_function("case_insensitive", |b| {
        b.iter(|| req.header(black_box("hx-request")));
    });

    // Missing header (worst case — scans all)
    group.bench_function("missing_header", |b| {
        b.iter(|| req.header(black_box("X-Nonexistent")));
    });

    group.finish();
}

// ---------------------------------------------------------------------------
// HTTP response writing
// ---------------------------------------------------------------------------

fn bench_response_write_simple(c: &mut Criterion) {
    let mut group = c.benchmark_group("response_write_simple");

    // Minimal response with small body
    group.bench_function("minimal_200", |b| {
        let body = b"OK";
        let mut buf = Vec::with_capacity(256);
        b.iter(|| {
            buf.clear();
            Response::<16>::new(StatusCode::Ok)
                .write(black_box(&mut buf), black_box(body))
                .unwrap();
        });
    });

    // Headers-only write (streaming use case)
    group.bench_function("headers_only", |b| {
        let mut buf = Vec::with_capacity(256);
        b.iter(|| {
            buf.clear();
            Response::<16>::new(StatusCode::Ok)
                .header(ResponseHeader::ContentType, b"application/octet-stream")
                .unwrap()
                .header(ResponseHeader::Connection, b"keep-alive")
                .unwrap()
                .write_headers_to(black_box(&mut buf))
                .unwrap();
        });
    });

    // 404 response (common fast path)
    group.bench_function("not_found", |b| {
        let body = b"Not Found";
        let mut buf = Vec::with_capacity(256);
        b.iter(|| {
            buf.clear();
            Response::<16>::new(StatusCode::NotFound)
                .write(black_box(&mut buf), black_box(body))
                .unwrap();
        });
    });

    group.finish();
}

fn bench_response_write_complex(c: &mut Criterion) {
    let mut group = c.benchmark_group("response_write_complex");

    // Typical HTML response with several headers
    group.bench_function("html_with_headers", |b| {
        let body = b"<html><body><h1>Hello, World!</h1></body></html>";
        let mut buf = Vec::with_capacity(512);
        b.iter(|| {
            buf.clear();
            Response::<16>::new(StatusCode::Ok)
                .header(ResponseHeader::ContentType, b"text/html; charset=utf-8")
                .unwrap()
                .header(ResponseHeader::CacheControl, b"max-age=3600, public")
                .unwrap()
                .header(ResponseHeader::Connection, b"keep-alive")
                .unwrap()
                .header(ResponseHeader::Server, b"xocomil/0.1")
                .unwrap()
                .write(black_box(&mut buf), black_box(body))
                .unwrap();
        });
    });

    // Many headers (stress test)
    group.bench_function("many_headers", |b| {
        let mut buf = Vec::with_capacity(1024);
        b.iter(|| {
            buf.clear();
            let mut resp = Response::<16>::new(StatusCode::Ok)
                .header(ResponseHeader::ContentType, b"application/json")
                .unwrap()
                .header(ResponseHeader::CacheControl, b"no-store")
                .unwrap()
                .header(ResponseHeader::Connection, b"keep-alive")
                .unwrap()
                .header(ResponseHeader::Server, b"xocomil/0.1")
                .unwrap()
                .header(ResponseHeader::Vary, b"Accept-Encoding")
                .unwrap()
                .header(ResponseHeader::ETag, b"\"abc123\"")
                .unwrap()
                .header(
                    ResponseHeader::AccessControlAllowOrigin,
                    b"https://example.com",
                )
                .unwrap();
            for i in 0..8 {
                // Pre-formatted to avoid alloc in the loop
                static CUSTOM: [&[u8]; 8] = [
                    b"v0", b"v1", b"v2", b"v3", b"v4", b"v5", b"v6", b"v7",
                ];
                static NAMES: [&str; 8] = [
                    "X-Custom-0",
                    "X-Custom-1",
                    "X-Custom-2",
                    "X-Custom-3",
                    "X-Custom-4",
                    "X-Custom-5",
                    "X-Custom-6",
                    "X-Custom-7",
                ];
                resp = resp.header(NAMES[i], CUSTOM[i]).unwrap();
            }
            resp.write(black_box(&mut buf), black_box(b"{}")).unwrap();
        });
    });

    // Large body (Content-Length auto-format)
    group.bench_function("large_body_1kb", |b| {
        let body = vec![b'x'; 1024];
        let mut buf = Vec::with_capacity(2048);
        b.iter(|| {
            buf.clear();
            Response::<16>::new(StatusCode::Ok)
                .header(ResponseHeader::ContentType, b"text/plain")
                .unwrap()
                .write(black_box(&mut buf), black_box(&body))
                .unwrap();
        });
    });

    group.finish();
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

criterion_group!(
    benches,
    bench_parse_headers,
    bench_header_lookup,
    bench_response_write_simple,
    bench_response_write_complex,
);
criterion_main!(benches);
