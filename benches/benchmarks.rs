use criterion::{Criterion, black_box, criterion_group, criterion_main};

use xocomil::http::request::{self, parse_headers};

type Request<'a> = request::Request<'a>;

// ---------------------------------------------------------------------------
// HTTP request parsing
// ---------------------------------------------------------------------------

fn bench_parse_headers(c: &mut Criterion) {
    let mut group = c.benchmark_group("http_parsing");

    // Minimal GET request
    group.bench_function("minimal_get", |b| {
        let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        b.iter(|| parse_headers::<32>(black_box(raw)).unwrap());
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
        b.iter(|| parse_headers::<32>(black_box(raw)).unwrap());
    });

    // Request with many headers (stress test)
    group.bench_function("many_headers", |b| {
        let mut raw = b"GET /features HTTP/1.1\r\n".to_vec();
        for i in 0..30 {
            raw.extend_from_slice(format!("X-Header-{i}: value-{i}\r\n").as_bytes());
        }
        raw.extend_from_slice(b"\r\n");
        b.iter(|| parse_headers::<32>(black_box(&raw)).unwrap());
    });

    // Long path
    group.bench_function("long_path", |b| {
        let path = "/articles/".to_string() + &"a".repeat(200);
        let raw = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let raw = raw.as_bytes();
        b.iter(|| parse_headers::<32>(black_box(raw)).unwrap());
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
    let req: Request = parse_headers(raw).unwrap();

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
// Harness
// ---------------------------------------------------------------------------

criterion_group!(benches, bench_parse_headers, bench_header_lookup,);
criterion_main!(benches);
