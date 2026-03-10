//! Head-to-head benchmarks comparing our custom HTTP parsing against
//! the industry-standard `httparse` crate (used by hyper).

use criterion::{Criterion, black_box, criterion_group, criterion_main};

use xocomil::request::Request;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Parse with httparse — no allocation in the hot path, matching the
/// zero-alloc discipline of our parser for a fair comparison.
fn httparse_parse(buf: &[u8]) -> httparse::Status<usize> {
    let mut headers = [httparse::EMPTY_HEADER; 32];
    let mut req = httparse::Request::new(&mut headers);
    req.parse(buf).unwrap()
}

// ---------------------------------------------------------------------------
// HTTP parsing: ours vs httparse
// ---------------------------------------------------------------------------

fn bench_parsing_minimal(c: &mut Criterion) {
    let mut group = c.benchmark_group("parse_minimal_get");

    let raw = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";

    group.bench_function("ours", |b| {
        b.iter(|| Request::<32>::parse(black_box(raw)).unwrap());
    });

    group.bench_function("httparse", |b| {
        b.iter(|| httparse_parse(black_box(raw)));
    });

    group.finish();
}

fn bench_parsing_htmx(c: &mut Criterion) {
    let mut group = c.benchmark_group("parse_htmx_request");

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

    group.bench_function("ours", |b| {
        b.iter(|| Request::<32>::parse(black_box(raw)).unwrap());
    });

    group.bench_function("httparse", |b| {
        b.iter(|| httparse_parse(black_box(raw)));
    });

    group.finish();
}

fn bench_parsing_many_headers(c: &mut Criterion) {
    let mut group = c.benchmark_group("parse_many_headers");

    let mut raw = b"GET /features HTTP/1.1\r\nHost: localhost\r\n".to_vec();
    for i in 0..30 {
        raw.extend_from_slice(format!("X-Header-{i}: value-{i}\r\n").as_bytes());
    }
    raw.extend_from_slice(b"\r\n");

    group.bench_function("ours", |b| {
        b.iter(|| Request::<32>::parse(black_box(&raw)).unwrap());
    });

    group.bench_function("httparse", |b| {
        b.iter(|| httparse_parse(black_box(&raw)));
    });

    group.finish();
}

fn bench_parsing_realistic_browser(c: &mut Criterion) {
    let mut group = c.benchmark_group("parse_realistic_browser");

    // Realistic Chrome request headers
    let raw = b"GET /articles/digital-signatures-explained HTTP/1.1\r\n\
Host: authentidoc.com\r\n\
Connection: keep-alive\r\n\
Cache-Control: max-age=0\r\n\
Upgrade-Insecure-Requests: 1\r\n\
User-Agent: Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36\r\n\
Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8\r\n\
Accept-Encoding: gzip, deflate, br\r\n\
Accept-Language: en-US,en;q=0.9,es;q=0.8\r\n\
Cookie: session=abc123; theme=dark\r\n\
If-None-Match: \"etag-value\"\r\n\
HX-Request: true\r\n\
HX-Target: #content\r\n\
HX-Current-URL: https://authentidoc.com/\r\n\
HX-Trigger: nav-link\r\n\
\r\n";

    group.bench_function("ours", |b| {
        b.iter(|| Request::<32>::parse(black_box(raw)).unwrap());
    });

    group.bench_function("httparse", |b| {
        b.iter(|| httparse_parse(black_box(raw)));
    });

    group.finish();
}

fn bench_parsing_long_path(c: &mut Criterion) {
    let mut group = c.benchmark_group("parse_long_path");

    let path = "/articles/".to_string() + &"a".repeat(200);
    let raw = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
    let raw = raw.into_bytes();

    group.bench_function("ours", |b| {
        b.iter(|| Request::<32>::parse(black_box(&raw)).unwrap());
    });

    group.bench_function("httparse", |b| {
        b.iter(|| httparse_parse(black_box(&raw)));
    });

    group.finish();
}

// ---------------------------------------------------------------------------
// Header lookup after parsing: ours vs httparse
// ---------------------------------------------------------------------------

fn bench_header_access(c: &mut Criterion) {
    let mut group = c.benchmark_group("header_access");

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

    // Our parsed request
    let our_req: Request = Request::parse(raw).unwrap();

    // httparse parsed request
    let mut headers = [httparse::EMPTY_HEADER; 32];
    let mut hp_req = httparse::Request::new(&mut headers);
    hp_req.parse(raw).unwrap();

    // Look up a header that's in the middle
    group.bench_function("ours_hx_request", |b| {
        b.iter(|| our_req.header(black_box("HX-Request")));
    });

    group.bench_function("httparse_hx_request", |b| {
        b.iter(|| {
            hp_req
                .headers
                .iter()
                .find(|h| h.name.eq_ignore_ascii_case("HX-Request"))
                .map(|h| h.value)
        });
    });

    // Look up a missing header (worst case scan)
    group.bench_function("ours_missing", |b| {
        b.iter(|| our_req.header(black_box("X-Nonexistent")));
    });

    group.bench_function("httparse_missing", |b| {
        b.iter(|| {
            hp_req
                .headers
                .iter()
                .find(|h| h.name.eq_ignore_ascii_case("X-Nonexistent"))
                .map(|h| h.value)
        });
    });

    group.finish();
}

// ---------------------------------------------------------------------------
// HTTP methods: POST, PUT, DELETE, PATCH, OPTIONS
// ---------------------------------------------------------------------------

fn bench_parsing_post_content_length(c: &mut Criterion) {
    let mut group = c.benchmark_group("parse_post_content_length");

    let raw = b"POST /api/users HTTP/1.1\r\n\
Host: api.example.com\r\n\
Content-Type: application/json\r\n\
Content-Length: 27\r\n\
Accept: application/json\r\n\
Authorization: Bearer tok123\r\n\
Connection: keep-alive\r\n\
\r\n{\"name\":\"alice\",\"age\":30}___";

    group.bench_function("ours", |b| {
        b.iter(|| Request::<32>::parse(black_box(raw)).unwrap());
    });

    group.bench_function("httparse", |b| {
        b.iter(|| httparse_parse(black_box(raw)));
    });

    group.finish();
}

fn bench_parsing_post_chunked(c: &mut Criterion) {
    let mut group = c.benchmark_group("parse_post_chunked");

    let raw = b"POST /upload HTTP/1.1\r\n\
Host: api.example.com\r\n\
Content-Type: application/octet-stream\r\n\
Transfer-Encoding: chunked\r\n\
Accept: */*\r\n\
Connection: keep-alive\r\n\
\r\n";

    group.bench_function("ours", |b| {
        b.iter(|| Request::<32>::parse(black_box(raw)).unwrap());
    });

    group.bench_function("httparse", |b| {
        b.iter(|| httparse_parse(black_box(raw)));
    });

    group.finish();
}

fn bench_parsing_put(c: &mut Criterion) {
    let mut group = c.benchmark_group("parse_put_request");

    let raw = b"PUT /api/users/42 HTTP/1.1\r\n\
Host: api.example.com\r\n\
Content-Type: application/json\r\n\
Content-Length: 31\r\n\
Accept: application/json\r\n\
If-Match: \"etag-abc\"\r\n\
Authorization: Bearer tok123\r\n\
Connection: keep-alive\r\n\
\r\n";

    group.bench_function("ours", |b| {
        b.iter(|| Request::<32>::parse(black_box(raw)).unwrap());
    });

    group.bench_function("httparse", |b| {
        b.iter(|| httparse_parse(black_box(raw)));
    });

    group.finish();
}

fn bench_parsing_delete(c: &mut Criterion) {
    let mut group = c.benchmark_group("parse_delete_request");

    let raw = b"DELETE /api/users/42 HTTP/1.1\r\n\
Host: api.example.com\r\n\
Authorization: Bearer tok123\r\n\
Accept: application/json\r\n\
Connection: keep-alive\r\n\
\r\n";

    group.bench_function("ours", |b| {
        b.iter(|| Request::<32>::parse(black_box(raw)).unwrap());
    });

    group.bench_function("httparse", |b| {
        b.iter(|| httparse_parse(black_box(raw)));
    });

    group.finish();
}

fn bench_parsing_patch(c: &mut Criterion) {
    let mut group = c.benchmark_group("parse_patch_request");

    let raw = b"PATCH /api/users/42 HTTP/1.1\r\n\
Host: api.example.com\r\n\
Content-Type: application/json\r\n\
Content-Length: 16\r\n\
Accept: application/json\r\n\
Authorization: Bearer tok123\r\n\
Connection: keep-alive\r\n\
\r\n";

    group.bench_function("ours", |b| {
        b.iter(|| Request::<32>::parse(black_box(raw)).unwrap());
    });

    group.bench_function("httparse", |b| {
        b.iter(|| httparse_parse(black_box(raw)));
    });

    group.finish();
}

fn bench_parsing_options(c: &mut Criterion) {
    let mut group = c.benchmark_group("parse_options_request");

    let raw = b"OPTIONS /api/users HTTP/1.1\r\n\
Host: api.example.com\r\n\
Origin: https://app.example.com\r\n\
Access-Control-Request-Method: POST\r\n\
Access-Control-Request-Headers: Content-Type, Authorization\r\n\
Connection: keep-alive\r\n\
\r\n";

    group.bench_function("ours", |b| {
        b.iter(|| Request::<32>::parse(black_box(raw)).unwrap());
    });

    group.bench_function("httparse", |b| {
        b.iter(|| httparse_parse(black_box(raw)));
    });

    group.finish();
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

criterion_group!(
    benches,
    bench_parsing_minimal,
    bench_parsing_htmx,
    bench_parsing_many_headers,
    bench_parsing_realistic_browser,
    bench_parsing_long_path,
    bench_header_access,
    bench_parsing_post_content_length,
    bench_parsing_post_chunked,
    bench_parsing_put,
    bench_parsing_delete,
    bench_parsing_patch,
    bench_parsing_options,
);
criterion_main!(benches);
