#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use xocomil::request::Request;

#[derive(Debug, Arbitrary)]
struct FuzzHeader {
    name: String,
    value: String,
}

#[derive(Debug, Arbitrary)]
struct Input {
    method_idx: u8,
    path: String,
    version_idx: u8,
    headers: Vec<FuzzHeader>,
    extra_bytes: Vec<u8>,
}

const METHODS: &[&str] = &["GET", "HEAD", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "TRACE", "CONNECT", "FOO"];
const VERSIONS: &[&str] = &["HTTP/1.0", "HTTP/1.1", "HTTP/2.0", "HTTP/0.9", "JUNK"];

fuzz_target!(|input: Input| {
    let method = METHODS[input.method_idx as usize % METHODS.len()];
    let version = VERSIONS[input.version_idx as usize % VERSIONS.len()];

    let mut raw = Vec::new();

    // Request line
    raw.extend_from_slice(method.as_bytes());
    raw.push(b' ');
    raw.extend_from_slice(input.path.as_bytes());
    raw.push(b' ');
    raw.extend_from_slice(version.as_bytes());
    raw.extend_from_slice(b"\r\n");

    // Headers
    for hdr in &input.headers {
        raw.extend_from_slice(hdr.name.as_bytes());
        raw.extend_from_slice(b": ");
        raw.extend_from_slice(hdr.value.as_bytes());
        raw.extend_from_slice(b"\r\n");
    }

    // End of headers
    raw.extend_from_slice(b"\r\n");

    // Optional trailing bytes (body-like data)
    raw.extend_from_slice(&input.extra_bytes);

    let _ = Request::<32>::parse(&raw);
    let _ = Request::<4>::parse(&raw);
});
