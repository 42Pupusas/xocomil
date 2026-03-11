#![no_main]

use libfuzzer_sys::fuzz_target;
use xocomil::body::{BodyKind, RequestBody};

fuzz_target!(|data: &[u8]| {
    // RequestBody::parse takes &mut [u8] (decodes in-place), so we need an owned copy.
    let mut buf = data.to_vec();
    let _ = RequestBody::parse(&mut buf, BodyKind::Chunked);
});
