#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use xocomil::body::{BodyKind, RequestBody};

#[derive(Debug, Arbitrary)]
struct Input {
    kind: BodyKindChoice,
    data: Vec<u8>,
}

#[derive(Debug, Arbitrary)]
enum BodyKindChoice {
    None,
    ContentLength(u16), // u16 to keep sizes reasonable for fuzzing
    Chunked,
}

fuzz_target!(|input: Input| {
    let kind = match input.kind {
        BodyKindChoice::None => BodyKind::None,
        BodyKindChoice::ContentLength(n) => BodyKind::ContentLength(n as u64),
        BodyKindChoice::Chunked => BodyKind::Chunked,
    };

    let mut buf = input.data;
    let _ = RequestBody::parse(&mut buf, kind);
});
