#![no_main]

use libfuzzer_sys::fuzz_target;
use xocomil::request::Request;

fuzz_target!(|data: &[u8]| {
    // Default MAX_HDRS (32)
    let _ = Request::<32>::parse(data);

    // Small MAX_HDRS to exercise the TooManyHeaders path
    let _ = Request::<4>::parse(data);
});
