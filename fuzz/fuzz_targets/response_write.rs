#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use xocomil::response::Response;

#[derive(Debug, Arbitrary)]
struct FuzzHeader {
    name: String,
    value: Vec<u8>,
}

#[derive(Debug, Arbitrary)]
struct Input {
    status_idx: u8,
    headers: Vec<FuzzHeader>,
    body: Vec<u8>,
}

use xocomil::headers::StatusCode;

const STATUS_CODES: &[StatusCode] = &[
    StatusCode::Continue,
    StatusCode::SwitchingProtocols,
    StatusCode::Ok,
    StatusCode::Created,
    StatusCode::Accepted,
    StatusCode::NoContent,
    StatusCode::MovedPermanently,
    StatusCode::Found,
    StatusCode::SeeOther,
    StatusCode::NotModified,
    StatusCode::TemporaryRedirect,
    StatusCode::PermanentRedirect,
    StatusCode::BadRequest,
    StatusCode::Unauthorized,
    StatusCode::Forbidden,
    StatusCode::NotFound,
    StatusCode::MethodNotAllowed,
    StatusCode::Conflict,
    StatusCode::Gone,
    StatusCode::LengthRequired,
    StatusCode::PayloadTooLarge,
    StatusCode::UriTooLong,
    StatusCode::UnsupportedMediaType,
    StatusCode::UnprocessableEntity,
    StatusCode::TooManyRequests,
    StatusCode::InternalServerError,
    StatusCode::NotImplemented,
    StatusCode::BadGateway,
    StatusCode::ServiceUnavailable,
    StatusCode::GatewayTimeout,
];

fuzz_target!(|input: Input| {
    let status = STATUS_CODES[input.status_idx as usize % STATUS_CODES.len()];
    let mut resp: Response<'_, 16> = Response::new(status);

    for hdr in &input.headers {
        match resp.header(hdr.name.as_str(), &hdr.value) {
            Ok(r) => resp = r,
            Err(_) => return,
        }
    }

    let mut out = Vec::new();
    let _ = resp.write(&mut out, &input.body);
});
