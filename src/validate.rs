//! HTTP validation as an extension trait on `[u8]`.
//!
//! Provides RFC 7230 conformance checks for header names, header values,
//! and request targets. The forbidden-byte checks use SIMD on x86-64
//! (SSE2), aarch64 (NEON), and wasm32 (simd128), with a scalar fallback.

use crate::ascii::HttpChar;

/// Lookup table for valid HTTP token characters (RFC 7230 §3.2.6).
/// Index by byte value; `true` means the byte is a valid `tchar`.
///
/// ```text
/// tchar = "!" / "#" / "$" / "%" / "&" / "'" / "*" / "+"
///       / "-" / "." / "^" / "_" / "`" / "|" / "~" / DIGIT / ALPHA
/// ```
#[allow(clippy::cast_possible_truncation)]
pub static TCHAR: [bool; 256] = {
    let mut t = [false; 256];
    let mut i = 0u16;
    while i < 256 {
        t[i as usize] = matches!(
            i as u8,
            b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+'
                | b'-' | b'.' | b'^' | b'_' | b'`' | b'|' | b'~'
                | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z'
        );
        i += 1;
    }
    t
};

/// Extension trait providing HTTP validation on byte slices.
///
/// All methods are pure predicates — they return `bool` so callers can
/// map failures to their own error types (`RequestError`, `io::Error`,
/// etc.).
pub trait HttpValidate {
    /// Returns `true` if every byte is a valid HTTP token character
    /// (RFC 7230 §3.2.6 `tchar`) and the slice is non-empty.
    fn is_valid_token(&self) -> bool;

    /// Returns `true` if the slice contains no forbidden header-value
    /// bytes: NUL (0x00), CR (0x0D), LF (0x0A).
    ///
    /// Uses SSE2 on x86-64 to scan 16 bytes at a time.
    fn is_valid_header_value(&self) -> bool;

    /// Returns `true` if the slice contains no control characters
    /// (0x00–0x1F, 0x7F). Used for request-target validation.
    ///
    /// **Note:** Space (`0x20`) is allowed by this method. In the request
    /// parser, the path is extracted by splitting on spaces first, so
    /// spaces never appear in the path slice. If you call this method on
    /// unsplit input, be aware that spaces will pass validation.
    ///
    /// **Note:** High bytes (0x80–0xFF) are permitted per RFC 7230, which
    /// treats request-targets as opaque octets. Callers that interpret
    /// the path as UTF-8 or apply percent-decoding should perform their
    /// own validation to prevent encoding-confusion attacks (e.g. overlong
    /// UTF-8 sequences being decoded as path separators).
    fn is_valid_request_target(&self) -> bool;

    /// Trim leading and trailing optional whitespace (SP / HTAB)
    /// per RFC 7230 §3.2.6.
    fn trim_ows(&self) -> &[u8];
}

// ---------------------------------------------------------------------------
// Shared bitmask-based implementation (SSE2 + wasm SIMD)
// ---------------------------------------------------------------------------

/// Generates `is_valid_header_value` and `is_valid_request_target` using a
/// bitmask SIMD strategy. Each call site defines `simd_splat!`, `simd_load!`,
/// `simd_cmpeq!`, `simd_or!`, `simd_bitmask!`, `simd_max_epu8!`, and
/// `simd_andnot!` helper macros that abstract over the architecture-specific
/// intrinsics before invoking this macro.
macro_rules! impl_bitmask_validate {
    () => {
        /// Safety: all SIMD loads stay within `buf[i..i+16]`
        /// where `i + 16 <= buf.len()`.
        #[inline]
        pub(super) fn is_valid_header_value(buf: &[u8]) -> bool {
            let len = buf.len();
            unsafe {
                let nul = simd_splat!(HttpChar::Null.as_u8());
                let cr = simd_splat!(HttpChar::CarriageReturn.as_u8());
                let lf = simd_splat!(HttpChar::LineFeed.as_u8());
                let mut i = 0;

                while i + 16 <= len {
                    let chunk = simd_load!(buf.as_ptr().add(i));
                    let bad = simd_or!(
                        simd_cmpeq!(chunk, nul),
                        simd_or!(simd_cmpeq!(chunk, cr), simd_cmpeq!(chunk, lf))
                    );
                    if simd_bitmask!(bad) != 0 {
                        return false;
                    }
                    i += 16;
                }

                while i < len {
                    let b = *buf.get_unchecked(i);
                    if b == HttpChar::Null
                        || b == HttpChar::CarriageReturn
                        || b == HttpChar::LineFeed
                    {
                        return false;
                    }
                    i += 1;
                }

                true
            }
        }

        #[inline]
        pub(super) fn is_valid_request_target(buf: &[u8]) -> bool {
            let len = buf.len();
            unsafe {
                let min_valid = simd_splat!(HttpChar::Space.as_u8());
                let del = simd_splat!(HttpChar::Delete.as_u8());
                let mut i = 0;

                while i + 16 <= len {
                    let chunk = simd_load!(buf.as_ptr().add(i));
                    let not_ctrl = simd_cmpeq!(simd_max_epu8!(chunk, min_valid), chunk);
                    let is_del = simd_cmpeq!(chunk, del);
                    let good = simd_andnot!(is_del, not_ctrl);
                    if simd_bitmask!(good) != 0xFFFF {
                        return false;
                    }
                    i += 16;
                }

                while i < len {
                    let b = *buf.get_unchecked(i);
                    if b <= 0x1F || b == HttpChar::Delete {
                        return false;
                    }
                    i += 1;
                }

                true
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Architecture-specific helpers
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_ptr_alignment
)]
mod sse2 {
    use std::arch::x86_64::{
        __m128i, _mm_andnot_si128, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_max_epu8,
        _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi8,
    };

    use crate::ascii::HttpChar;

    macro_rules! simd_splat {
        ($val:expr) => {
            _mm_set1_epi8($val as i8)
        };
    }
    macro_rules! simd_load {
        ($ptr:expr) => {
            _mm_loadu_si128(($ptr).cast::<__m128i>())
        };
    }
    macro_rules! simd_cmpeq {
        ($a:expr, $b:expr) => {
            _mm_cmpeq_epi8($a, $b)
        };
    }
    macro_rules! simd_or {
        ($a:expr, $b:expr) => {
            _mm_or_si128($a, $b)
        };
    }
    macro_rules! simd_bitmask {
        ($v:expr) => {
            _mm_movemask_epi8($v) as u32
        };
    }
    macro_rules! simd_max_epu8 {
        ($a:expr, $b:expr) => {
            _mm_max_epu8($a, $b)
        };
    }
    macro_rules! simd_andnot {
        ($negate:expr, $other:expr) => {
            _mm_andnot_si128($negate, $other)
        };
    }

    impl_bitmask_validate!();
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::{
        vbicq_u8, vceqq_u8, vcgeq_u8, vdupq_n_u8, vld1q_u8, vmaxvq_u8, vminvq_u8, vorrq_u8,
    };

    use crate::ascii::HttpChar;

    /// Safety: NEON is guaranteed on all aarch64 processors.
    /// All loads stay within `buf[i..i+16]` where `i + 16 <= buf.len()`.
    #[inline]
    pub(super) fn is_valid_header_value(buf: &[u8]) -> bool {
        let len = buf.len();
        unsafe {
            let nul = vdupq_n_u8(HttpChar::Null.as_u8());
            let cr = vdupq_n_u8(HttpChar::CarriageReturn.as_u8());
            let lf = vdupq_n_u8(HttpChar::LineFeed.as_u8());
            let mut i = 0;

            while i + 16 <= len {
                let chunk = vld1q_u8(buf.as_ptr().add(i));
                let bad = vorrq_u8(
                    vceqq_u8(chunk, nul),
                    vorrq_u8(vceqq_u8(chunk, cr), vceqq_u8(chunk, lf)),
                );
                if vmaxvq_u8(bad) != 0 {
                    return false;
                }
                i += 16;
            }

            while i < len {
                let b = *buf.get_unchecked(i);
                if b == HttpChar::Null || b == HttpChar::CarriageReturn || b == HttpChar::LineFeed {
                    return false;
                }
                i += 1;
            }

            true
        }
    }

    #[inline]
    pub(super) fn is_valid_request_target(buf: &[u8]) -> bool {
        let len = buf.len();
        unsafe {
            let min_valid = vdupq_n_u8(HttpChar::Space.as_u8());
            let del = vdupq_n_u8(HttpChar::Delete.as_u8());
            let mut i = 0;

            while i + 16 <= len {
                let chunk = vld1q_u8(buf.as_ptr().add(i));
                let not_ctrl = vcgeq_u8(chunk, min_valid);
                let is_del = vceqq_u8(chunk, del);
                let good = vbicq_u8(not_ctrl, is_del);
                if vminvq_u8(good) == 0 {
                    return false;
                }
                i += 16;
            }

            while i < len {
                let b = *buf.get_unchecked(i);
                if b <= 0x1F || b == HttpChar::Delete {
                    return false;
                }
                i += 1;
            }

            true
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::cast_sign_loss)]
mod wasm_simd {
    use std::arch::wasm32::{
        u8x16_bitmask, u8x16_eq, u8x16_max, u8x16_splat, v128_andnot, v128_load, v128_or,
    };

    use crate::ascii::HttpChar;

    macro_rules! simd_splat {
        ($val:expr) => {
            u8x16_splat($val)
        };
    }
    macro_rules! simd_load {
        ($ptr:expr) => {
            v128_load(($ptr).cast())
        };
    }
    macro_rules! simd_cmpeq {
        ($a:expr, $b:expr) => {
            u8x16_eq($a, $b)
        };
    }
    macro_rules! simd_or {
        ($a:expr, $b:expr) => {
            v128_or($a, $b)
        };
    }
    macro_rules! simd_bitmask {
        ($v:expr) => {
            u8x16_bitmask($v) as u32
        };
    }
    macro_rules! simd_max_epu8 {
        ($a:expr, $b:expr) => {
            u8x16_max($a, $b)
        };
    }
    macro_rules! simd_andnot {
        ($negate:expr, $other:expr) => {
            v128_andnot($other, $negate)
        };
    }

    impl_bitmask_validate!();
}

#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
mod scalar {
    use crate::ascii::HttpChar;

    #[inline]
    pub(super) fn is_valid_header_value(buf: &[u8]) -> bool {
        buf.iter().all(|&b| {
            b != HttpChar::Null && b != HttpChar::CarriageReturn && b != HttpChar::LineFeed
        })
    }

    #[inline]
    pub(super) fn is_valid_request_target(buf: &[u8]) -> bool {
        buf.iter().all(|&b| b > 0x1F && b != HttpChar::Delete)
    }
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

macro_rules! dispatch_validate {
    ($fn_name:ident, $buf:expr) => {{
        #[cfg(target_arch = "x86_64")]
        {
            sse2::$fn_name($buf)
        }
        #[cfg(target_arch = "aarch64")]
        {
            neon::$fn_name($buf)
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            wasm_simd::$fn_name($buf)
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            scalar::$fn_name($buf)
        }
    }};
}

impl HttpValidate for [u8] {
    #[inline]
    fn is_valid_token(&self) -> bool {
        !self.is_empty() && self.iter().all(|&b| TCHAR[b as usize])
    }

    #[inline]
    fn is_valid_header_value(&self) -> bool {
        dispatch_validate!(is_valid_header_value, self)
    }

    #[inline]
    fn is_valid_request_target(&self) -> bool {
        dispatch_validate!(is_valid_request_target, self)
    }

    #[inline]
    fn trim_ows(&self) -> &[u8] {
        let len = self.len();
        if len == 0 {
            return self;
        }

        // Fast path: most header values start with a non-OWS byte
        // (the colon is immediately followed by the value).
        let first = self[0];
        let last = self[len - 1];
        let first_ok = first != HttpChar::Space && first != HttpChar::HorizontalTab;
        let last_ok = last != HttpChar::Space && last != HttpChar::HorizontalTab;
        if first_ok && last_ok {
            return self;
        }

        // Slow path: scan from the edges.
        let mut start = 0;
        while start < len {
            if self[start] != HttpChar::Space && self[start] != HttpChar::HorizontalTab {
                break;
            }
            start += 1;
        }
        let mut end = len;
        while end > start {
            if self[end - 1] != HttpChar::Space && self[end - 1] != HttpChar::HorizontalTab {
                break;
            }
            end -= 1;
        }
        &self[start..end]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // -----------------------------------------------------------------------
    // is_valid_token
    // -----------------------------------------------------------------------

    #[test]
    fn valid_token_alpha() {
        assert!(b"Host".is_valid_token());
        assert!(b"Content-Type".is_valid_token());
        assert!(b"X-My_Header.v2".is_valid_token());
    }

    #[test]
    fn valid_token_special_tchars() {
        assert!(b"!#$%&'*+-.^_`|~".is_valid_token());
    }

    #[test]
    fn invalid_token_empty() {
        assert!(!b"".is_valid_token());
    }

    #[test]
    fn invalid_token_space() {
        assert!(!b"Bad Name".is_valid_token());
    }

    #[test]
    fn invalid_token_control_char() {
        assert!(!b"Bad\x01Name".is_valid_token());
    }

    #[test]
    fn invalid_token_colon() {
        assert!(!b"Name:Value".is_valid_token());
    }

    #[test]
    fn invalid_token_crlf() {
        assert!(!b"Bad\r\nName".is_valid_token());
    }

    // -----------------------------------------------------------------------
    // is_valid_header_value
    // -----------------------------------------------------------------------

    #[test]
    fn valid_value_printable() {
        assert!(b"text/html; charset=utf-8".is_valid_header_value());
    }

    #[test]
    fn valid_value_empty() {
        assert!(b"".is_valid_header_value());
    }

    #[test]
    fn valid_value_high_bytes() {
        assert!([0x80u8, 0xFF, 0xFE].as_slice().is_valid_header_value());
    }

    #[test]
    fn invalid_value_nul() {
        assert!(!b"bad\x00value".is_valid_header_value());
    }

    #[test]
    fn invalid_value_cr() {
        assert!(!b"bad\rvalue".is_valid_header_value());
    }

    #[test]
    fn invalid_value_lf() {
        assert!(!b"bad\nvalue".is_valid_header_value());
    }

    #[test]
    fn invalid_value_crlf_injection() {
        assert!(!b"text/html\r\nX-Injected: evil".is_valid_header_value());
    }

    #[test]
    fn value_validation_simd_boundary() {
        // Exactly 16 bytes, forbidden byte at each position
        for pos in 0..16 {
            let mut buf = [b'a'; 16];
            buf[pos] = 0;
            assert!(!buf.as_slice().is_valid_header_value());
        }
        // 17 bytes — scalar tail handles the last byte
        let mut buf = [b'a'; 17];
        buf[16] = b'\r';
        assert!(!buf.as_slice().is_valid_header_value());
    }

    // -----------------------------------------------------------------------
    // is_valid_request_target
    // -----------------------------------------------------------------------

    #[test]
    fn valid_target_path() {
        assert!(b"/index.html".is_valid_request_target());
        assert!(b"/search?q=hello&lang=en".is_valid_request_target());
        assert!(b"/page#section".is_valid_request_target());
        assert!(b"/hello%20world".is_valid_request_target());
    }

    #[test]
    fn valid_target_high_bytes() {
        assert!([b'/', 0xFF, 0xFE].as_slice().is_valid_request_target());
    }

    #[test]
    fn invalid_target_nul() {
        assert!(!b"/file.txt\x00.jpg".is_valid_request_target());
    }

    #[test]
    fn invalid_target_control_chars() {
        for c in 0x00..=0x1F {
            let buf = [b'/', c];
            assert!(!buf.as_slice().is_valid_request_target(), "byte {c:#04x}");
        }
        assert!(!b"/path\x7F".is_valid_request_target());
    }

    // -----------------------------------------------------------------------
    // trim_ows
    // -----------------------------------------------------------------------

    #[test]
    fn trim_ows_leading() {
        assert_eq!(b"  value".trim_ows(), b"value");
    }

    #[test]
    fn trim_ows_trailing() {
        assert_eq!(b"value  ".trim_ows(), b"value");
    }

    #[test]
    fn trim_ows_both() {
        assert_eq!(b" \t value \t ".trim_ows(), b"value");
    }

    #[test]
    fn trim_ows_empty() {
        assert_eq!(b"".trim_ows(), b"");
    }

    #[test]
    fn trim_ows_only_whitespace() {
        assert_eq!(b"   ".trim_ows(), b"");
    }

    #[test]
    fn trim_ows_no_whitespace() {
        assert_eq!(b"value".trim_ows(), b"value");
    }

    #[test]
    fn trim_ows_tabs() {
        assert_eq!(b"\t\tvalue\t".trim_ows(), b"value");
    }
}
