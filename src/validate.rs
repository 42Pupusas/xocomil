//! HTTP validation as an extension trait on `[u8]`.
//!
//! Provides RFC 7230 conformance checks for header names, header values,
//! and request targets. The forbidden-byte check for header values uses
//! SSE2 on x86-64 (16 bytes per iteration) with a scalar fallback.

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

impl HttpValidate for [u8] {
    #[inline]
    fn is_valid_token(&self) -> bool {
        !self.is_empty() && self.iter().all(|&b| TCHAR[b as usize])
    }

    #[inline]
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_ptr_alignment
    )]
    fn is_valid_header_value(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{
                __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_or_si128,
                _mm_set1_epi8, _mm_setzero_si128,
            };
            let len = self.len();
            // Safety: SSE2 is guaranteed on all x86-64 processors.
            // All loads stay within `self[i..i+16]` where `i + 16 <= len`.
            unsafe {
                let nul = _mm_setzero_si128();
                let cr = _mm_set1_epi8(HttpChar::CarriageReturn.as_i8());
                let lf = _mm_set1_epi8(HttpChar::LineFeed.as_i8());
                let mut i = 0;

                while i + 16 <= len {
                    let chunk = _mm_loadu_si128(self.as_ptr().add(i).cast::<__m128i>());
                    let bad = _mm_or_si128(
                        _mm_cmpeq_epi8(chunk, nul),
                        _mm_or_si128(_mm_cmpeq_epi8(chunk, cr), _mm_cmpeq_epi8(chunk, lf)),
                    );
                    if _mm_movemask_epi8(bad) != 0 {
                        return false;
                    }
                    i += 16;
                }

                // Scalar tail
                while i < len {
                    let b = *self.get_unchecked(i);
                    if b == HttpChar::Null || b == HttpChar::CarriageReturn || b == HttpChar::LineFeed {
                        return false;
                    }
                    i += 1;
                }

                true
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        {
            self.iter().all(|&b| b != HttpChar::Null && b != HttpChar::CarriageReturn && b != HttpChar::LineFeed)
        }
    }

    #[inline]
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_ptr_alignment
    )]
    fn is_valid_request_target(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{
                __m128i, _mm_andnot_si128, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_max_epu8,
                _mm_movemask_epi8, _mm_set1_epi8,
            };
            let len = self.len();
            // Safety: SSE2 is guaranteed on all x86-64 processors.
            // All loads stay within `self[i..i+16]` where `i + 16 <= len`.
            unsafe {
                let min_valid = _mm_set1_epi8(HttpChar::Space.as_i8());
                let del = _mm_set1_epi8(HttpChar::Delete.as_i8());
                let mut i = 0;

                while i + 16 <= len {
                    let chunk = _mm_loadu_si128(self.as_ptr().add(i).cast::<__m128i>());
                    // 0xFF where byte >= 0x20 (not a control char)
                    let not_ctrl = _mm_cmpeq_epi8(_mm_max_epu8(chunk, min_valid), chunk);
                    // 0xFF where byte == 0x7F
                    let is_del = _mm_cmpeq_epi8(chunk, del);
                    // 0xFF where byte is valid: not control AND not DEL
                    let good = _mm_andnot_si128(is_del, not_ctrl);
                    if _mm_movemask_epi8(good) != 0xFFFF {
                        return false;
                    }
                    i += 16;
                }

                // Scalar tail
                while i < len {
                    let b = *self.get_unchecked(i);
                    if b <= 0x1F || b == HttpChar::Delete {
                        return false;
                    }
                    i += 1;
                }

                true
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        {
            self.iter().all(|&b| b > 0x1F && b != HttpChar::Delete)
        }
    }

    #[inline]
    fn trim_ows(&self) -> &[u8] {
        let len = self.len();
        let mut start = 0;
        while start < len {
            let b = unsafe { *self.get_unchecked(start) };
            if b != HttpChar::Space && b != HttpChar::HorizontalTab {
                break;
            }
            start += 1;
        }
        let mut end = len;
        while end > start {
            let b = unsafe { *self.get_unchecked(end - 1) };
            if b != HttpChar::Space && b != HttpChar::HorizontalTab {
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
