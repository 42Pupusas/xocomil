//! TCHAR validation — single source of truth for HTTP token character checks.
//!
//! Provides a [`TcharCheck`] trait with per-architecture SIMD implementations
//! using nibble-based parallel lookup (pshufb / vtbl / swizzle). Both
//! `scan.rs` and `validate.rs` consume this module instead of duplicating
//! TCHAR lookup logic.

/// Scalar TCHAR lookup table (RFC 7230 §3.2.6).
#[allow(clippy::redundant_pub_crate, clippy::cast_possible_truncation)]
pub(crate) static TABLE: [bool; 256] = {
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

/// Nibble lookup tables for SIMD TCHAR validation.
///
/// For each input byte, split into `lo = byte & 0x0F` and `hi = byte >> 4`.
/// `LO_NIBBLES[lo]` gives a bitmask of valid high-nibble values for that
/// low nibble. `HI_NIBBLES[hi]` gives the single bit for that high nibble.
/// `LO_NIBBLES[lo] & HI_NIBBLES[hi] != 0` iff the byte is a valid TCHAR.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "ssse3"),
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const LO_NIBBLES: [u8; 16] = [
    0xE8, 0xFC, 0xF8, 0xFC, 0xFC, 0xFC, 0xFC, 0xFC, 0xF8, 0xF8, 0xF4, 0x54, 0xD0, 0x54, 0xF4, 0x70,
];
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "ssse3"),
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const HI_NIBBLES: [u8; 16] = [
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// Per-architecture TCHAR SIMD operations.
///
/// Each architecture implements [`mask16`](TcharCheck::mask16) (returns a
/// bitmask) and optionally overrides [`all16`](TcharCheck::all16) when a
/// boolean result is cheaper than a full bitmask (e.g. NEON `vminvq_u8`).
///
/// The provided [`is_valid_token`](TcharCheck::is_valid_token) method
/// handles 16-byte SIMD chunks + scalar tail, so call sites don't need
/// to implement the loop themselves.
#[allow(clippy::redundant_pub_crate)]
pub(crate) trait TcharCheck {
    /// Returns a 16-bit mask where bit `i` = 1 iff byte `i` is a valid TCHAR.
    ///
    /// # Safety
    ///
    /// `ptr` must be valid for reads of 16 bytes.
    unsafe fn mask16(ptr: *const u8) -> u32;

    /// Returns `true` if all 16 bytes at `ptr` are valid TCHARs.
    ///
    /// Default delegates to [`mask16`](Self::mask16); architectures without
    /// efficient bitmask extraction (e.g. NEON) should override.
    ///
    /// # Safety
    ///
    /// `ptr` must be valid for reads of 16 bytes.
    #[inline]
    unsafe fn all16(ptr: *const u8) -> bool {
        // Safety: caller guarantees `ptr` is valid for 16 bytes.
        unsafe { Self::mask16(ptr) == 0xFFFF }
    }

    /// Validate an entire byte slice as a valid HTTP token.
    ///
    /// Uses SIMD for aligned 16-byte chunks, scalar [`TABLE`] for the tail.
    /// Returns `false` for empty slices.
    #[inline]
    fn is_valid_token(buf: &[u8]) -> bool {
        let len = buf.len();
        if len == 0 {
            return false;
        }
        let ptr = buf.as_ptr();
        let mut i = 0;
        while i + 16 <= len {
            // Safety: i + 16 <= len guarantees 16 readable bytes.
            if unsafe { !Self::all16(ptr.add(i)) } {
                return false;
            }
            i += 16;
        }
        while i < len {
            if !TABLE[buf[i] as usize] {
                return false;
            }
            i += 1;
        }
        true
    }
}

// ---------------------------------------------------------------------------
// x86-64: SSSE3 pshufb
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
#[allow(clippy::redundant_pub_crate)]
pub(crate) struct Ssse3;

#[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
impl TcharCheck for Ssse3 {
    #[inline]
    unsafe fn mask16(ptr: *const u8) -> u32 {
        // Safety: caller guarantees `ptr` is valid for 16 bytes.
        unsafe { ssse3_mask16(ptr) }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
#[target_feature(enable = "ssse3")]
#[inline]
#[allow(clippy::cast_sign_loss)]
unsafe fn ssse3_mask16(ptr: *const u8) -> u32 {
    use std::arch::x86_64::{
        _mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
        _mm_setzero_si128, _mm_shuffle_epi8, _mm_srli_epi16,
    };

    // Safety: caller guarantees `ptr` is valid for 16 bytes;
    // `#[target_feature(enable = "ssse3")]` ensures pshufb is available.
    unsafe {
        let chunk = _mm_loadu_si128(ptr.cast());
        let lo_tbl = _mm_loadu_si128(LO_NIBBLES.as_ptr().cast());
        let hi_tbl = _mm_loadu_si128(HI_NIBBLES.as_ptr().cast());
        let nibble_mask = _mm_set1_epi8(0x0F);

        let lo_nib = _mm_and_si128(chunk, nibble_mask);
        let hi_nib = _mm_and_si128(_mm_srli_epi16(chunk, 4), nibble_mask);
        let lo_shuf = _mm_shuffle_epi8(lo_tbl, lo_nib);
        let hi_shuf = _mm_shuffle_epi8(hi_tbl, hi_nib);
        let valid = _mm_and_si128(lo_shuf, hi_shuf);

        // valid[i] != 0 → TCHAR. cmpeq with zero → 0xFF where invalid.
        let invalid = _mm_cmpeq_epi8(valid, _mm_setzero_si128());
        // Invert: bit i = 1 means byte i IS a TCHAR.
        (!_mm_movemask_epi8(invalid)) as u32 & 0xFFFF
    }
}

/// Scalar TCHAR mask for x86-64 CPUs without SSSE3 (pre-2006 Intel,
/// pre-2011 AMD). Used when compiling without `-C target-feature=+ssse3`.
#[cfg(all(target_arch = "x86_64", not(target_feature = "ssse3")))]
#[allow(clippy::redundant_pub_crate)]
pub(crate) struct Sse2Only;

#[cfg(all(target_arch = "x86_64", not(target_feature = "ssse3")))]
impl TcharCheck for Sse2Only {
    #[inline]
    unsafe fn mask16(ptr: *const u8) -> u32 {
        let mut m = 0u32;
        for i in 0..16 {
            // Safety: caller guarantees `ptr` is valid for 16 bytes.
            if TABLE[unsafe { *ptr.add(i) } as usize] {
                m |= 1 << i;
            }
        }
        m
    }
}


// ---------------------------------------------------------------------------
// aarch64: NEON vqtbl1q_u8
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
pub(crate) struct Neon;

#[cfg(target_arch = "aarch64")]
impl TcharCheck for Neon {
    #[inline]
    unsafe fn mask16(ptr: *const u8) -> u32 {
        // Scalar fallback — NEON callers use all16 on the hot path.
        let mut m = 0u32;
        for i in 0..16 {
            // Safety: caller guarantees `ptr` is valid for 16 bytes.
            if TABLE[unsafe { *ptr.add(i) } as usize] {
                m |= 1 << i;
            }
        }
        m
    }

    #[inline]
    unsafe fn all16(ptr: *const u8) -> bool {
        use std::arch::aarch64::{
            vandq_u8, vdupq_n_u8, vld1q_u8, vminvq_u8, vqtbl1q_u8, vshrq_n_u8,
        };

        // Safety: caller guarantees `ptr` is valid for 16 bytes.
        unsafe {
            let chunk = vld1q_u8(ptr);
            let lo_tbl = vld1q_u8(LO_NIBBLES.as_ptr());
            let hi_tbl = vld1q_u8(HI_NIBBLES.as_ptr());
            let nibble_mask = vdupq_n_u8(0x0F);

            let lo_nib = vandq_u8(chunk, nibble_mask);
            let hi_nib = vandq_u8(vshrq_n_u8(chunk, 4), nibble_mask);
            let lo_shuf = vqtbl1q_u8(lo_tbl, lo_nib);
            let hi_shuf = vqtbl1q_u8(hi_tbl, hi_nib);
            let valid = vandq_u8(lo_shuf, hi_shuf);

            // vminvq_u8 == 0 means at least one byte had valid == 0 → not TCHAR.
            vminvq_u8(valid) != 0
        }
    }
}

// ---------------------------------------------------------------------------
// wasm32 + simd128: u8x16_swizzle
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) struct WasmSimd;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl TcharCheck for WasmSimd {
    #[inline]
    unsafe fn mask16(ptr: *const u8) -> u32 {
        use std::arch::wasm32::{
            u8x16_bitmask, u8x16_eq, u8x16_splat, u8x16_swizzle, v128_and, v128_load,
        };

        // Safety: caller guarantees `ptr` is valid for 16 bytes.
        unsafe {
            let chunk = v128_load(ptr.cast());
            let lo_tbl = v128_load(LO_NIBBLES.as_ptr().cast());
            let hi_tbl = v128_load(HI_NIBBLES.as_ptr().cast());
            let nibble_mask = u8x16_splat(0x0F);

            let lo_nib = v128_and(chunk, nibble_mask);
            let hi_nib = v128_and(std::arch::wasm32::u16x8_shr(chunk, 4), nibble_mask);
            let lo_shuf = u8x16_swizzle(lo_tbl, lo_nib);
            let hi_shuf = u8x16_swizzle(hi_tbl, hi_nib);
            let valid = v128_and(lo_shuf, hi_shuf);

            let invalid = u8x16_eq(valid, u8x16_splat(0));
            (!u8x16_bitmask(invalid)) as u32 & 0xFFFF
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar fallback
// ---------------------------------------------------------------------------

#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub(crate) struct Scalar;

#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
impl TcharCheck for Scalar {
    #[inline]
    unsafe fn mask16(ptr: *const u8) -> u32 {
        let mut m = 0u32;
        for i in 0..16 {
            // Safety: caller guarantees `ptr` is valid for 16 bytes.
            if TABLE[unsafe { *ptr.add(i) } as usize] {
                m |= 1 << i;
            }
        }
        m
    }
}

// ---------------------------------------------------------------------------
// Dispatch alias — resolves to the best implementation for the target.
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
#[allow(clippy::redundant_pub_crate)]
pub(crate) type Arch = Ssse3;

#[cfg(all(target_arch = "x86_64", not(target_feature = "ssse3")))]
#[allow(clippy::redundant_pub_crate)]
pub(crate) type Arch = Sse2Only;

#[cfg(target_arch = "aarch64")]
pub(crate) type Arch = Neon;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) type Arch = WasmSimd;

#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub(crate) type Arch = Scalar;
