//! SIMD-accelerated byte searching as an extension trait on `[u8]`.
//!
//! Uses SSE2 on x86-64, NEON on aarch64, and wasm SIMD on wasm32
//! (with `simd128`). Other architectures get a scalar fallback.

/// Extension trait providing fast byte-pattern searches on byte slices.
///
/// On x86-64 targets, searches use SSE2 intrinsics (guaranteed available
/// on all x86-64 processors). On aarch64, NEON intrinsics are used.
/// On wasm32 with `simd128`, wasm SIMD intrinsics are used.
/// Other architectures get a scalar fallback.
pub trait ByteSearch {
    /// Find the first occurrence of `needle`.
    fn find_byte(&self, needle: u8) -> Option<usize>;

    /// Find the first `\r\n` at or after `start`.
    fn find_crlf(&self, start: usize) -> Option<usize>;

    /// Find the `\r\n\r\n` header terminator at or after `start`.
    fn find_header_end(&self, start: usize) -> Option<usize>;
}

// ---------------------------------------------------------------------------
// Shared bitmask-based implementation (SSE2 + wasm SIMD)
// ---------------------------------------------------------------------------

/// Generates `find_byte`, `find_crlf`, and `find_header_end` using a
/// bitmask SIMD strategy. Each call site defines `simd_splat!`,
/// `simd_load!`, and `simd_mask!` helper macros that abstract over
/// the architecture-specific intrinsics before invoking this macro.
macro_rules! impl_bitmask_byte_search {
    () => {
        /// Safety: all SIMD loads stay within `buf[i..i+16]`
        /// where `i + 16 <= buf.len()`.
        #[inline]
        pub(super) fn find_byte(buf: &[u8], needle: u8) -> Option<usize> {
            let len = buf.len();
            unsafe {
                let nv = simd_splat!(needle);
                let mut i = 0;

                while i + 16 <= len {
                    let chunk = simd_load!(buf.as_ptr().add(i));
                    let mask = simd_mask!(chunk, nv);
                    if mask != 0 {
                        return Some(i + mask.trailing_zeros() as usize);
                    }
                    i += 16;
                }

                while i < len {
                    if *buf.get_unchecked(i) == needle {
                        return Some(i);
                    }
                    i += 1;
                }

                None
            }
        }

        /// Safety: `end = buf.len() - 1`, so `pos + 1` is always in bounds
        /// when `pos < end`.
        #[inline]
        pub(super) fn find_crlf(buf: &[u8], start: usize, end: usize) -> Option<usize> {
            let len = buf.len();
            unsafe {
                let cr = simd_splat!(HttpChar::CarriageReturn.as_u8());
                let mut i = start;

                while i + 16 <= len {
                    let chunk = simd_load!(buf.as_ptr().add(i));
                    let mut mask = simd_mask!(chunk, cr);

                    while mask != 0 {
                        let bit = mask.trailing_zeros() as usize;
                        let pos = i + bit;
                        if pos < end
                            && *buf.get_unchecked(pos + 1) == HttpChar::LineFeed
                        {
                            return Some(pos);
                        }
                        mask &= mask - 1;
                    }

                    i += 16;
                }

                while i < end {
                    if *buf.get_unchecked(i) == HttpChar::CarriageReturn
                        && *buf.get_unchecked(i + 1) == HttpChar::LineFeed
                    {
                        return Some(i);
                    }
                    i += 1;
                }

                None
            }
        }

        /// Safety: `end = buf.len() - 3`, so `pos + 1..pos + 3` is always
        /// in bounds when `pos < end`.
        #[inline]
        pub(super) fn find_header_end(
            buf: &[u8],
            start: usize,
            end: usize,
        ) -> Option<usize> {
            let len = buf.len();
            unsafe {
                let cr = simd_splat!(HttpChar::CarriageReturn.as_u8());
                let mut i = start;

                while i + 16 <= len {
                    let chunk = simd_load!(buf.as_ptr().add(i));
                    let mut mask = simd_mask!(chunk, cr);

                    while mask != 0 {
                        let bit = mask.trailing_zeros() as usize;
                        let pos = i + bit;
                        if pos < end
                            && *buf.get_unchecked(pos + 1) == HttpChar::LineFeed
                            && *buf.get_unchecked(pos + 2) == HttpChar::CarriageReturn
                            && *buf.get_unchecked(pos + 3) == HttpChar::LineFeed
                        {
                            return Some(pos + 4);
                        }
                        mask &= mask - 1;
                    }

                    i += 16;
                }

                while i < end {
                    if *buf.get_unchecked(i) == HttpChar::CarriageReturn
                        && *buf.get_unchecked(i + 1) == HttpChar::LineFeed
                        && *buf.get_unchecked(i + 2) == HttpChar::CarriageReturn
                        && *buf.get_unchecked(i + 3) == HttpChar::LineFeed
                    {
                        return Some(i + 4);
                    }
                    i += 1;
                }

                None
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
        __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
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
    macro_rules! simd_mask {
        ($chunk:expr, $vec:expr) => {
            _mm_movemask_epi8(_mm_cmpeq_epi8($chunk, $vec)) as u32
        };
    }

    impl_bitmask_byte_search!();
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::{vceqq_u8, vdupq_n_u8, vld1q_u8, vmaxvq_u8};

    use crate::ascii::HttpChar;

    /// Safety: NEON is guaranteed on all aarch64 processors.
    /// All loads stay within `buf[i..i+16]` where `i + 16 <= buf.len()`.
    #[inline]
    pub(super) fn find_byte(buf: &[u8], needle: u8) -> Option<usize> {
        let len = buf.len();
        unsafe {
            let nv = vdupq_n_u8(needle);
            let mut i = 0;

            while i + 16 <= len {
                let chunk = vld1q_u8(buf.as_ptr().add(i));
                let cmp = vceqq_u8(chunk, nv);
                if vmaxvq_u8(cmp) != 0 {
                    for j in i..i + 16 {
                        if *buf.get_unchecked(j) == needle {
                            return Some(j);
                        }
                    }
                }
                i += 16;
            }

            while i < len {
                if *buf.get_unchecked(i) == needle {
                    return Some(i);
                }
                i += 1;
            }

            None
        }
    }

    /// Safety: NEON is guaranteed. `end = buf.len() - 1`.
    #[inline]
    pub(super) fn find_crlf(buf: &[u8], start: usize, end: usize) -> Option<usize> {
        let len = buf.len();
        unsafe {
            let cr = vdupq_n_u8(HttpChar::CarriageReturn.as_u8());
            let mut i = start;

            while i + 16 <= len {
                let chunk = vld1q_u8(buf.as_ptr().add(i));
                let cmp = vceqq_u8(chunk, cr);
                if vmaxvq_u8(cmp) != 0 {
                    for j in i..i + 16 {
                        if j < end
                            && *buf.get_unchecked(j) == HttpChar::CarriageReturn
                            && *buf.get_unchecked(j + 1) == HttpChar::LineFeed
                        {
                            return Some(j);
                        }
                    }
                }
                i += 16;
            }

            while i < end {
                if *buf.get_unchecked(i) == HttpChar::CarriageReturn
                    && *buf.get_unchecked(i + 1) == HttpChar::LineFeed
                {
                    return Some(i);
                }
                i += 1;
            }

            None
        }
    }

    /// Safety: NEON is guaranteed. `end = buf.len() - 3`.
    #[inline]
    pub(super) fn find_header_end(buf: &[u8], start: usize, end: usize) -> Option<usize> {
        let len = buf.len();
        unsafe {
            let cr = vdupq_n_u8(HttpChar::CarriageReturn.as_u8());
            let mut i = start;

            while i + 16 <= len {
                let chunk = vld1q_u8(buf.as_ptr().add(i));
                let cmp = vceqq_u8(chunk, cr);
                if vmaxvq_u8(cmp) != 0 {
                    for j in i..i + 16 {
                        if j < end
                            && *buf.get_unchecked(j) == HttpChar::CarriageReturn
                            && *buf.get_unchecked(j + 1) == HttpChar::LineFeed
                            && *buf.get_unchecked(j + 2) == HttpChar::CarriageReturn
                            && *buf.get_unchecked(j + 3) == HttpChar::LineFeed
                        {
                            return Some(j + 4);
                        }
                    }
                }
                i += 16;
            }

            while i < end {
                if *buf.get_unchecked(i) == HttpChar::CarriageReturn
                    && *buf.get_unchecked(i + 1) == HttpChar::LineFeed
                    && *buf.get_unchecked(i + 2) == HttpChar::CarriageReturn
                    && *buf.get_unchecked(i + 3) == HttpChar::LineFeed
                {
                    return Some(i + 4);
                }
                i += 1;
            }

            None
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::cast_sign_loss)]
mod wasm_simd {
    use std::arch::wasm32::{u8x16_bitmask, u8x16_eq, u8x16_splat, v128_load};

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
    macro_rules! simd_mask {
        ($chunk:expr, $vec:expr) => {
            u8x16_bitmask(u8x16_eq($chunk, $vec)) as u32
        };
    }

    impl_bitmask_byte_search!();
}

#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
mod scalar {
    use crate::ascii::HttpChar;

    #[inline]
    pub(super) fn find_byte(buf: &[u8], needle: u8) -> Option<usize> {
        buf.iter().position(|&b| b == needle)
    }

    #[inline]
    pub(super) fn find_crlf(buf: &[u8], start: usize, end: usize) -> Option<usize> {
        let mut i = start;
        while i < end {
            if buf[i] == HttpChar::CarriageReturn && buf[i + 1] == HttpChar::LineFeed {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    #[inline]
    pub(super) fn find_header_end(buf: &[u8], start: usize, end: usize) -> Option<usize> {
        let mut i = start;
        while i < end {
            if buf[i] == HttpChar::CarriageReturn
                && buf[i + 1] == HttpChar::LineFeed
                && buf[i + 2] == HttpChar::CarriageReturn
                && buf[i + 3] == HttpChar::LineFeed
            {
                return Some(i + 4);
            }
            i += 1;
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/// Select the best implementation for the current target.
macro_rules! dispatch_find_byte {
    ($buf:expr, $needle:expr) => {{
        #[cfg(target_arch = "x86_64")]
        {
            sse2::find_byte($buf, $needle)
        }
        #[cfg(target_arch = "aarch64")]
        {
            neon::find_byte($buf, $needle)
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            wasm_simd::find_byte($buf, $needle)
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            scalar::find_byte($buf, $needle)
        }
    }};
}

macro_rules! dispatch_find_crlf {
    ($buf:expr, $start:expr, $end:expr) => {{
        #[cfg(target_arch = "x86_64")]
        {
            sse2::find_crlf($buf, $start, $end)
        }
        #[cfg(target_arch = "aarch64")]
        {
            neon::find_crlf($buf, $start, $end)
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            wasm_simd::find_crlf($buf, $start, $end)
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            scalar::find_crlf($buf, $start, $end)
        }
    }};
}

macro_rules! dispatch_find_header_end {
    ($buf:expr, $start:expr, $end:expr) => {{
        #[cfg(target_arch = "x86_64")]
        {
            sse2::find_header_end($buf, $start, $end)
        }
        #[cfg(target_arch = "aarch64")]
        {
            neon::find_header_end($buf, $start, $end)
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            wasm_simd::find_header_end($buf, $start, $end)
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            scalar::find_header_end($buf, $start, $end)
        }
    }};
}

impl ByteSearch for [u8] {
    #[inline]
    fn find_byte(&self, needle: u8) -> Option<usize> {
        dispatch_find_byte!(self, needle)
    }

    #[inline]
    fn find_crlf(&self, start: usize) -> Option<usize> {
        let len = self.len();
        if len < 2 {
            return None;
        }
        dispatch_find_crlf!(self, start, len - 1)
    }

    #[inline]
    fn find_header_end(&self, start: usize) -> Option<usize> {
        let len = self.len();
        if len < 4 {
            return None;
        }
        dispatch_find_header_end!(self, start, len - 3)
    }
}
