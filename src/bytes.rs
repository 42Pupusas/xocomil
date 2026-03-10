//! SIMD-accelerated byte searching as an extension trait on `[u8]`.

use crate::ascii::HttpChar;

/// Extension trait providing fast byte-pattern searches on byte slices.
///
/// On x86-64 targets, searches use SSE2 intrinsics (guaranteed available
/// on all x86-64 processors). Other architectures get a scalar fallback.
pub trait ByteSearch {
    /// Find the first occurrence of `needle`.
    fn find_byte(&self, needle: u8) -> Option<usize>;

    /// Find the first `\r\n` at or after `start`.
    fn find_crlf(&self, start: usize) -> Option<usize>;

    /// Find the `\r\n\r\n` header terminator at or after `start`.
    fn find_header_end(&self, start: usize) -> Option<usize>;

}

impl ByteSearch for [u8] {
    #[inline]
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_ptr_alignment
    )]
    fn find_byte(&self, needle: u8) -> Option<usize> {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{
                __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
            };
            let len = self.len();
            // Safety: SSE2 is guaranteed on all x86-64 processors.
            // All loads stay within `self[i..i+16]` where `i + 16 <= len`.
            // `_mm_loadu_si128` performs an unaligned load, so the cast is safe.
            unsafe {
                let nv = _mm_set1_epi8(needle as i8);
                let mut i = 0;

                while i + 16 <= len {
                    let chunk = _mm_loadu_si128(self.as_ptr().add(i).cast::<__m128i>());
                    let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(chunk, nv)) as u32;
                    if mask != 0 {
                        return Some(i + mask.trailing_zeros() as usize);
                    }
                    i += 16;
                }

                // Scalar tail
                while i < len {
                    if *self.get_unchecked(i) == needle {
                        return Some(i);
                    }
                    i += 1;
                }

                None
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        {
            self.iter().position(|&b| b == needle)
        }
    }

    #[inline]
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_ptr_alignment
    )]
    fn find_crlf(&self, start: usize) -> Option<usize> {
        let len = self.len();
        if len < 2 {
            return None;
        }
        let end = len - 1;

        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{
                __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
            };
            // Safety: SSE2 is guaranteed on all x86-64 processors.
            // All loads stay within `self[i..i+16]` where `i + 16 <= len`.
            // `_mm_loadu_si128` performs an unaligned load, so the cast is safe.
            unsafe {
                let cr = _mm_set1_epi8(HttpChar::CarriageReturn.as_i8());
                let mut i = start;

                while i + 16 <= len {
                    let chunk = _mm_loadu_si128(self.as_ptr().add(i).cast::<__m128i>());
                    let mut mask = _mm_movemask_epi8(_mm_cmpeq_epi8(chunk, cr)) as u32;

                    while mask != 0 {
                        let bit = mask.trailing_zeros() as usize;
                        let pos = i + bit;
                        if pos < end && *self.get_unchecked(pos + 1) == HttpChar::LineFeed {
                            return Some(pos);
                        }
                        mask &= mask - 1;
                    }

                    i += 16;
                }

                // Scalar tail for remaining < 16 bytes.
                while i < end {
                    if *self.get_unchecked(i) == HttpChar::CarriageReturn && *self.get_unchecked(i + 1) == HttpChar::LineFeed {
                        return Some(i);
                    }
                    i += 1;
                }

                None
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut i = start;
            while i < end {
                if self[i] == HttpChar::CarriageReturn && self[i + 1] == HttpChar::LineFeed {
                    return Some(i);
                }
                i += 1;
            }
            None
        }
    }

    #[inline]
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_ptr_alignment
    )]
    fn find_header_end(&self, start: usize) -> Option<usize> {
        let len = self.len();
        if len < 4 {
            return None;
        }
        let end = len - 3;

        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{
                __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
            };
            // Safety: SSE2 is guaranteed on all x86-64 processors.
            // SIMD loads stay within `self[i..i+16]` where `i + 16 <= len`.
            // Scalar checks at `pos+1..pos+3` stay within bounds because `pos < end`
            // and `end = len - 3`.
            unsafe {
                let cr = _mm_set1_epi8(HttpChar::CarriageReturn.as_i8());
                let mut i = start;

                while i + 16 <= len {
                    let chunk = _mm_loadu_si128(self.as_ptr().add(i).cast::<__m128i>());
                    let mut mask = _mm_movemask_epi8(_mm_cmpeq_epi8(chunk, cr)) as u32;

                    while mask != 0 {
                        let bit = mask.trailing_zeros() as usize;
                        let pos = i + bit;
                        if pos < end
                            && *self.get_unchecked(pos + 1) == HttpChar::LineFeed
                            && *self.get_unchecked(pos + 2) == HttpChar::CarriageReturn
                            && *self.get_unchecked(pos + 3) == HttpChar::LineFeed
                        {
                            return Some(pos + 4);
                        }
                        mask &= mask - 1;
                    }

                    i += 16;
                }

                // Scalar tail
                while i < end {
                    if *self.get_unchecked(i) == HttpChar::CarriageReturn
                        && *self.get_unchecked(i + 1) == HttpChar::LineFeed
                        && *self.get_unchecked(i + 2) == HttpChar::CarriageReturn
                        && *self.get_unchecked(i + 3) == HttpChar::LineFeed
                    {
                        return Some(i + 4);
                    }
                    i += 1;
                }

                None
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut i = start;
            while i < end {
                if self[i] == HttpChar::CarriageReturn
                    && self[i + 1] == HttpChar::LineFeed
                    && self[i + 2] == HttpChar::CarriageReturn
                    && self[i + 3] == HttpChar::LineFeed
                {
                    return Some(i + 4);
                }
                i += 1;
            }
            None
        }
    }

}
