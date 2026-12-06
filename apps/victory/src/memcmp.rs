//! `memcmp` of our own, in place of the C runtime's, for every comparison of
//! bytes in this program (slices compared with `==` among them).
//!
//! Under Wine the C runtime's `memcmp` compares eight bytes at a step (its
//! `ucrtbase.dll`), where Windows' compares 32: the threads that compare host
//! copies of title memory with what the title wrote spent 6.7 % of the
//! process's processor time in that loop (RTX 5060 prologue, run prof3).
//! Defined here, in the executable, the linker takes it before the import
//! library's; other modules keep their own. Short comparisons (< 256 bytes)
//! run on the inlined SSE2 path (64 bytes per step) to avoid call overhead;
//! comparisons of 256 bytes or more use AVX2 (128 bytes per step, 4 × 32 bytes
//! via XOR/OR + `VPTEST`) where available.
//!
//! On Windows itself the C runtime's own (`vcruntime140.dll`, 32 bytes a
//! step with AVX2) is called instead, found once: what runs there is what
//! ran before this file. Ours is used under Wine, or if that one is not found.

#[cfg(all(windows, target_arch = "x86_64"))]
type Compare = unsafe extern "C" fn(*const core::ffi::c_void, *const core::ffi::c_void, usize) -> i32;

/// The `memcmp` to call: 0 not decided yet, 1 ours ([`sse2`]), 2 ours
/// ([`avx2`]), else the address of the C runtime's.
#[cfg(all(windows, target_arch = "x86_64"))]
static CHOSEN: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

#[cfg(all(windows, target_arch = "x86_64"))]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleA(name: *const u8) -> *mut core::ffi::c_void;
    fn LoadLibraryA(name: *const u8) -> *mut core::ffi::c_void;
    fn GetProcAddress(module: *mut core::ffi::c_void, name: *const u8) -> usize;
}

/// Under Wine (its ntdll exports `wine_get_version`) ours; on Windows the C
/// runtime's. Neither lookup compares bytes with this program's `memcmp`.
#[cfg(all(windows, target_arch = "x86_64"))]
#[cold]
fn choose() -> usize {
    // SAFETY: plain module and export lookups with NUL-terminated names.
    let runtime = unsafe {
        let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        if !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()) != 0 {
            0
        } else {
            let mut module = GetModuleHandleA(c"vcruntime140.dll".as_ptr().cast());
            if module.is_null() {
                module = LoadLibraryA(c"vcruntime140.dll".as_ptr().cast());
            }
            if module.is_null() { 0 } else { GetProcAddress(module, c"memcmp".as_ptr().cast()) }
        }
    };
    let chosen = if runtime > 2 {
        runtime
    } else if std::arch::is_x86_feature_detected!("avx2") {
        2
    } else {
        1
    };
    CHOSEN.store(chosen, core::sync::atomic::Ordering::Relaxed);
    chosen
}

/// Minimum comparison length (bytes) at which our Wine/fallback path enters
/// the non-inlineable [`avx2`] routine; shorter comparisons stay on the
/// inlined [`sse2`] path to avoid call overhead.
#[cfg(all(windows, target_arch = "x86_64"))]
const AVX2_MIN_LEN: usize = 256;

#[cfg(all(windows, target_arch = "x86_64"))]
#[inline(always)]
unsafe fn ours(a: *const core::ffi::c_void, b: *const core::ffi::c_void, n: usize, use_avx2: bool) -> i32 {
    if use_avx2 && n >= AVX2_MIN_LEN {
        // SAFETY: caller verified AVX2 support; `a`/`b`/`n` are as promised.
        return unsafe { avx2(a, b, n) };
    }
    // SAFETY: as the caller promised.
    unsafe { sse2(a, b, n) }
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcmp(a: *const core::ffi::c_void, b: *const core::ffi::c_void, n: usize) -> i32 {
    let chosen = match CHOSEN.load(core::sync::atomic::Ordering::Relaxed) {
        0 => choose(),
        c => c,
    };
    if chosen <= 2 {
        // SAFETY: `choose()` returns 2 only when AVX2 is supported; `a`/`b`/`n` are as the caller promised.
        return unsafe { ours(a, b, n, chosen == 2) };
    }
    // SAFETY: the C runtime's `memcmp`, with what the caller passed.
    unsafe { core::mem::transmute::<usize, Compare>(chosen)(a, b, n) }
}

/// Ours: 32 bytes a step (128 bytes unrolled) with AVX2.
#[cfg(all(windows, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn avx2(a: *const core::ffi::c_void, b: *const core::ffi::c_void, n: usize) -> i32 {
    let (a, b) = (a.cast::<u8>(), b.cast::<u8>());
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm256_cmpeq_epi8,
        _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256, _mm256_setzero_si256,
        _mm256_testz_si256, _mm256_xor_si256,
    };
    // SAFETY: the caller passes `n` readable bytes at `a` and at `b`, as for
    // the C function; unaligned loads read only inside them.
    unsafe {
        let zero = _mm256_setzero_si256();
        let mut i = 0usize;
        while i + 128 <= n {
            let d0 = _mm256_xor_si256(
                _mm256_loadu_si256(a.add(i).cast::<__m256i>()),
                _mm256_loadu_si256(b.add(i).cast::<__m256i>()),
            );
            let d1 = _mm256_xor_si256(
                _mm256_loadu_si256(a.add(i + 32).cast::<__m256i>()),
                _mm256_loadu_si256(b.add(i + 32).cast::<__m256i>()),
            );
            let d2 = _mm256_xor_si256(
                _mm256_loadu_si256(a.add(i + 64).cast::<__m256i>()),
                _mm256_loadu_si256(b.add(i + 64).cast::<__m256i>()),
            );
            let d3 = _mm256_xor_si256(
                _mm256_loadu_si256(a.add(i + 96).cast::<__m256i>()),
                _mm256_loadu_si256(b.add(i + 96).cast::<__m256i>()),
            );
            let any = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
            if _mm256_testz_si256(any, any) == 0 {
                for (k, d) in [(0usize, d0), (32, d1), (64, d2), (96, d3)] {
                    if _mm256_testz_si256(d, d) == 0 {
                        let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi8(d, zero)) as u32;
                        let pos = i + k + (!eq).trailing_zeros() as usize;
                        return i32::from(*a.add(pos)) - i32::from(*b.add(pos));
                    }
                }
            }
            i += 128;
        }
        while i + 32 <= n {
            let d = _mm256_xor_si256(
                _mm256_loadu_si256(a.add(i).cast::<__m256i>()),
                _mm256_loadu_si256(b.add(i).cast::<__m256i>()),
            );
            if _mm256_testz_si256(d, d) == 0 {
                let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi8(d, zero)) as u32;
                let pos = i + (!eq).trailing_zeros() as usize;
                return i32::from(*a.add(pos)) - i32::from(*b.add(pos));
            }
            i += 32;
        }
        if i + 16 <= n {
            let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(
                _mm_loadu_si128(a.add(i).cast::<__m128i>()),
                _mm_loadu_si128(b.add(i).cast::<__m128i>()),
            ));
            if mask != 0xFFFF {
                let pos = i + (!(mask as u32) & 0xFFFF).trailing_zeros() as usize;
                return i32::from(*a.add(pos)) - i32::from(*b.add(pos));
            }
            i += 16;
        }
        // The last bytes one at a time, read so that the compiler does not
        // make the loop a call of `memcmp` (this one).
        while i < n {
            let (x, y) = (core::ptr::read_volatile(a.add(i)), core::ptr::read_volatile(b.add(i)));
            if x != y {
                return i32::from(x) - i32::from(y);
            }
            i += 1;
        }
        0
    }
}

/// Ours: sixteen bytes a step with SSE2.
#[cfg(all(windows, target_arch = "x86_64"))]
#[inline(always)]
unsafe fn sse2(a: *const core::ffi::c_void, b: *const core::ffi::c_void, n: usize) -> i32 {
    let (a, b) = (a.cast::<u8>(), b.cast::<u8>());
    use core::arch::x86_64::{__m128i, _mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8};
    // SAFETY: the caller passes `n` readable bytes at `a` and at `b`, as for
    // the C function; unaligned loads read only inside them.
    unsafe {
        let mut i = 0usize;
        // The first differing byte of a 16-byte step whose mask is not full.
        let first = |at: usize, mask: i32| -> i32 {
            let k = at + (!(mask as u32) & 0xFFFF).trailing_zeros() as usize;
            i32::from(*a.add(k)) - i32::from(*b.add(k))
        };
        while i + 64 <= n {
            let eq = |k: usize| {
                _mm_cmpeq_epi8(
                    _mm_loadu_si128(a.add(i + k).cast::<__m128i>()),
                    _mm_loadu_si128(b.add(i + k).cast::<__m128i>()),
                )
            };
            let (e0, e1, e2, e3) = (eq(0), eq(16), eq(32), eq(48));
            let all = _mm_and_si128(_mm_and_si128(e0, e1), _mm_and_si128(e2, e3));
            if _mm_movemask_epi8(all) != 0xFFFF {
                for (k, e) in [(0, e0), (16, e1), (32, e2), (48, e3)] {
                    let mask = _mm_movemask_epi8(e);
                    if mask != 0xFFFF {
                        return first(i + k, mask);
                    }
                }
            }
            i += 64;
        }
        while i + 16 <= n {
            let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(
                _mm_loadu_si128(a.add(i).cast::<__m128i>()),
                _mm_loadu_si128(b.add(i).cast::<__m128i>()),
            ));
            if mask != 0xFFFF {
                return first(i, mask);
            }
            i += 16;
        }
        // The last bytes one at a time, read so that the compiler does not
        // make the loop a call of `memcmp` (this one).
        while i < n {
            let (x, y) = (core::ptr::read_volatile(a.add(i)), core::ptr::read_volatile(b.add(i)));
            if x != y {
                return i32::from(x) - i32::from(y);
            }
            i += 1;
        }
        0
    }
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    /// The sign the C function gives, by the first differing byte (unsigned).
    fn reference(a: &[u8], b: &[u8]) -> i32 {
        for (x, y) in a.iter().zip(b) {
            if x != y {
                return i32::from(*x) - i32::from(*y);
            }
        }
        0
    }

    #[test]
    fn agrees_with_a_byte_at_a_time_at_every_length_and_place() {
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        let base: Vec<u8> = (0..320u32).map(|i| (i * 37 % 251) as u8).collect();
        for len in 0..270 {
            for offset in 0..3 {
                let a = &base[offset..offset + len];
                // SAFETY: both slices hold `len` bytes.
                assert_eq!(unsafe { super::sse2(a.as_ptr().cast(), a.as_ptr().cast(), len) }, 0);
                // SAFETY: `has_avx2` verified above and both slices hold `len` bytes.
                assert_eq!(unsafe { super::ours(a.as_ptr().cast(), a.as_ptr().cast(), len, has_avx2) }, 0);
                if has_avx2 {
                    // SAFETY: AVX2 verified above and both slices hold `len` bytes.
                    assert_eq!(unsafe { super::avx2(a.as_ptr().cast(), a.as_ptr().cast(), len) }, 0);
                }
                for at in 0..len {
                    for delta in [1u8, 0x80, 0xFF] {
                        let mut b = a.to_vec();
                        b[at] = b[at].wrapping_add(delta);
                        let expect = reference(a, &b).signum();
                        // SAFETY: as above.
                        let got = unsafe { super::sse2(a.as_ptr().cast(), b.as_ptr().cast(), len) };
                        assert_eq!(got.signum(), expect, "sse2, len {len} at {at}");
                        // SAFETY: `has_avx2` verified above.
                        let got_ours = unsafe { super::ours(a.as_ptr().cast(), b.as_ptr().cast(), len, has_avx2) };
                        assert_eq!(got_ours.signum(), expect, "ours, len {len} at {at}");
                        if has_avx2 {
                            // SAFETY: AVX2 verified above.
                            let got_avx2 = unsafe { super::avx2(a.as_ptr().cast(), b.as_ptr().cast(), len) };
                            assert_eq!(got_avx2.signum(), expect, "avx2, len {len} at {at}");
                        }
                        // SAFETY: as above.
                        let chosen = unsafe { super::memcmp(a.as_ptr().cast(), b.as_ptr().cast(), len) };
                        assert_eq!(chosen.signum(), expect, "chosen, len {len} at {at}");
                    }
                }
            }
        }
    }
}
