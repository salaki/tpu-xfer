//! Integrity sums. A device checksum of bytes taken as they are written, so that no pass over
//! them follows the write: the sum of their elements at their positions in the array that
//! `tpu_xfer_jax.checksum` computes on a device. And the CRC-32C of byte ranges
//! checked one by one, combined into their whole's.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::LazyLock;

// MurmurHash3's fmix32 constants, the per-axis position multipliers and the second lane's seed,
// as `tpu_xfer_jax` has them.
const FMIX_M1: u32 = 0x85EB_CA6B;
const FMIX_M2: u32 = 0xC2B2_AE35;
const AXIS: [u32; 7] = [
    0x243F_6A89,
    0x85A3_08D3,
    0x1319_8A2F,
    0x0370_7345,
    0xA409_3823,
    0x299F_31D1,
    0x082E_FA99,
];
const SEED1: u32 = 0x9E37_79B9;

/// The most axes an array whose sums are taken has.
pub const MAX_AXES: usize = AXIS.len();

fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(FMIX_M1);
    h ^= h >> 13;
    h = h.wrapping_mul(FMIX_M2);
    h ^ (h >> 16)
}

/// The device checksum's two lanes of `bytes`, elements of `itemsize` bytes along the array's
/// last axis, the first at index `first` (0-based, one per axis) of the array: summed with the
/// other parts' modulo 2^32, the array's checksum.
pub fn run_sum(bytes: &[u8], itemsize: usize, first: &[u64]) -> [u32; 2] {
    assert!(first.len() <= MAX_AXES, "{} axes", first.len());
    let last = first.len() - 1;
    // The position term before its mix: (index + 1) times the axis's multiplier, over the axes.
    let p = first.iter().zip(AXIS).fold(0u32, |p, (&i, m)| {
        p.wrapping_add((i as u32).wrapping_add(1).wrapping_mul(m))
    });
    // SAFETY: `BODY` runs only on a CPU with the features it was compiled for.
    unsafe { BODY(bytes, itemsize, p, AXIS[last]) }
}

/// CRC-32C's polynomial, bit-reflected: x^0 is the top bit.
const CRC32C_POLY: u32 = 0x82F6_3B78;

/// `a` times `b` modulo CRC-32C's polynomial, both bit-reflected.
fn mul_mod(a: u32, mut b: u32) -> u32 {
    let mut p = 0;
    let mut m = 1u32 << 31;
    while m != 0 {
        if a & m != 0 {
            p ^= b;
        }
        b = if b & 1 != 0 {
            (b >> 1) ^ CRC32C_POLY
        } else {
            b >> 1
        };
        m >>= 1;
    }
    p
}

/// x^(2^k) modulo CRC-32C's polynomial, bit-reflected, for every k a byte count's bit length
/// takes (a length of `n` bytes is x^(8n), k from 3 to 66).
static X2N: LazyLock<[u32; 67]> = LazyLock::new(|| {
    let mut t = [0u32; 67];
    // x^1.
    let mut p = 1u32 << 30;
    for e in &mut t {
        *e = p;
        p = mul_mod(p, p);
    }
    t
});

/// x^(8 `len`) modulo CRC-32C's polynomial, the shift of a CRC-32C past `len` bytes, and the
/// multiplications it took: one per set bit of `len`.
fn shift_of(len: usize) -> (u32, u64) {
    let (mut op, mut mults) = (1u32 << 31, 0);
    for k in (0..usize::BITS as usize).filter(|k| len >> k & 1 == 1) {
        op = mul_mod(X2N[k + 3], op);
        mults += 1;
    }
    (op, mults)
}

/// The CRC-32C of consecutive byte ranges, given each range's length and CRC-32C in order. Each
/// range costs one multiplication modulo the polynomial whatever its length; a range whose length
/// differs from the previous range's also costs the shift past its length, a multiplication per
/// set bit of the length.
pub fn crc32c_concat(parts: impl IntoIterator<Item = (usize, u32)>) -> u32 {
    concat_counted(parts).0
}

/// [`crc32c_concat`], and the multiplications modulo the polynomial it took.
fn concat_counted(parts: impl IntoIterator<Item = (usize, u32)>) -> (u32, u64) {
    let (mut crc, mut mults) = (0u32, 0u64);
    // The shift past the previous range's length, kept for the next range of that length.
    let mut shift: Option<(usize, u32)> = None;
    for (len, part) in parts {
        let op = match shift {
            Some((l, op)) if l == len => op,
            _ => {
                let (op, m) = shift_of(len);
                mults += m;
                shift = Some((len, op));
                op
            }
        };
        crc = mul_mod(op, crc) ^ part;
        mults += 1;
    }
    (crc, mults)
}

/// The CRC-32C of `bytes`.
pub fn crc32c(bytes: &[u8]) -> u32 {
    crc32c_append(0, bytes)
}

/// The CRC-32C of the bytes whose CRC-32C is `crc` followed by `bytes`.
pub fn crc32c_append(crc: u32, bytes: &[u8]) -> u32 {
    // SAFETY: `CRC` runs only on a CPU with the features it was compiled for.
    unsafe { CRC(crc, bytes) }
}

type Crc = unsafe fn(u32, &[u8]) -> u32;

/// The fastest CRC-32C this CPU runs, chosen once. The `crc32c` crate's x86_64 kernel calls the
/// CRC instruction through a function it cannot inline, one call a word.
static CRC: LazyLock<Crc> = LazyLock::new(|| {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("sse4.2") {
            return x86::crc32c_sse42;
        }
    }
    crc32c::crc32c_append
});

/// The bytes of each of the three runs [`x86::crc32c_sse42`] sums at once: long ones, then short
/// ones for what is left.
#[cfg(target_arch = "x86_64")]
const RUN_LONG: usize = 8192;
#[cfg(target_arch = "x86_64")]
const RUN_SHORT: usize = 256;

/// Multiplication by x^(8 `len`) modulo CRC-32C's polynomial, which moves a CRC-32C register past
/// `len` zero bytes, by table: one entry per byte of the register.
#[cfg(target_arch = "x86_64")]
struct Shift([[u32; 256]; 4]);

#[cfg(target_arch = "x86_64")]
impl Shift {
    fn new(len: usize) -> Shift {
        let op = shift_of(len).0;
        let mut t = [[0u32; 256]; 4];
        for (j, row) in t.iter_mut().enumerate() {
            for (b, e) in row.iter_mut().enumerate() {
                *e = mul_mod(op, (b as u32) << (8 * j));
            }
        }
        Shift(t)
    }

    fn apply(&self, r: u32) -> u32 {
        (0..4).fold(0, |p, j| p ^ self.0[j][(r >> (8 * j)) as u8 as usize])
    }
}

#[cfg(target_arch = "x86_64")]
static SHIFTS: LazyLock<[Shift; 2]> =
    LazyLock::new(|| [Shift::new(RUN_LONG), Shift::new(RUN_SHORT)]);

/// The time spent taking CRC-32Cs, summed over the threads that took them.
#[derive(Default)]
pub(crate) struct CrcTime(AtomicU64);

impl CrcTime {
    /// `crc()`, its time added.
    pub(crate) fn timed<T>(&self, crc: impl FnOnce() -> T) -> T {
        let t0 = std::time::Instant::now();
        let out = crc();
        let nanos = t0.elapsed().as_nanos() as u64;
        self.0.fetch_add(nanos, Ordering::Relaxed);
        out
    }

    pub(crate) fn seconds(&self) -> f64 {
        self.0.load(Ordering::Relaxed) as f64 / 1e9
    }
}

/// A body of [`run_sum`]: the lanes of `bytes`, elements of `itemsize` bytes, the first at
/// position term `p`, each next one `step` further.
type Body = unsafe fn(&[u8], usize, u32, u32) -> [u32; 2];

/// The fastest body this CPU runs, chosen once.
static BODY: LazyLock<Body> = LazyLock::new(|| {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return x86::run_sum_avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return x86::run_sum_avx2;
        }
    }
    run_sum_scalar
});

/// The reference body, one element at a time.
fn run_sum_scalar(bytes: &[u8], itemsize: usize, mut p: u32, step: u32) -> [u32; 2] {
    let mut lanes = [0u32; 2];
    let mut add = |w: u32| {
        let q = fmix32(p);
        lanes[0] = lanes[0].wrapping_add(fmix32(w ^ q));
        lanes[1] = lanes[1].wrapping_add(fmix32(w.wrapping_mul(SEED1) ^ q.rotate_left(16)));
        p = p.wrapping_add(step);
    };
    match itemsize {
        4 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .for_each(|&b| add(u32::from_le_bytes(b))),
        2 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .for_each(|&b| add(u32::from(u16::from_le_bytes(b)))),
        _ => bytes.iter().for_each(|&b| add(u32::from(b))),
    }
    lanes
}

/// [`run_sum_scalar`] on 16 (AVX-512) or 8 (AVX2) elements at once, lane `i` of a vector at
/// position term `p + i * step`, each vector `lanes * step` past the one before. The lanes' sums
/// are added at the end, in any order, since the sum is modulo 2^32; the elements left over after
/// the last whole vector go to the scalar body.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{run_sum_scalar, FMIX_M1, FMIX_M2, SEED1};

    /// # Safety
    /// The CPU has AVX-512F.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn run_sum_avx512(
        bytes: &[u8],
        itemsize: usize,
        p: u32,
        step: u32,
    ) -> [u32; 2] {
        const N: usize = 16;
        let fmix = |h: __m512i| {
            let h = _mm512_xor_si512(h, _mm512_srli_epi32::<16>(h));
            let h = _mm512_mullo_epi32(h, _mm512_set1_epi32(FMIX_M1 as i32));
            let h = _mm512_xor_si512(h, _mm512_srli_epi32::<13>(h));
            let h = _mm512_mullo_epi32(h, _mm512_set1_epi32(FMIX_M2 as i32));
            _mm512_xor_si512(h, _mm512_srli_epi32::<16>(h))
        };
        let n = bytes.len() / itemsize / N * N;
        let at = bytes.as_ptr();
        let lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let mut pos = _mm512_add_epi32(
            _mm512_set1_epi32(p as i32),
            _mm512_mullo_epi32(lane, _mm512_set1_epi32(step as i32)),
        );
        let stride = _mm512_set1_epi32(step.wrapping_mul(N as u32) as i32);
        let seed = _mm512_set1_epi32(SEED1 as i32);
        let (mut a, mut b) = (_mm512_setzero_si512(), _mm512_setzero_si512());
        for i in (0..n).step_by(N) {
            let w = match itemsize {
                4 => _mm512_loadu_si512(at.add(4 * i).cast()),
                2 => _mm512_cvtepu16_epi32(_mm256_loadu_si256(at.add(2 * i).cast())),
                _ => _mm512_cvtepu8_epi32(_mm_loadu_si128(at.add(i).cast())),
            };
            let q = fmix(pos);
            a = _mm512_add_epi32(a, fmix(_mm512_xor_si512(w, q)));
            let v = _mm512_xor_si512(_mm512_mullo_epi32(w, seed), _mm512_rol_epi32::<16>(q));
            b = _mm512_add_epi32(b, fmix(v));
            pos = _mm512_add_epi32(pos, stride);
        }
        let mut lanes = [[0u32; N]; 2];
        _mm512_storeu_si512(lanes[0].as_mut_ptr().cast(), a);
        _mm512_storeu_si512(lanes[1].as_mut_ptr().cast(), b);
        let rest = (n as u32).wrapping_mul(step);
        finish(
            &lanes,
            run_sum_scalar(&bytes[n * itemsize..], itemsize, p.wrapping_add(rest), step),
        )
    }

    /// # Safety
    /// The CPU has AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn run_sum_avx2(
        bytes: &[u8],
        itemsize: usize,
        p: u32,
        step: u32,
    ) -> [u32; 2] {
        const N: usize = 8;
        let fmix = |h: __m256i| {
            let h = _mm256_xor_si256(h, _mm256_srli_epi32::<16>(h));
            let h = _mm256_mullo_epi32(h, _mm256_set1_epi32(FMIX_M1 as i32));
            let h = _mm256_xor_si256(h, _mm256_srli_epi32::<13>(h));
            let h = _mm256_mullo_epi32(h, _mm256_set1_epi32(FMIX_M2 as i32));
            _mm256_xor_si256(h, _mm256_srli_epi32::<16>(h))
        };
        let n = bytes.len() / itemsize / N * N;
        let at = bytes.as_ptr();
        let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let mut pos = _mm256_add_epi32(
            _mm256_set1_epi32(p as i32),
            _mm256_mullo_epi32(lane, _mm256_set1_epi32(step as i32)),
        );
        let stride = _mm256_set1_epi32(step.wrapping_mul(N as u32) as i32);
        let seed = _mm256_set1_epi32(SEED1 as i32);
        let (mut a, mut b) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for i in (0..n).step_by(N) {
            let w = match itemsize {
                4 => _mm256_loadu_si256(at.add(4 * i).cast()),
                2 => _mm256_cvtepu16_epi32(_mm_loadu_si128(at.add(2 * i).cast())),
                _ => _mm256_cvtepu8_epi32(_mm_loadl_epi64(at.add(i).cast())),
            };
            let q = fmix(pos);
            a = _mm256_add_epi32(a, fmix(_mm256_xor_si256(w, q)));
            let r = _mm256_or_si256(_mm256_slli_epi32::<16>(q), _mm256_srli_epi32::<16>(q));
            let v = _mm256_xor_si256(_mm256_mullo_epi32(w, seed), r);
            b = _mm256_add_epi32(b, fmix(v));
            pos = _mm256_add_epi32(pos, stride);
        }
        let mut lanes = [[0u32; N]; 2];
        _mm256_storeu_si256(lanes[0].as_mut_ptr().cast(), a);
        _mm256_storeu_si256(lanes[1].as_mut_ptr().cast(), b);
        let rest = (n as u32).wrapping_mul(step);
        finish(
            &lanes,
            run_sum_scalar(&bytes[n * itemsize..], itemsize, p.wrapping_add(rest), step),
        )
    }

    /// The vector lanes' sums plus the scalar tail's.
    fn finish<const N: usize>(lanes: &[[u32; N]; 2], tail: [u32; 2]) -> [u32; 2] {
        let sum = |l: &[u32; N], t: u32| l.iter().fold(t, |s, &x| s.wrapping_add(x));
        [sum(&lanes[0], tail[0]), sum(&lanes[1], tail[1])]
    }

    /// [`super::crc32c_append`] with the CRC instruction, over three runs of 8-byte words at
    /// once: the instruction takes three cycles and issues one a cycle, so one register alone
    /// would wait on itself. The registers of a round's three runs join by [`super::Shift`],
    /// since a register moved past a run's bytes as zeros is the register of the run summed from
    /// it, less the run's own from zero.
    ///
    /// # Safety
    /// The CPU has SSE4.2.
    #[target_feature(enable = "sse4.2")]
    pub(super) unsafe fn crc32c_sse42(crc: u32, bytes: &[u8]) -> u32 {
        let (mut rest, tail) = bytes.as_chunks::<8>();
        let mut r = u64::from(!crc);
        for (run, shift) in [super::RUN_LONG, super::RUN_SHORT]
            .iter()
            .zip(&*super::SHIFTS)
        {
            let n = run / 8;
            let mut rounds = rest.chunks_exact(3 * n);
            for round in &mut rounds {
                let (a, bc) = round.split_at(n);
                let (b, c) = bc.split_at(n);
                let (mut rb, mut rc) = (0u64, 0u64);
                for ((wa, wb), wc) in a.iter().zip(b).zip(c) {
                    r = _mm_crc32_u64(r, u64::from_le_bytes(*wa));
                    rb = _mm_crc32_u64(rb, u64::from_le_bytes(*wb));
                    rc = _mm_crc32_u64(rc, u64::from_le_bytes(*wc));
                }
                let ab = shift.apply(r as u32) ^ rb as u32;
                r = u64::from(shift.apply(ab) ^ rc as u32);
            }
            rest = rounds.remainder();
        }
        for w in rest {
            r = _mm_crc32_u64(r, u64::from_le_bytes(*w));
        }
        let r = tail.iter().fold(r as u32, |r, &b| _mm_crc32_u8(r, b));
        !r
    }
}

/// A device checksum summed by several writers at once.
#[derive(Default)]
pub struct Lanes([AtomicU32; 2]);

impl Lanes {
    pub fn add(&self, s: [u32; 2]) {
        // Atomic adds wrap, as the device's uint32 sums do.
        self.0[0].fetch_add(s[0], Ordering::Relaxed);
        self.0[1].fetch_add(s[1], Ordering::Relaxed);
    }

    pub fn get(&self) -> [u32; 2] {
        [
            self.0[0].load(Ordering::Relaxed),
            self.0[1].load(Ordering::Relaxed),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The python tests compare these sums with `tpu_xfer_jax.checksum_host`'s.
    #[test]
    fn the_runs_of_an_array_sum_to_its_checksum_and_each_is_positioned() {
        let rows = [[1u8, 2, 3], [4, 5, 6]];
        let a = run_sum(&rows[0], 1, &[0, 0]);
        let b = run_sum(&rows[1], 1, &[1, 0]);
        let whole = [a[0].wrapping_add(b[0]), a[1].wrapping_add(b[1])];
        // The same bytes at another position sum differently.
        assert_ne!(run_sum(&rows[1], 1, &[0, 0]), b);
        assert_ne!(whole, [0, 0]);
        // A run split in two sums as the whole run.
        let first = run_sum(&rows[0][..1], 1, &[0, 0]);
        let rest = run_sum(&rows[0][1..], 1, &[0, 1]);
        assert_eq!(
            [
                first[0].wrapping_add(rest[0]),
                first[1].wrapping_add(rest[1])
            ],
            a
        );
    }

    /// The bodies this CPU runs, the scalar reference first.
    fn bodies() -> Vec<(&'static str, Body)> {
        let mut b: Vec<(&'static str, Body)> = vec![("scalar", run_sum_scalar)];
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                b.push(("avx2", x86::run_sum_avx2));
            }
            if is_x86_feature_detected!("avx512f") {
                b.push(("avx512", x86::run_sum_avx512));
            }
        }
        b
    }

    #[test]
    fn every_body_sums_as_the_scalar_one_at_any_length_alignment_and_position() {
        let bodies = bodies();
        let mut rng = fastrand::Rng::with_seed(36);
        let buf: Vec<u8> = (0..4096 + 64).map(|_| rng.u8(..)).collect();
        for _ in 0..2000 {
            let itemsize = [1, 2, 4][rng.usize(..3)];
            // Up to 70 elements: none, a partial vector, and several vectors plus a tail.
            let len = rng.usize(..=70) * itemsize + rng.usize(..itemsize);
            let at = rng.usize(..64);
            let bytes = &buf[at..at + len];
            let (p, step) = (rng.u32(..), rng.u32(..));
            let want = run_sum_scalar(bytes, itemsize, p, step);
            for (name, body) in &bodies[1..] {
                // SAFETY: each body is listed only on a CPU with its features.
                let got = unsafe { body(bytes, itemsize, p, step) };
                assert_eq!(
                    got, want,
                    "{name}: itemsize {itemsize}, {len} bytes at {at}"
                );
            }
        }
        // The chosen body, over a whole 4 KiB run of bf16.
        let first = [3, 5];
        let p = 4u32
            .wrapping_mul(AXIS[0])
            .wrapping_add(6u32.wrapping_mul(AXIS[1]));
        let want = run_sum_scalar(&buf[..4096], 2, p, AXIS[1]);
        assert_eq!(run_sum(&buf[..4096], 2, &first), want);
    }

    #[test]
    fn crc32c_is_the_crc32c_crates_at_any_length_alignment_and_start() {
        let mut rng = fastrand::Rng::with_seed(51);
        let data: Vec<u8> = (0..(1 << 17) + 64).map(|_| rng.u8(..)).collect();
        // Every length about the ends of the three-run rounds (3 x 256 and 3 x 8192 bytes) and
        // of their multiples, then random ones.
        let edges = [0, 768, 1536, 24576, 49152, 49152 + 768];
        let mut lens: Vec<usize> = (edges.iter())
            .flat_map(|&e: &usize| e.saturating_sub(9)..e + 10)
            .collect();
        lens.extend((0..3000).map(|k| rng.usize(..[64, 4096, 1 << 17][k % 3])));
        for len in lens {
            let (at, crc) = (rng.usize(..64), rng.u32(..));
            let bytes = &data[at..at + len];
            let want = crc32c::crc32c_append(crc, bytes);
            assert_eq!(crc32c_append(crc, bytes), want, "{len} bytes at {at}");
        }
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(&[]), 0);
    }

    #[test]
    fn joined_crcs_are_the_whole_ranges_crc_and_crc32c_combines_at_any_lengths() {
        let mut rng = fastrand::Rng::with_seed(50);
        let data: Vec<u8> = (0..1 << 20).map(|_| rng.u8(..)).collect();
        for round in 0..200 {
            // Up to thousands of ranges: of random lengths with 0 and 1 common, or of one
            // length but a shorter last.
            let n = [rng.usize(..4), rng.usize(..64), rng.usize(1000..4000)][round % 3];
            let mut lens: Vec<usize> = if round % 2 == 0 {
                (0..n)
                    .map(|_| [0, 1, rng.usize(..256)][rng.usize(..3)])
                    .collect()
            } else {
                let len = rng.usize(1..256);
                (0..n).map(|_| len).collect()
            };
            if let Some(last) = lens.last_mut().filter(|_| round % 2 == 1) {
                *last = rng.usize(..*last);
            }
            let at = rng.usize(..1 << 10);
            let whole = &data[at..at + lens.iter().sum::<usize>()];
            let mut parts = Vec::new();
            let mut from = 0;
            for &len in &lens {
                parts.push((len, crc32c::crc32c(&whole[from..from + len])));
                from += len;
            }
            let combined = (parts.iter()).fold(0, |a, &(l, c)| crc32c::crc32c_combine(a, c, l));
            assert_eq!(
                crc32c_concat(parts.clone()),
                crc32c::crc32c(whole),
                "{lens:?}"
            );
            assert_eq!(crc32c_concat(parts), combined, "{lens:?}");
        }
        // Ranges far longer than any buffer, against crc32c's own combine.
        for _ in 0..200 {
            let parts: Vec<(usize, u32)> = (0..rng.usize(1..8))
                .map(|_| (rng.usize(..1 << 50), rng.u32(..)))
                .collect();
            let combined = (parts.iter()).fold(0, |a, &(l, c)| crc32c::crc32c_combine(a, c, l));
            assert_eq!(crc32c_concat(parts.clone()), combined, "{parts:?}");
        }
        assert_eq!(crc32c_concat([]), crc32c::crc32c(&[]));
    }

    #[test]
    fn a_join_takes_one_multiplication_a_range_whatever_its_length() {
        // Ranges of one length but a shorter last: one multiplication each, plus one shift past
        // each of the two lengths of a multiplication a set bit of the length.
        for len in [1usize << 10, 1 << 20, (1 << 30) + 12345, (1 << 48) - 1] {
            let last = len / 3;
            let parts: Vec<(usize, u32)> = (0..2000)
                .map(|i| (if i == 1999 { last } else { len }, i))
                .collect();
            let (_, mults) = concat_counted(parts);
            let shifts = u64::from(len.count_ones() + last.count_ones());
            assert_eq!(mults, 2000 + shifts, "{len}");
            assert!(shifts <= 2 * u64::from(usize::BITS), "{len}");
        }
    }

    #[test]
    fn the_crcs_of_consecutive_ranges_combine_into_the_whole_ones() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7 % 256) as u8).collect();
        let parts = data.chunks(64).map(|p| (p.len(), crc32c::crc32c(p)));
        assert_eq!(crc32c_concat(parts), crc32c::crc32c(&data));
        assert_eq!(crc32c_concat([]), crc32c::crc32c(&[]));
    }
}
