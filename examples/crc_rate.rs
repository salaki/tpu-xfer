//! This host's CRC-32C rates, by the library's `sums::crc32c_append` and by the `crc32c` crate's:
//! one thread's GB/s over a piece of the size a tcp stream sums at a time, in cache, and over the
//! chunks of a buffer far larger than the caches, from memory, one chunk after another; then the
//! GB/s of several threads at once, each summing the next chunk not taken, as a relay's root sums
//! the chunks it holds. Each kernel's sums of the chunks are compared with the other's.
//!
//!     cargo run --release --example crc_rate -- [--gib N] [--chunk_mib N] [--threads 1,2,4,8]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use tpu_xfer::sums;

const PIECE: usize = 256 << 10;

type Kernel = fn(u32, &[u8]) -> u32;

const KERNELS: [(&str, Kernel); 2] = [
    ("tpu_xfer::sums", sums::crc32c_append),
    ("crc32c crate", crc32c::crc32c_append),
];

fn flag(args: &[String], name: &str) -> Option<String> {
    let at = args.iter().position(|a| a == name)?;
    Some(args.get(at + 1).expect("a flag's value").clone())
}

/// `n` bytes of a fixed pseudo-random sequence.
fn filled(n: usize) -> Vec<u8> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut v = vec![0u8; n];
    for w in v.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        w.copy_from_slice(&x.to_le_bytes()[..w.len()]);
    }
    v
}

fn gbps(bytes: usize, s: f64) -> f64 {
    bytes as f64 / s / 1e9
}

/// The CRC-32Cs of `buf`'s chunks of `chunk` bytes, taken by `threads` threads at once, and the
/// seconds they took.
fn sums_by(kernel: Kernel, buf: &[u8], chunk: usize, threads: usize) -> (Vec<u32>, f64) {
    let chunks: Vec<&[u8]> = buf.chunks(chunk).collect();
    let next = AtomicUsize::new(0);
    let t0 = Instant::now();
    let mut got: Vec<(usize, u32)> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(c) = chunks.get(i) else { return mine };
                        mine.push((i, kernel(0, c)));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect()
    });
    let s = t0.elapsed().as_secs_f64();
    got.sort();
    (got.into_iter().map(|(_, c)| c).collect(), s)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let gib: usize = flag(&args, "--gib").map_or(4, |v| v.parse().unwrap());
    let chunk = flag(&args, "--chunk_mib").map_or(128, |v| v.parse::<usize>().unwrap()) << 20;
    let threads: Vec<usize> = flag(&args, "--threads")
        .unwrap_or("1,2,4,8".into())
        .split(',')
        .map(|t| t.parse().unwrap())
        .collect();
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let model = (cpuinfo.lines())
        .find_map(|l| {
            l.strip_prefix("model name")
                .map(|m| m.trim_start_matches([' ', '\t', ':']))
        })
        .unwrap_or("unknown");
    let cpus = std::thread::available_parallelism().map_or(0, |n| n.get());
    #[cfg(target_arch = "x86_64")]
    let features = format!(
        "sse4.2 {}, pclmulqdq {}, avx512f {}, vpclmulqdq {}",
        is_x86_feature_detected!("sse4.2"),
        is_x86_feature_detected!("pclmulqdq"),
        is_x86_feature_detected!("avx512f"),
        is_x86_feature_detected!("vpclmulqdq"),
    );
    #[cfg(not(target_arch = "x86_64"))]
    let features = String::new();
    println!("CRC_RATE cpu {model}; {cpus} CPUs; {features}");

    let piece = filled(PIECE);
    for (name, kernel) in KERNELS {
        let reps = (4usize << 30) / PIECE;
        let t0 = Instant::now();
        let mut c = 0;
        for _ in 0..reps {
            c = kernel(c, &piece);
        }
        let s = t0.elapsed().as_secs_f64();
        let rate = gbps(reps * PIECE, s);
        println!(
            "CRC_RATE hot {name}: 1 thread, {PIECE} B piece in cache, {rate:.2} GB/s ({c:08x})"
        );
    }

    let t0 = Instant::now();
    let buf = filled(gib << 30);
    println!(
        "CRC_RATE buffer {gib} GiB in chunks of {} MiB, filled in {:.1} s",
        chunk >> 20,
        t0.elapsed().as_secs_f64()
    );
    let mut want: Option<Vec<u32>> = None;
    for &t in &threads {
        for (name, kernel) in KERNELS {
            let (crcs, s) = sums_by(kernel, &buf, chunk, t);
            let rate = gbps(buf.len(), s);
            let each = rate / t as f64;
            println!("CRC_RATE cold {name}: {t} threads, {rate:.2} GB/s, {each:.2} GB/s a thread");
            match &want {
                Some(w) => assert_eq!(&crcs, w, "{name} sums the chunks otherwise"),
                None => want = Some(crcs),
            }
        }
    }
}
