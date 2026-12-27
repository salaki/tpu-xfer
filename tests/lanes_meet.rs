//! Features that are each tested alone, used together: deferred sums and transforms over reads of
//! pending grants over tcp, strided descriptors under both, and a gRPC object as the source of a
//! transform and of a deferred read. Each test fails if one feature breaks what another needs.

use std::sync::Arc;
use std::time::Duration;

use tpu_xfer::object::grpc::fake::FakeKv;
use tpu_xfer::object::RANGE_BYTES;
use tpu_xfer::transform::{Transform, TransformError, Zstd};
use tpu_xfer::{
    Agent, AgentConfig, Desc, DescList, Error, ExposeOpts, Grant, LandedSum, Peer, Region, Report,
    ReqOpts, Side, Sum, Verify,
};

const T: Duration = Duration::from_secs(60);

fn pattern(n: usize, seed: u64) -> Vec<u8> {
    let mut rng = fastrand::Rng::with_seed(seed);
    (0..n).map(|_| rng.u8(..)).collect()
}

fn crc(bytes: &[u8]) -> Sum {
    Sum::Crc32c(crc32c::crc32c(bytes))
}

fn agent(name: &str, window: Option<u64>) -> Agent {
    let cfg = AgentConfig {
        listen: Some("127.0.0.1:0".into()),
        threads_per_node: 2,
        tcp_window_bytes: window,
        ..AgentConfig::default()
    };
    Agent::new(name, cfg).unwrap()
}

/// `at`, as `of` knows it if `at` were an agent of another process, which `of` reads over tcp.
fn over_tcp(of: &Agent, at: &Agent) -> Peer {
    let mut meta: serde_json::Value = serde_json::from_slice(&at.local_meta()).unwrap();
    meta["process"] = (meta["process"].as_u64().unwrap() ^ 1).into();
    of.load_remote(&serde_json::to_vec(&meta).unwrap()).unwrap()
}

/// The bytes of a host region, which no request writes meanwhile.
fn bytes_of(region: &Region) -> Vec<u8> {
    // SAFETY: no request is in flight on the region when a test reads it.
    unsafe { region.lend(0, region.len()) }.unwrap().to_vec()
}

fn pending() -> ExposeOpts {
    let mut opts = ExposeOpts::read(T);
    opts.pending = true;
    opts
}

fn opts(verify: Verify) -> ReqOpts {
    let mut opts = ReqOpts::new(T);
    opts.verify = verify;
    opts
}

/// A request of `src` into `dst`, which must end within `T`.
async fn run(a: &Agent, src: Side, dst: DescList, opts: ReqOpts) -> Result<Report, Error> {
    let posted = a.request(src, Side::Local(dst), opts)?.post()?;
    tokio::time::timeout(T, posted.done())
        .await
        .expect("the request ends")
}

/// Descriptors of `region` cut at `k` bytes from its start, as many as `want` has bytes, each
/// with the CRC-32C of its bytes of `want` if `crcs`.
fn cut(region: &Region, want: &[u8], k: usize, crcs: bool) -> DescList {
    let descs = want.chunks(k).enumerate().map(|(i, part)| Desc {
        sum: crcs.then(|| crc(part)),
        ..region.desc((i * k) as u64, part.len() as u64)
    });
    DescList(descs.collect())
}

/// A read over tcp of `grant` of `src` into `into`, posted at once, while the `n` descriptors of
/// the grant are armed one at a time, the last first, with `sums` of them if given.
async fn read_armed_in_reverse(
    (src, dst): (&Agent, &Agent),
    grant: &Grant,
    n: usize,
    sums: Option<&[Sum]>,
    into: DescList,
    opts: ReqOpts,
) -> Result<Report, Error> {
    let side = Side::Remote(over_tcp(dst, src), grant.clone());
    let posted = dst.request(side, Side::Local(into), opts)?.post()?;
    // The read is waiting for every arm before the first is made.
    tokio::time::sleep(Duration::from_millis(200)).await;
    for d in (0..n).rev() {
        match sums {
            Some(sums) => src.landed_summed(grant, &[(d, sums[d])]).unwrap(),
            None => src.landed(grant, &[d]).unwrap(),
        }
    }
    tokio::time::timeout(T, posted.done())
        .await
        .expect("the request ends")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deferred_read_over_tcp_of_arms_made_last_first_reports_a_sum_for_each_destination_descriptor_in_order(
) {
    const K: usize = 4096;
    let n = 24;
    let want = pattern(n * K, 1);
    // Destination descriptors of the arms' bytes, and of one and a half arms.
    for dst_k in [K, K * 3 / 2] {
        let (src, dst) = (agent("src", None), agent("dst", Some(2 * K as u64)));
        let from = src.register_vec(want.clone());
        let grant = src.expose(&cut(&from, &want, K, false), pending());
        let grant = grant.unwrap();
        // One arm is made with a sum that its bytes do not have.
        let mut sums: Vec<Sum> = want.chunks(K).map(crc).collect();
        sums[5] = Sum::Crc32c(7);
        let into = dst.register_vec(vec![0; n * K]);
        let to = cut(&into, &want, dst_k, false);
        let both = (&src, &dst);
        let read = read_armed_in_reverse(both, &grant, n, Some(&sums), to, opts(Verify::Deferred));
        let report = read.await.unwrap();
        assert!(
            bytes_of(&into) == want,
            "destination descriptors of {dst_k}"
        );
        // A descriptor of exactly one arm's bytes expects the sum the arm was made with.
        let wanted: Vec<LandedSum> = (want.chunks(dst_k).map(crc).enumerate())
            .map(|(desc, got)| LandedSum {
                desc,
                got,
                expected: (dst_k == K).then(|| sums[desc]),
            })
            .collect();
        assert_eq!(report.sums, wanted, "destination descriptors of {dst_k}");
        // The wrong sum is reported, not failed.
        let bad = if dst_k == K { vec![wanted[5]] } else { vec![] };
        assert_eq!(report.mismatches(), bad);
    }
}

/// `data` cut in chunks of `k` bytes, each compressed, laid end to end: the bytes, and each
/// compressed chunk's offset and length in them.
fn compressed(data: &[u8], k: usize) -> (Vec<u8>, Vec<(u64, u64)>) {
    let (mut blob, mut parts) = (Vec::new(), Vec::new());
    for c in data.chunks(k) {
        let packed = zstd::bulk::compress(c, 3).unwrap();
        parts.push((blob.len() as u64, packed.len() as u64));
        blob.extend(packed);
    }
    (blob, parts)
}

/// `n * k` bytes that compress well.
fn compressible(n: usize, k: usize) -> Vec<u8> {
    let mut rng = fastrand::Rng::with_seed(3);
    (0..n * k)
        .map(|i| if i % 64 < 40 { 0 } else { rng.u8(..) })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_transform_reads_frames_over_tcp_whose_arms_are_made_last_first_and_defers_their_sums() {
    // More frames than the slots of the scratch ring that holds their bytes.
    let (n, k) = (40, 16 << 10);
    let words = compressible(n, k);
    let (blob, parts) = compressed(&words, k);
    for verify in [Verify::Sums, Verify::Deferred] {
        let (src, dst) = (agent("src", None), agent("dst", Some(1 << 14)));
        let from = src.register_vec(blob.clone());
        let frames = parts.iter().map(|&(at, len)| Desc {
            sum: Some(crc(&blob[at as usize..(at + len) as usize])),
            ..from.desc(at, len)
        });
        let grant = src.expose(&DescList(frames.collect()), pending()).unwrap();
        let into = dst.register_vec(vec![0; n * k]);
        let mut o = opts(verify);
        o.transform = Some(Arc::new(Zstd));
        let to = cut(&into, &words, k, false);
        let both = (&src, &dst);
        let report = read_armed_in_reverse(both, &grant, n, None, to, o)
            .await
            .unwrap();
        assert!(bytes_of(&into) == words, "{verify:?}");
        assert_eq!(report.bytes, (n * k) as u64);
        let wanted: Vec<LandedSum> = (words.chunks(k).map(crc).enumerate())
            .map(|(desc, got)| LandedSum {
                desc,
                got,
                expected: None,
            })
            .collect();
        let sums = if verify == Verify::Deferred {
            wanted
        } else {
            vec![]
        };
        assert_eq!(report.sums, sums, "{verify:?}");
    }
}

/// The region `want`, and a grant of its 48 blocks of 4 KiB at a stride of 8 KiB, all pending.
/// The grant ends when the region is dropped.
fn strided_grant(src: &Agent, want: &[u8]) -> (Region, Grant) {
    let from = src.register_vec(want.to_vec());
    let entry = from.desc_strided(0, 4096, 8192, 48);
    let grant = src.expose(&DescList(vec![entry]), pending()).unwrap();
    (from, grant)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_blocks_of_a_strided_pending_grant_are_pulled_over_tcp_as_each_is_armed_last_first() {
    let want = pattern(48 * 8192, 4);
    let block = |i: usize| &want[i * 8192..i * 8192 + 4096];
    for verify in [Verify::Sums, Verify::Deferred] {
        // A window of one block of the entry, and a strided destination of two blocks of the
        // source's to each of its blocks.
        let (src, dst) = (agent("src", None), agent("dst", Some(4096)));
        let (_from, grant) = strided_grant(&src, &want);
        assert_eq!(grant.bytes(), 48 * 4096);
        let into = dst.register_vec(vec![0xee; 24 * 12288]);
        let to = DescList(vec![into.desc_strided(100, 8192, 12288, 24)]);
        let both = (&src, &dst);
        let report = read_armed_in_reverse(both, &grant, 48, None, to, opts(verify))
            .await
            .unwrap();
        assert_eq!(report.bytes, 48 * 4096);
        let got = bytes_of(&into);
        let mut left = vec![0xee; 24 * 12288];
        for i in 0..24 {
            let at = 100 + i * 12288;
            left[at..at + 4096].copy_from_slice(block(2 * i));
            left[at + 4096..at + 8192].copy_from_slice(block(2 * i + 1));
        }
        assert!(
            got == left,
            "{verify:?}: the blocks land, the gaps are left"
        );
        // A sum is of a block of the destination: of each of its 24, in order.
        let landed = (0..24).map(|i| crc(&left[100 + i * 12288..][..8192]));
        let wanted: Vec<LandedSum> = (landed.enumerate())
            .map(|(desc, got)| LandedSum {
                desc,
                got,
                expected: None,
            })
            .collect();
        let sums = if verify == Verify::Deferred {
            wanted
        } else {
            vec![]
        };
        assert_eq!(report.sums, sums, "{verify:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deferred_move_into_blocks_reports_a_sum_for_each_block_whether_blocks_follow_on_or_not()
{
    let a = agent("a", None);
    let want = pattern(60_000, 5);
    let from = a.register_vec(want.clone());
    // (source stride, destination stride) of 8 blocks of 1000 bytes: blocks that follow on from
    // each other on a side are one run of the move, blocks with gaps are one move each.
    for (s, d) in [
        (1000usize, 1500usize),
        (1500, 1000),
        (1000, 1000),
        (1500, 1500),
    ] {
        let into = a.register_vec(vec![0xee; 20_000]);
        let src = DescList(vec![from.desc_strided(10, 1000, s as u64, 8)]);
        let dst = DescList(vec![into.desc_strided(30, 1000, d as u64, 8)]);
        let report = run(&a, Side::Local(src), dst, opts(Verify::Deferred)).await;
        let report = report.unwrap();
        let (got, mut left) = (bytes_of(&into), vec![0xee; 20_000]);
        for i in 0..8 {
            let block = &want[10 + i * s..][..1000];
            left[30 + i * d..][..1000].copy_from_slice(block);
        }
        assert!(got == left, "strides {s} and {d}");
        let landed = (0..8).map(|i| crc(&left[30 + i * d..][..1000]));
        let wanted: Vec<LandedSum> = (landed.enumerate())
            .map(|(desc, got)| LandedSum {
                desc,
                got,
                expected: None,
            })
            .collect();
        assert_eq!(report.sums, wanted, "strides {s} and {d}");
    }
}

/// Each byte of a descriptor with `0x5a` xored into it.
#[derive(Debug)]
struct Xor;

impl Transform for Xor {
    fn apply(&self, _index: usize, input: &[u8], output: &mut [u8]) -> Result<(), TransformError> {
        assert_eq!(input.len(), output.len());
        output
            .iter_mut()
            .zip(input)
            .for_each(|(o, i)| *o = i ^ 0x5a);
        Ok(())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_transform_pairs_the_blocks_of_strided_descriptors_by_index_and_defers_their_sums() {
    let a = agent("a", None);
    let want = pattern(30_000, 6);
    let from = a.register_vec(want.clone());
    // 8 blocks of the source with gaps, then a plain descriptor with its CRC-32C: 9 pairs.
    let tail = &want[25_000..25_700];
    let last = Desc {
        sum: Some(crc(tail)),
        ..from.desc(25_000, 700)
    };
    let src = DescList(vec![from.desc_strided(10, 1000, 3000, 8), last]);
    let xored = |b: &[u8]| b.iter().map(|x| x ^ 0x5a).collect::<Vec<u8>>();
    let mut blocks: Vec<Vec<u8>> = (0..8)
        .map(|i| xored(&want[10 + i * 3000..][..1000]))
        .collect();
    blocks.push(xored(tail));
    for verify in [Verify::Sums, Verify::Deferred] {
        let into = a.register_vec(vec![0xee; 20_000]);
        let dst = DescList(vec![
            into.desc_strided(30, 1000, 1500, 8),
            into.desc(15_000, 700),
        ]);
        let mut o = opts(verify);
        o.transform = Some(Arc::new(Xor));
        let report = run(&a, Side::Local(src.clone()), dst, o).await.unwrap();
        let (got, mut left) = (bytes_of(&into), vec![0xee; 20_000]);
        for (i, b) in blocks[..8].iter().enumerate() {
            left[30 + i * 1500..][..1000].copy_from_slice(b);
        }
        left[15_000..15_700].copy_from_slice(&blocks[8]);
        assert!(got == left, "{verify:?}");
        let wanted: Vec<LandedSum> = (blocks.iter().map(|b| crc(b)).enumerate())
            .map(|(desc, got)| LandedSum {
                desc,
                got,
                expected: None,
            })
            .collect();
        let sums = if verify == Verify::Deferred {
            wanted
        } else {
            vec![]
        };
        assert_eq!(report.sums, sums, "{verify:?}");
    }
    // The plain descriptor is pair 8: a wrong sum on it is named so.
    let mut bad = src.clone();
    bad.0[1].sum = Some(Sum::Crc32c(0));
    let into = a.register_vec(vec![0; 20_000]);
    let dst = DescList(vec![
        into.desc_strided(30, 1000, 1500, 8),
        into.desc(15_000, 700),
    ]);
    let mut o = opts(Verify::Sums);
    o.transform = Some(Arc::new(Xor));
    match run(&a, Side::Local(bad), dst, o).await {
        Err(Error::Integrity { desc: 8, .. }) => {}
        other => panic!("{other:?}"),
    }
}

/// The object of `fake` at `key`, put as `bytes`, registered with `a`.
async fn object(a: &Agent, fake: &FakeKv, key: &str, bytes: Vec<u8>) -> Region {
    fake.put(key, bytes);
    a.register_object(&fake.url(key, ""), None).await.unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_grpc_object_is_the_source_of_a_zstd_transform() {
    let fake = FakeKv::start().await;
    let a = agent("a", None);
    let (n, k) = (12, 1 << 20);
    let words = compressible(n, k);
    let (blob, parts) = compressed(&words, k);
    let held = object(&a, &fake, "w/frames", blob.clone()).await;
    let frames = |wrong: Option<usize>| {
        let descs = parts.iter().enumerate().map(|(i, &(at, len))| {
            let sum = crc(&blob[at as usize..(at + len) as usize]);
            Desc {
                sum: Some(if wrong == Some(i) {
                    Sum::Crc32c(1)
                } else {
                    sum
                }),
                ..held.desc(at, len)
            }
        });
        DescList(descs.collect())
    };
    for verify in [Verify::Sums, Verify::Deferred] {
        let into = a.register_vec(vec![0; n * k]);
        let mut o = opts(verify);
        o.transform = Some(Arc::new(Zstd));
        let to = cut(&into, &words, k, false);
        let report = run(&a, Side::Local(frames(None)), to, o).await.unwrap();
        assert!(bytes_of(&into) == words, "{verify:?}");
        assert_eq!(report.bytes, (n * k) as u64);
        assert_eq!(
            report.sums.len(),
            if verify == Verify::Deferred { n } else { 0 }
        );
    }
    // A frame whose sum the object's bytes do not have fails the request, named by its index.
    let into = a.register_vec(vec![0; n * k]);
    let mut o = opts(Verify::Sums);
    o.transform = Some(Arc::new(Zstd));
    let to = cut(&into, &words, k, false);
    match run(&a, Side::Local(frames(Some(7))), to, o).await {
        Err(Error::Integrity { desc: 7, .. }) => {}
        other => panic!("{other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deferred_read_of_a_grpc_object_reports_the_sums_of_descriptors_that_span_its_ranges() {
    let fake = FakeKv::start().await;
    // A window that no read of the object's would fit in, were it applied to the object's reads.
    let a = agent("a", Some(1024));
    let n = 2 * RANGE_BYTES as usize + 1234;
    let want = pattern(n, 8);
    let held = object(&a, &fake, "w/object", want.clone()).await;
    // The first descriptor's bytes are read in two ranges of the object, and its sum is theirs
    // joined; the second descriptor has a sum that its bytes do not have.
    let k = RANGE_BYTES as usize + (4 << 20);
    let into = a.register_vec(vec![0; n]);
    let mut to = cut(&into, &want, k, false);
    to.0[1].sum = Some(Sum::Crc32c(5));
    let src = DescList(vec![held.desc(0, n as u64)]);
    let report = run(&a, Side::Local(src), to, opts(Verify::Deferred)).await;
    let report = report.unwrap();
    assert!(bytes_of(&into) == want);
    let wanted: Vec<LandedSum> = (want.chunks(k).map(crc).enumerate())
        .map(|(desc, got)| LandedSum {
            desc,
            got,
            expected: (desc == 1).then_some(Sum::Crc32c(5)),
        })
        .collect();
    assert_eq!(report.sums, wanted);
    assert_eq!(report.mismatches(), vec![wanted[1]]);
    // The tcp window bounds pulls from a peer, not reads of an object: ranges of the object's
    // bytes were asked for that are far past it.
    let asked = fake.reads().into_iter().filter_map(|r| r.range);
    let longest = asked.map(|r| r.end - r.start).max().unwrap();
    assert!(longest >= 4 << 20, "{longest}");
}
