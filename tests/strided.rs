//! Strided descriptors, through the public API of the crate: an entry of `count` blocks of `len`
//! bytes at `offset + i * stride` of one region, on each side of a request within one process, as
//! a grant's source, and as the descriptors of a pending grant.

use std::time::Duration;

use tpu_xfer::{Agent, AgentConfig, Desc, DescList, Error, ExposeOpts, Region, ReqOpts, Side, Sum};

const T: Duration = Duration::from_secs(30);

fn agent(name: &str) -> Agent {
    let cfg = AgentConfig {
        threads_per_node: 2,
        ..AgentConfig::default()
    };
    Agent::new(name, cfg).unwrap()
}

fn pattern(n: usize, seed: u64) -> Vec<u8> {
    let mut rng = fastrand::Rng::with_seed(seed);
    (0..n).map(|_| rng.u8(1..)).collect()
}

/// The bytes of a host region, read while no request writes them.
fn bytes_of(region: &Region) -> Vec<u8> {
    // SAFETY: no request writes the region while the test reads it.
    unsafe { region.lend(0, region.len()) }.unwrap().to_vec()
}

/// The `(offset, len)` of each block of `d`, by plain arithmetic.
fn blocks_of(d: &Desc) -> Vec<(u64, u64)> {
    (0..d.count)
        .map(|i| (d.offset + i * d.stride, d.len))
        .collect()
}

/// `d`'s blocks as plain descriptors of `region`, made without [`Desc::blocks`].
fn plain(region: &Region, d: &Desc) -> DescList {
    DescList(
        blocks_of(d)
            .into_iter()
            .map(|(at, len)| region.desc(at, len))
            .collect(),
    )
}

async fn run(a: &Agent, src: DescList, dst: DescList) -> u64 {
    let req = a.request(Side::Local(src), Side::Local(dst), ReqOpts::new(T));
    req.unwrap().post().unwrap().done().await.unwrap().bytes
}

fn invalid(got: Result<impl std::fmt::Debug, Error>, needle: &str) {
    match got {
        Err(Error::Invalid(m)) if m.contains(needle) => {}
        other => panic!("wanted Invalid containing {needle:?}, got {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_strided_request_moves_the_bytes_of_the_plain_list_of_its_blocks() {
    let a = agent("a");
    let mut rng = fastrand::Rng::with_seed(1);
    for trial in 0..80 {
        let len = rng.u64(1..=300);
        let count = rng.u64(1..=40);
        // A stride of the block's length (adjacent blocks, one run), a multiple of it, or a gap.
        let stride = match rng.u8(0..3) {
            0 => len,
            1 => len * rng.u64(1..=4),
            _ => len + rng.u64(1..=97),
        };
        let at = rng.u64(0..=50);
        let src_len = at + (count - 1) * stride + len + rng.u64(0..=50);
        let src_bytes = pattern(src_len as usize, trial);
        let src = a.register_vec(src_bytes.clone());
        let from = src.desc_strided(at, len, stride, count);
        // The destination: contiguous, cut as the source is, or in blocks of k of the source's.
        let k = (1..=4u64).rev().find(|k| count.is_multiple_of(*k)).unwrap();
        let to = match rng.u8(0..3) {
            0 => (rng.u64(0..=20), count * len, count * len, 1),
            1 => (rng.u64(0..=20), len, len + rng.u64(0..=70), count),
            _ => (
                rng.u64(0..=20),
                k * len,
                k * len + rng.u64(0..=70),
                count / k,
            ),
        };
        let dst_len = to.0 + (to.3 - 1) * to.2 + to.1 + rng.u64(0..=20);
        let make = || a.register_vec(vec![0; dst_len as usize]);
        let (dst_a, dst_b) = (make(), make());
        let into = |r: &Region| r.desc_strided(to.0, to.1, to.2, to.3);
        let (into_a, into_b) = (into(&dst_a), into(&dst_b));
        let moved = run(&a, DescList(vec![from]), DescList(vec![into_a])).await;
        let flat = plain(&dst_b, &into_b);
        assert_eq!(moved, count * len, "trial {trial}");
        assert_eq!(run(&a, plain(&src, &from), flat).await, count * len);
        // The bytes of the source's blocks in order, cut into the destination's blocks.
        let stream: Vec<u8> = (blocks_of(&from).into_iter())
            .flat_map(|(o, l)| src_bytes[o as usize..(o + l) as usize].to_vec())
            .collect();
        let mut want = vec![0u8; dst_len as usize];
        let mut left = &stream[..];
        for (o, l) in blocks_of(&into_a) {
            let (now, rest) = left.split_at(l as usize);
            want[o as usize..(o + l) as usize].copy_from_slice(now);
            left = rest;
        }
        assert!(
            bytes_of(&dst_a) == want,
            "trial {trial}: {from:?} into {into_a:?}"
        );
        assert!(
            bytes_of(&dst_b) == want,
            "trial {trial}: the plain list of the same blocks"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_list_of_plain_and_strided_entries_moves_each_in_order() {
    let a = agent("a");
    let (one, two) = (pattern(10_000, 1), pattern(10_000, 2));
    let (r1, r2) = (a.register_vec(one.clone()), a.register_vec(two.clone()));
    let src = DescList(vec![
        r1.desc(100, 50),
        r2.desc_strided(10, 20, 300, 5),
        r1.desc_strided(0, 7, 7, 3),
    ]);
    assert_eq!(
        (src.nbytes(), src.nblocks(), src.0.len()),
        (50 + 100 + 21, 9, 3)
    );
    let dst = a.register_vec(vec![0; 400]);
    let into = DescList(vec![dst.desc_strided(0, 171, 200, 1)]);
    let moved = run(&a, src, into).await;
    assert_eq!(moved, 171);
    let mut want = one[100..150].to_vec();
    for i in 0..5 {
        want.extend(&two[10 + 300 * i..30 + 300 * i]);
    }
    want.extend(&one[0..21]);
    assert!(bytes_of(&dst)[..171] == want[..]);
    assert!(bytes_of(&dst)[171..].iter().all(|&b| b == 0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_strided_entry_is_one_descriptor_of_its_blocks_bytes() {
    let a = agent("a");
    let r = a.register_vec(vec![0; 1 << 20]);
    let d = r.desc_strided(8, 100, 4096, 200);
    assert_eq!((d.len, d.stride, d.count), (100, 4096, 200));
    assert_eq!(d.nbytes(), 20_000);
    let blocks: Vec<Desc> = d.blocks().collect();
    assert_eq!(blocks.len(), 200);
    assert_eq!(blocks[0], r.desc(8, 100));
    assert_eq!(blocks[199], r.desc(8 + 199 * 4096, 100));
    // One block is the plain descriptor, in the one form that has.
    assert_eq!(r.desc_strided(8, 100, 4096, 1), r.desc(8, 100));
    assert_eq!(r.desc(8, 100).nbytes(), 100);
    assert_eq!(
        r.desc(8, 100).blocks().collect::<Vec<_>>(),
        [r.desc(8, 100)]
    );
    // Adjacent blocks are one run's bytes.
    assert_eq!(r.desc_strided(0, 64, 64, 8).nbytes(), 512);
    assert_eq!(DescList::default().nbytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_entry_that_cannot_name_its_blocks_is_refused_before_any_block_is_made() {
    let a = agent("a");
    let r = a.register_vec(vec![0; 1 << 20]);
    let read = |d: Desc| a.expose(&DescList(vec![d]), ExposeOpts::read(T));
    let with = |f: &dyn Fn(&mut Desc)| {
        let mut d = r.desc_strided(0, 16, 64, 4);
        f(&mut d);
        d
    };
    read(r.desc_strided(0, 16, 64, 4)).unwrap();
    // Zero stride, and a stride under the length: blocks that overlap.
    invalid(read(with(&|d| d.stride = 0)), "overlap");
    invalid(read(with(&|d| d.stride = 15)), "overlap");
    read(with(&|d| d.stride = 16)).unwrap();
    invalid(read(with(&|d| d.count = 0)), "no blocks");
    invalid(read(with(&|d| d.len = 0)), "no bytes");
    // The last block ends past the region, however the arithmetic overflows.
    let end = 1 << 20;
    invalid(
        read(with(&|d| d.offset = end - 64 * 3 - 15)),
        "outside region",
    );
    read(with(&|d| d.offset = end - 64 * 3 - 16)).unwrap();
    invalid(
        read(with(&|d| d.count = 1_000_000_000_000_000_000)),
        "outside region",
    );
    invalid(read(with(&|d| d.count = u64::MAX)), "outside region");
    invalid(read(with(&|d| d.stride = u64::MAX)), "outside region");
    // Blocks have no sum of their own.
    invalid(read(with(&|d| d.sum = Some(Sum::Crc32c(1)))), "sum");
    // A plain descriptor still takes one.
    let plain = Desc {
        sum: Some(Sum::Crc32c(crc32c::crc32c(&[0; 16]))),
        ..r.desc(0, 16)
    };
    read(plain).unwrap();
    // The refusals are those of a destination too.
    let dst = DescList(vec![with(&|d| d.stride = 0)]);
    let src = r.descs();
    let got = a.request(Side::Local(src), Side::Local(dst), ReqOpts::new(T));
    invalid(got.map(|_| ()), "overlap");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_block_that_crosses_a_piece_of_pinned_memory_is_refused_and_one_within_a_piece_is_not() {
    let a = agent("a");
    let pool = a.alloc_pinned(16 << 20, 1 << 20, None, None).unwrap();
    let read = |d: Desc| a.expose(&DescList(vec![d]), ExposeOpts::read(T));
    // A block in each of the 16 pieces.
    read(pool.desc_strided(4096, 4096, 1 << 20, 16)).unwrap();
    // Each block ends where its piece does.
    read(pool.desc_strided((1 << 20) - 4096, 4096, 1 << 20, 3)).unwrap();
    // Blocks within pieces, several to a piece.
    read(pool.desc_strided(0, 1 << 16, 1 << 17, 128)).unwrap();
    // The first block of three is within its piece, the second crosses into the next.
    let d = pool.desc_strided(0, 4096, (1 << 20) - 1024, 3);
    invalid(read(d), "crosses");
    // A block longer than a piece crosses.
    invalid(
        read(pool.desc_strided(0, (1 << 20) + 1, 2 << 20, 2)),
        "crosses",
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_strided_list_is_granted_one_arm_to_a_block_that_a_reader_in_the_process_reads() {
    let (src, dst) = (agent("src"), agent("dst"));
    let want = pattern(1 << 16, 5);
    let from = src.register_vec(want.clone());
    let d = from.desc_strided(100, 1000, 3000, 20);
    let peer = dst.load_remote(&src.local_meta()).unwrap();
    // A whole read, into blocks cut otherwise.
    let grant = src.expose(&DescList(vec![d]), ExposeOpts::read(T)).unwrap();
    assert_eq!(grant.bytes(), 20_000);
    let to = dst.register_vec(vec![0; 25_000]);
    let into = DescList(vec![to.desc_strided(0, 2000, 2500, 10)]);
    let req = dst.request(
        Side::Remote(peer, grant),
        Side::Local(into),
        ReqOpts::new(T),
    );
    assert_eq!(
        req.unwrap().post().unwrap().done().await.unwrap().bytes,
        20_000
    );
    let got = bytes_of(&to);
    for i in 0..10 {
        let at = 2500 * i;
        let blocks = [100 + 6000 * i, 100 + 6000 * i + 3000];
        let stream: Vec<u8> = blocks
            .iter()
            .flat_map(|&o| want[o..o + 1000].to_vec())
            .collect();
        assert!(got[at..at + 2000] == stream[..], "block {i}");
    }
    // A pending grant is armed a block at a time: the blocks of the entry are its descriptors.
    let mut pending = ExposeOpts::read(T);
    pending.pending = true;
    let grant = src
        .expose(&DescList(vec![d, from.desc(0, 8)]), pending)
        .unwrap();
    invalid(src.landed(&grant, &[21]), "of a grant of 21");
    src.landed(&grant, &[20]).unwrap();
    let blocks: Vec<usize> = (0..20).collect();
    src.landed(&grant, &blocks).unwrap();
    // A strided region binds no one descriptor.
    let unbound = src
        .expose_pending(&[(1000, None)], ExposeOpts::read(T))
        .unwrap();
    let at = from.desc_strided(0, 1000, 2000, 2);
    invalid(src.land(&unbound, 0, &at), "strided");
    src.land(&unbound, 0, &from.desc(0, 1000)).unwrap();
}
