//! Requests with `Verify::Deferred`: bytes land unchecked, and the report holds each destination
//! descriptor's landed sum for the caller to compare.

use super::test_util::*;
use super::*;

fn deferred() -> ReqOpts {
    let mut opts = ReqOpts::new(T);
    opts.verify = Verify::Deferred;
    opts
}

fn deferred_chunked(chunk: u64) -> ReqOpts {
    let mut opts = chunked(T, chunk);
    opts.verify = Verify::Deferred;
    opts
}

/// `descs` with the CRC-32C of the bytes of `want` at each, in place of their own sums.
fn summed_as(mut descs: DescList, want: &[u8]) -> DescList {
    for d in &mut descs.0 {
        d.sum = Some(crc(&want[d.offset as usize..(d.offset + d.len) as usize]));
    }
    descs
}

async fn run(req: Result<Req>) -> Result<Report> {
    req.unwrap().post().unwrap().done().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deferred_read_lands_its_bytes_and_reports_the_crc_each_descriptor_landed_with() {
    for tcp in [false, true] {
        let (src, dst) = (small("src"), small("dst"));
        let n = 5 * 4096 + 100;
        let want = pattern(n, 1);
        let from = src.register_vec(want.clone());
        let grant = src.expose(&cut(&from, 4096, true), ExposeOpts::read(T));
        let into = dst.register_vec(vec![0; n]);
        let read = Side::Remote(peer_of(&dst, &src, tcp), grant.unwrap());
        let req = dst.request(read, Side::Local(cut(&into, 4096, false)), deferred());
        let report = run(req).await.unwrap();
        assert!(bytes_of(&into) == want);
        let got: Vec<LandedSum> = report.sums.clone();
        let wanted: Vec<LandedSum> = (want.chunks(4096).enumerate())
            .map(|(desc, part)| LandedSum {
                desc,
                got: crc(part),
                expected: Some(crc(part)),
            })
            .collect();
        assert_eq!(got, wanted, "tcp: {tcp}");
        assert!(report.mismatches().is_empty());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_corrupt_source_is_reported_by_the_comparison_and_fails_a_default_request() {
    for tcp in [false, true] {
        let (src, dst) = (small("src"), small("dst"));
        let n = 4 * 4096;
        let want = pattern(n, 2);
        let mut corrupt = want.clone();
        corrupt[4096 + 5] ^= 1;
        // The descriptors carry the CRC-32Cs of the bytes the source should hold.
        let from = src.register_vec(corrupt.clone());
        let sums = summed_as(cut(&from, 4096, false), &want);
        let grant = src.expose(&sums, ExposeOpts::read(T)).unwrap();
        let peer = peer_of(&dst, &src, tcp);
        let into = dst.register_vec(vec![0; n]);
        let req = dst.request(
            Side::Remote(peer.clone(), grant),
            Side::Local(cut(&into, 4096, false)),
            deferred(),
        );
        let report = run(req).await.unwrap();
        assert!(bytes_of(&into) == corrupt, "the bytes land unchecked");
        let differs = LandedSum {
            desc: 1,
            got: crc(&corrupt[4096..8192]),
            expected: Some(crc(&want[4096..8192])),
        };
        assert_eq!(report.mismatches(), vec![differs], "tcp: {tcp}");
        // The default mode fails on the same descriptor.
        let grant = src.expose(&sums, ExposeOpts::read(T)).unwrap();
        let into = dst.register_vec(vec![0; n]);
        let read = Side::Remote(peer, grant);
        let req = dst.request(read, Side::Local(cut(&into, 4096, false)), ReqOpts::new(T));
        match run(req).await {
            Err(Error::Integrity { desc: 1, .. }) => {}
            other => panic!("{other:?}"),
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deferred_move_in_the_process_reports_a_sum_for_every_descriptor_and_the_expected_ones() {
    let a = small("a");
    let n = 6 * 4096;
    let want = pattern(n, 3);
    let from = a.register_vec(want.clone());
    // The source's sum of 8 KiB covers two destination descriptors: it is the expected sum of
    // neither. A destination descriptor's own sum is, wrong or right.
    let mut src = cut(&from, 8192, false);
    src.0[0].sum = Some(crc(&want[..8192]));
    src.0[2].sum = Some(crc(&want[2 * 8192..]));
    let into = a.register_vec(vec![0; n]);
    let mut dst = cut(&into, 4096, false);
    dst.0[1].sum = Some(crc(&want[4096..8192]));
    dst.0[3].sum = Some(Sum::Crc32c(7));
    let req = a.request(Side::Local(src.clone()), Side::Local(dst), deferred());
    let report = run(req).await.unwrap();
    assert!(bytes_of(&into) == want);
    let got = |i: usize| crc(&want[i * 4096..(i + 1) * 4096]);
    let expected = [None, Some(got(1)), None, Some(Sum::Crc32c(7)), None, None];
    let wanted: Vec<LandedSum> = (0..6)
        .map(|desc| LandedSum {
            desc,
            got: got(desc),
            expected: expected[desc],
        })
        .collect();
    assert_eq!(report.sums, wanted);
    let wrong = LandedSum {
        desc: 3,
        got: got(3),
        expected: Some(Sum::Crc32c(7)),
    };
    assert_eq!(report.mismatches(), vec![wrong]);
    // Where the two lists are cut alike, the source's sums are the expected ones.
    let into = a.register_vec(vec![0; n]);
    let dst = cut(&into, 8192, false);
    let report = run(a.request(Side::Local(src), Side::Local(dst), deferred())).await;
    let report = report.unwrap();
    let expected: Vec<Option<Sum>> = report.sums.iter().map(|s| s.expected).collect();
    assert_eq!(expected, [src_sum(&want, 0), None, src_sum(&want, 2)]);
}

fn src_sum(want: &[u8], i: usize) -> Option<Sum> {
    Some(crc(&want[i * 8192..(i + 1) * 8192]))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deferred_move_through_a_ring_cuts_chunks_across_descriptors_and_reports_each_crc() {
    let a = small("a");
    let dir = tempfile::tempdir().unwrap();
    let n = 16 * 4096;
    let want = pattern(n, 4);
    let path = dir.path().join("src.bin");
    std::fs::write(&path, &want).unwrap();
    let src = a.register_file(&path, n as u64, FileMode::default());
    let src = src.unwrap();
    let write = FileMode {
        write: true,
        ..FileMode::default()
    };
    let dst = a.register_file(&dir.path().join("dst.bin"), n as u64, write);
    let dst = dst.unwrap();
    let descs = |r: &Region| DescList((0..16).map(|i| r.desc(i * 4096, 4096)).collect());
    // Four chunks of four descriptors, each of two batches on the one backend.
    let req = a.request(
        Side::Local(descs(&src)),
        Side::Local(descs(&dst)),
        deferred_chunked(4 * 4096),
    );
    let report = run(req).await.unwrap();
    assert!(std::fs::read(dir.path().join("dst.bin")).unwrap() == want);
    let hops: Vec<(&str, u64)> = (report.hops.iter())
        .map(|h| (h.backend.as_str(), h.batches))
        .collect();
    assert_eq!(hops, [("disk", 8)]);
    let got: Vec<Sum> = report.sums.iter().map(|s| s.got).collect();
    let wanted: Vec<Sum> = want.chunks(4096).map(crc).collect();
    assert_eq!(got, wanted);
    assert!(report.sums.iter().all(|s| s.expected.is_none()));
    // With each destination descriptor's sum to check, a chunk holds one descriptor.
    let summed = summed_as(descs(&dst), &want);
    let req = a.request(
        Side::Local(descs(&src)),
        Side::Local(summed),
        chunked(T, 4 * 4096),
    );
    let report = run(req).await.unwrap();
    assert_eq!(report.hops[0].batches, 32);
    assert!(report.sums.is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn deferred_device_sums_are_taken_one_batch_of_moves_a_chunk_not_a_batch_a_descriptor() {
    let n = 16 * 4096;
    let (a, hbm, dev) = with_device("a", n);
    let want = pattern(n, 5);
    let from = a.register_vec(want.clone());
    // `count` descriptors of `len` bytes each, from the start of the source, and of the device
    // region: the device checksum of each, and each with its checksum, the `wrong`th other.
    let sums = |len: usize, count: usize| -> Vec<Sum> {
        (0..count)
            .map(|i| device_sum(&want[i * len..(i + 1) * len], (i * len) as u64))
            .collect()
    };
    let src =
        |len: usize, count: usize| DescList(cut(&from, len as u64, false).0[..count].to_vec());
    let dst = |len: usize, count: usize, wrong: Option<usize>| {
        let right = sums(len, count);
        let descs = (0..count).map(|i| {
            let sum = match wrong {
                Some(w) if w == i => Some(Sum::Device([1, 2])),
                Some(_) => Some(right[i]),
                None => None,
            };
            Desc {
                sum,
                ..hbm.desc((i * len) as u64, len as u64)
            }
        });
        DescList(descs.collect())
    };
    // 16 descriptors in 4 chunks: each chunk's second hop is one batch of 4 moves.
    let req = a.request(
        Side::Local(src(4096, 16)),
        Side::Local(dst(4096, 16, None)),
        deferred_chunked(4 * 4096),
    );
    let report = run(req).await.unwrap();
    assert!(device_bytes(&hbm) == want);
    assert_eq!(*dev.batches.lock().unwrap(), vec![4; 4]);
    let got: Vec<Sum> = report.sums.iter().map(|s| s.got).collect();
    assert_eq!(got, sums(4096, 16));
    // 8 descriptors of 6 KiB, two of which the chunks cut: a cut descriptor's sum is its parts'
    // summed.
    let req = a.request(
        Side::Local(src(6144, 8)),
        Side::Local(dst(6144, 8, None)),
        deferred_chunked(4 * 4096),
    );
    let report = run(req).await.unwrap();
    let got: Vec<Sum> = report.sums.iter().map(|s| s.got).collect();
    assert_eq!(got, sums(6144, 8));
    // A device sum that is not the one that landed is reported, and the request completes.
    let req = a.request(
        Side::Local(src(4096, 16)),
        Side::Local(dst(4096, 16, Some(5))),
        deferred_chunked(4 * 4096),
    );
    let report = run(req).await.unwrap();
    let differs = LandedSum {
        desc: 5,
        got: sums(4096, 16)[5],
        expected: Some(Sum::Device([1, 2])),
    };
    assert_eq!(report.mismatches(), vec![differs]);
    // With each descriptor's sum checked as it lands, a descriptor is a move of its own and four
    // of them share a slot: a batch of four moves a chunk, as with no sum checked.
    dev.batches.lock().unwrap().clear();
    let req = a.request(
        Side::Local(src(4096, 16)),
        Side::Local(dst(4096, 16, Some(99))),
        chunked(T, 4 * 4096),
    );
    run(req).await.unwrap();
    assert_eq!(*dev.batches.lock().unwrap(), vec![4; 4]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_blocks_of_a_strided_device_destination_have_one_deferred_sum_each_whether_or_not_they_follow_on(
) {
    let want = pattern(16 * 4096, 9);
    // Blocks that follow on from each other are one run, cut into chunks of four blocks whose
    // second hop is one batch of four moves; blocks with gaps are a run each, four to a slot.
    for (stride, batches) in [(4096, vec![4; 4]), (8192, vec![4; 4])] {
        let (a, hbm, dev) = with_device("a", 16 * 8192);
        let from = a.register_vec(want.clone());
        let to = DescList(vec![hbm.desc_strided(0, 4096, stride, 16)]);
        let req = a.request(
            Side::Local(from.descs()),
            Side::Local(to),
            deferred_chunked(4 * 4096),
        );
        let report = run(req).await.unwrap();
        let mut left = vec![0; 16 * 8192];
        for (i, block) in want.chunks(4096).enumerate() {
            left[i * stride as usize..][..4096].copy_from_slice(block);
        }
        assert!(device_bytes(&hbm) == left, "stride {stride}");
        assert_eq!(*dev.batches.lock().unwrap(), batches, "stride {stride}");
        let wanted: Vec<LandedSum> = (want.chunks(4096).enumerate())
            .map(|(desc, block)| LandedSum {
                desc,
                got: device_sum(block, desc as u64 * stride),
                expected: None,
            })
            .collect();
        assert_eq!(report.sums, wanted, "stride {stride}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deferred_request_the_agent_cannot_defer_is_refused() {
    let (src, dst) = (small("src"), small("dst"));
    let from = src.register_vec(pattern(4096, 6));
    let into = dst.register_vec(vec![0; 4096]);
    let peer = peer_of(&dst, &src, true);
    let read = src.expose(&from.descs(), ExposeOpts::read(T)).unwrap();
    let write = dst.expose(&into.descs(), ExposeOpts::write(T)).unwrap();
    let copies = Side::Copies(vec![vec![(peer.clone(), read.clone())]]);
    let a = dst.request(copies, Side::Local(into.descs()), deferred());
    let b = src.request(
        Side::Local(from.descs()),
        Side::Remote(peer_of(&src, &dst, true), write),
        deferred(),
    );
    for refused in [a.err(), b.err()] {
        assert!(matches!(&refused, Some(Error::Invalid(m)) if m.contains("deferred")));
    }
    // A sum of a kind that is not taken where the bytes land has nothing to be compared with.
    let (local, hbm, _dev) = with_device("local", 4096);
    let held = local.register_vec(pattern(4096, 7));
    let crcs = cut(&held, 4096, true);
    let r = local.request(Side::Local(crcs), Side::Local(hbm.descs()), deferred());
    assert!(matches!(r.err(), Some(Error::Invalid(m)) if m.contains("host memory")));
}

/// A read of a pending grant of 4 pieces, armed with each piece's CRC-32C but the third's, which
/// is wrong, into `dst`'s memory or file. Each piece lands whatever its arm's sum.
async fn read_of_armed_pieces(tcp: bool, file: bool) {
    let (src, dst) = (small("src"), small("dst"));
    let n = 4 * 4096;
    let want = pattern(n, 8);
    let from = src.register_vec(want.clone());
    let mut opts = ExposeOpts::read(T);
    opts.pending = true;
    let grant = src.expose(&cut(&from, 4096, false), opts).unwrap();
    let arms: Vec<Sum> = (want.chunks(4096).enumerate())
        .map(|(i, p)| if i == 2 { Sum::Crc32c(5) } else { crc(p) })
        .collect();
    let armed: Vec<(usize, Sum)> = arms.iter().copied().enumerate().collect();
    src.landed_summed(&grant, &armed).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dst.bin");
    let write = FileMode {
        write: true,
        ..FileMode::default()
    };
    let (into, descs) = if file {
        let into = dst.register_file(&path, n as u64, write).unwrap();
        let descs = DescList((0..4).map(|i| into.desc(i * 4096, 4096)).collect());
        (into, descs)
    } else {
        let into = dst.register_vec(vec![0; n]);
        let descs = cut(&into, 4096, false);
        (into, descs)
    };
    let read = Side::Remote(peer_of(&dst, &src, tcp), grant);
    let report = run(dst.request(read, Side::Local(descs), deferred_chunked(8192))).await;
    let report = report.unwrap();
    let landed = if file {
        std::fs::read(&path).unwrap()
    } else {
        bytes_of(&into)
    };
    assert!(landed == want, "tcp: {tcp}, file: {file}");
    let sums: Vec<LandedSum> = (want.chunks(4096).enumerate())
        .map(|(desc, p)| LandedSum {
            desc,
            got: crc(p),
            expected: Some(arms[desc]),
        })
        .collect();
    assert_eq!(report.sums, sums, "tcp: {tcp}, file: {file}");
    assert_eq!(report.mismatches(), vec![sums[2]]);
    if tcp {
        let reported: Vec<Option<Sum>> = arms.iter().copied().map(Some).collect();
        assert_eq!(report.armed_sums, reported);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deferred_read_of_armed_pieces_takes_each_arms_sum_as_the_expected_one() {
    for tcp in [false, true] {
        for file in [false, true] {
            read_of_armed_pieces(tcp, file).await;
        }
    }
}
