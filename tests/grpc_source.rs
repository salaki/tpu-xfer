//! The `grpc://` object source and the server of registered memory, against an in-process fake
//! server over loopback: reads that land exactly, generations, parts, faults, many servers, small
//! reads and lists, and the serve face read by the source.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use tpu_xfer::object::grpc::fake::{FakeKv, ReadFault, Seen};
use tpu_xfer::object::grpc::GrpcServer;
use tpu_xfer::object::{HttpOptions, Objects, GRPC_MAX_REQUESTS, RANGE_BYTES};
use tpu_xfer::{
    Agent, AgentConfig, Desc, DescList, Error, FileMode, Region, Report, ReqOpts, Side, Sum,
};

/// A request's deadline, and the bound of a wait that only a defect would pass.
const T: Duration = Duration::from_secs(60);
/// The bytes of a value part on the wire.
const PART: usize = 1 << 20;

fn pattern(n: usize, seed: u64) -> Vec<u8> {
    let mut rng = fastrand::Rng::with_seed(seed);
    (0..n).map(|_| rng.u8(..)).collect()
}

fn agent() -> Agent {
    let cfg = AgentConfig {
        threads_per_node: 1,
        ..AgentConfig::default()
    };
    Agent::new("a", cfg).unwrap()
}

/// The bytes of a host region, which no request writes meanwhile.
fn bytes_of(region: &Region) -> Vec<u8> {
    // SAFETY: no request is in flight on the region when a test reads it.
    unsafe { region.lend(0, region.len()) }.unwrap().to_vec()
}

/// `src` read into `dst`, descriptor lists of equal bytes, by a request that must end within `T`.
async fn read(a: &Agent, src: DescList, dst: DescList) -> Result<Report, Error> {
    let opts = ReqOpts::new(T);
    let posted = a
        .request(Side::Local(src), Side::Local(dst), opts)?
        .post()?;
    tokio::time::timeout(T, posted.done())
        .await
        .expect("the request ends")
}

/// `object`'s `bytes` bytes at `offset`, read whole into a new region of `a`.
async fn read_range(a: &Agent, object: &Region, offset: u64, bytes: u64) -> Result<Vec<u8>, Error> {
    let into = a.register_vec(vec![0; bytes as usize]);
    read(a, DescList(vec![object.desc(offset, bytes)]), into.descs()).await?;
    Ok(bytes_of(&into))
}

fn is_not_found(e: &Error) -> bool {
    matches!(e, Error::Io(io) if io.kind() == std::io::ErrorKind::NotFound)
}

/// The reads of `fake` that ask for bytes, not for a lookup's empty range.
fn byte_reads(fake: &FakeKv) -> Vec<Seen> {
    let reads = fake.reads();
    let asks = |r: &Seen| r.range.as_ref().is_some_and(|r| r.end != 0);
    reads.into_iter().filter(asks).collect()
}

/// The byte ranges of the reads of `fake` that ask for bytes.
fn ranged(fake: &FakeKv) -> Vec<(i64, i64)> {
    let ranges = byte_reads(fake).into_iter().filter_map(|r| r.range);
    ranges.map(|r| (r.start, r.end)).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ranged_reads_land_exactly_each_with_its_crc_32c() {
    let fake = FakeKv::start().await;
    // Three ranges of the backend's, the last short, each of several parts.
    let n = 2 * RANGE_BYTES as usize + 1234;
    let want = pattern(n, 1);
    let generation = fake.put("w/a", want.clone());
    let a = agent();
    let object = a.register_object(&fake.url("w/a", ""), None).await.unwrap();
    assert_eq!(object.len(), n as u64);
    let into = a.register_vec(vec![0; n]);
    let crc = |from: usize, to: usize| Sum::Crc32c(crc32c::crc32c(&want[from..to]));
    let cut = n / 2 + 7;
    let sum = |d: Desc, s: Sum| Desc { sum: Some(s), ..d };
    let src = DescList(vec![
        sum(object.desc(0, cut as u64), crc(0, cut)),
        sum(object.desc(cut as u64, (n - cut) as u64), crc(cut, n)),
    ]);
    let got = read(&a, src.clone(), into.descs()).await.unwrap();
    assert_eq!(got.bytes, n as u64);
    assert!(bytes_of(&into) == want);
    // The ranges asked for are of at most a range's bytes, in order cover the object once, and are
    // of the generation the lookup reported.
    let mut asked = ranged(&fake);
    asked.sort();
    assert!(
        asked
            .iter()
            .all(|&(s, e)| 0 < e - s && e - s <= RANGE_BYTES as i64),
        "{asked:?}"
    );
    assert_eq!(asked.first().unwrap().0, 0);
    assert_eq!(asked.last().unwrap().1, n as i64);
    assert!(asked.windows(2).all(|w| w[0].1 == w[1].0), "{asked:?}");
    assert!(byte_reads(&fake)
        .iter()
        .all(|r| r.generation_if_equal == generation));
    // A descriptor whose sum is not its bytes' fails the request.
    let mut bad = src;
    bad.0[1].sum = Some(Sum::Crc32c(0));
    let e = read(&a, bad, into.descs()).await.unwrap_err();
    assert!(matches!(e, Error::Integrity { desc: 1, .. }), "{e:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_read_of_a_range_inside_the_parts_of_a_value_lands_exactly() {
    let fake = FakeKv::start().await;
    // Three parts, the last of 77 bytes.
    let n = 2 * PART + 77;
    let want = pattern(n, 2);
    fake.put("w/b", want.clone());
    let a = agent();
    let object = a.register_object(&fake.url("w/b", ""), None).await.unwrap();
    // Within a part, across two, and the whole of the last part and no more.
    for (at, len) in [
        (5, 100),
        (PART - 3, 10),
        (PART + 5, PART),
        (2 * PART, 77),
        (0, n),
    ] {
        let got = read_range(&a, &object, at as u64, len as u64)
            .await
            .unwrap();
        assert!(got == want[at..at + len], "{at}+{len}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_read_of_a_replaced_key_fails_as_not_found_and_a_new_lookup_reads_the_new_value() {
    let fake = FakeKv::start().await;
    let (old, new) = (pattern(3000, 3), pattern(3000, 4));
    fake.put("w/c", old);
    let a = agent();
    let object = a.register_object(&fake.url("w/c", ""), None).await.unwrap();
    fake.put("w/c", new.clone());
    let e = read_range(&a, &object, 0, 3000).await.unwrap_err();
    assert!(is_not_found(&e), "{e:?}");
    let object = a.register_object(&fake.url("w/c", ""), None).await.unwrap();
    assert!(read_range(&a, &object, 0, 3000).await.unwrap() == new);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_missing_key_is_not_found_whether_it_is_looked_up_or_read() {
    let fake = FakeKv::start().await;
    fake.put("w/d", pattern(100, 5));
    let a = agent();
    let e = a
        .register_object(&fake.url("w/none", ""), None)
        .await
        .err()
        .unwrap();
    assert!(is_not_found(&e), "{e:?}");
    // Registered of a size, with no lookup, and read: the key is not there.
    let object = a
        .register_object(&fake.url("w/none", ""), Some(10))
        .await
        .unwrap();
    let e = read_range(&a, &object, 0, 10).await.unwrap_err();
    assert!(is_not_found(&e), "{e:?}");
    // A key looked up and then deleted.
    let object = a.register_object(&fake.url("w/d", ""), None).await.unwrap();
    let objects = Objects::open(
        &format!("grpc://{}", fake.addr),
        &HttpOptions::default(),
        Arc::default(),
    );
    assert!(objects.unwrap().delete("w/d").await.unwrap());
    let e = read_range(&a, &object, 0, 100).await.unwrap_err();
    assert!(is_not_found(&e), "{e:?}");
}

/// The request that reads `object` whole into a new region of `a`, and its end.
async fn read_whole(a: &Agent, object: &Region) -> Result<Vec<u8>, Error> {
    read_range(a, object, 0, object.len()).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_read_cut_after_a_part_resumes_at_its_next_byte_and_a_server_that_always_cuts_fails_it() {
    let fake = FakeKv::start().await;
    let n = 3 * PART + 5;
    let want = pattern(n, 6);
    let generation = fake.put("w/e", want.clone());
    let a = agent();
    // The first read of bytes is cut after its first part; the next ones are not.
    let cuts = AtomicUsize::new(0);
    fake.fault(move |_, seen| match seen.range {
        Some(ref r) if r.end != 0 && cuts.fetch_add(1, Ordering::SeqCst) == 0 => {
            ReadFault::CutAfter(1)
        }
        _ => ReadFault::None,
    });
    let object = a
        .register_object(&fake.url("w/e", "backoff_ms=1"), None)
        .await
        .unwrap();
    assert!(read_whole(&a, &object).await.unwrap() == want);
    // The second request was for the rest, at the generation the first named.
    assert_eq!(ranged(&fake), [(0, n as i64), (PART as i64, n as i64)]);
    assert!(byte_reads(&fake)
        .iter()
        .all(|r| r.generation_if_equal == generation));

    // Always cut: three attempts, then the request fails, as a failure of the backend.
    fake.fault(|_, seen| match seen.range {
        Some(ref r) if r.end != 0 => ReadFault::CutAfter(1),
        _ => ReadFault::None,
    });
    let before = ranged(&fake).len();
    let object = a
        .register_object(&fake.url("w/e", "attempts=3&backoff_ms=1"), None)
        .await
        .unwrap();
    let e = read_whole(&a, &object).await.unwrap_err();
    assert!(matches!(e, Error::Backend { .. }), "{e:?}");
    assert_eq!(ranged(&fake).len() - before, 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_that_never_answers_a_read_fails_it_by_the_timeout() {
    let fake = FakeKv::start().await;
    fake.put("w/f", pattern(1000, 7));
    let a = agent();
    let url = fake.url("w/f", "attempts=2&backoff_ms=1&timeout_ms=300");
    let object = a.register_object(&url, None).await.unwrap();
    fake.fault(|_, seen| match seen.range {
        Some(ref r) if r.end != 0 => ReadFault::Hang,
        _ => ReadFault::None,
    });
    let e = read_whole(&a, &object).await.unwrap_err();
    assert!(matches!(e, Error::Backend { .. }), "{e:?}");
    assert_eq!(ranged(&fake).len(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_that_drops_every_connection_fails_the_lookup_and_the_read() {
    // A listener that accepts each connection and closes it.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            drop(listener.accept().await);
        }
    });
    let a = agent();
    let url = format!("grpc://{addr}/w/g?attempts=2&backoff_ms=1");
    let looked = tokio::time::timeout(T, a.register_object(&url, None))
        .await
        .expect("it ends");
    let looked = looked.err().unwrap();
    assert!(matches!(looked, Error::Backend { .. }), "{looked:?}");
    let object = a.register_object(&url, Some(10)).await.unwrap();
    let e = read_whole(&a, &object).await.unwrap_err();
    assert!(matches!(e, Error::Backend { .. }), "{e:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn throttled_reads_are_attempted_again_and_a_denied_read_is_not() {
    let fake = FakeKv::start().await;
    let want = pattern(5000, 9);
    fake.put("w/h", want.clone());
    let a = agent();
    let object = a
        .register_object(&fake.url("w/h", "backoff_ms=1"), None)
        .await
        .unwrap();
    // The first three reads of bytes are throttled.
    let seen = AtomicUsize::new(0);
    fake.fault(move |_, r| match r.range {
        Some(ref r) if r.end != 0 && seen.fetch_add(1, Ordering::SeqCst) < 3 => {
            ReadFault::Fail(tonic::Code::ResourceExhausted)
        }
        _ => ReadFault::None,
    });
    assert!(read_whole(&a, &object).await.unwrap() == want);
    assert_eq!(ranged(&fake).len(), 4);
    // A refused read is read once.
    fake.fault(|_, r| match r.range {
        Some(ref r) if r.end != 0 => ReadFault::Fail(tonic::Code::PermissionDenied),
        _ => ReadFault::None,
    });
    let before = ranged(&fake).len();
    let e = read_whole(&a, &object).await.unwrap_err();
    assert!(matches!(e, Error::Backend { .. }), "{e:?}");
    assert_eq!(ranged(&fake).len() - before, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_request_reads_ranges_of_keys_held_by_three_servers() {
    let servers = [
        FakeKv::start().await,
        FakeKv::start().await,
        FakeKv::start().await,
    ];
    let values: Vec<Vec<u8>> = [3 * PART + 9, 5000, PART]
        .iter()
        .zip(10..)
        .map(|(&n, s)| pattern(n, s))
        .collect();
    for (i, (fake, v)) in servers.iter().zip(&values).enumerate() {
        fake.put(&format!("shard/{i}"), v.clone());
    }
    let a = agent();
    let urls: Vec<String> = (servers.iter().enumerate())
        .map(|(i, fake)| fake.url(&format!("shard/{i}"), ""))
        .collect();
    let objects: Vec<(&str, Option<u64>)> = urls.iter().map(|u| (u.as_str(), None)).collect();
    let regions = a.register_objects(&objects).await.unwrap();
    // A triple is a server's key and a range of it: these are of the three, out of order.
    let triples = [
        (2, 100, 900),
        (0, PART - 10, 2 * PART),
        (1, 0, 5000),
        (0, 0, 40),
    ];
    let descs: Vec<Desc> = triples
        .iter()
        .map(|&(i, at, len)| regions[i].desc(at as u64, len as u64))
        .collect();
    let total: usize = triples.iter().map(|t| t.2).sum();
    let into = a.register_vec(vec![0; total]);
    read(&a, DescList(descs), into.descs()).await.unwrap();
    let want: Vec<u8> = triples
        .iter()
        .flat_map(|&(i, at, len)| values[i][at..at + len].to_vec())
        .collect();
    assert!(bytes_of(&into) == want);
    // Each server was read for its triples' ranges.
    for (i, fake) in servers.iter().enumerate() {
        let n = triples.iter().filter(|t| t.0 == i).count();
        assert_eq!(ranged(fake).len(), n, "server {i}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lists_small_reads_and_writes_are_the_operations_a_lock_protocol_needs() {
    let fake = FakeKv::start().await;
    for (key, n) in [
        ("run/specs/rank_0.json", 30),
        ("run/specs/rank_1.json", 31),
        ("run/index", 8),
    ] {
        fake.put(key, pattern(n, 20));
    }
    fake.put("other/x", pattern(3, 21));
    let objects = |root: &str| {
        Objects::open(
            &format!("grpc://{}{root}", fake.addr),
            &HttpOptions::default(),
            Arc::default(),
        )
        .unwrap()
    };
    let all = objects("");
    let mut specs = all.list("run/specs").await.unwrap();
    specs.sort();
    assert_eq!(
        specs,
        [
            ("run/specs/rank_0.json".to_string(), 30),
            ("run/specs/rank_1.json".to_string(), 31)
        ]
    );
    assert!(all.list("run/spec").await.unwrap().is_empty());
    assert_eq!(all.list("run").await.unwrap().len(), 3);
    assert_eq!(all.list("").await.unwrap().len(), 4);
    // A root with a prefix names its keys without it.
    let run = objects("/run");
    let mut keys: Vec<String> = run
        .list("")
        .await
        .unwrap()
        .into_iter()
        .map(|k| k.0)
        .collect();
    keys.sort();
    assert_eq!(keys, ["index", "specs/rank_0.json", "specs/rank_1.json"]);
    assert_eq!(run.get("index").await.unwrap().unwrap().len(), 8);
    assert_eq!(run.get("nope").await.unwrap(), None);
    assert_eq!(run.head("nope").await.unwrap(), None);

    // A lock is written, and its absence read, as a generation that a rewrite changes.
    let first = all.head("run/index").await.unwrap().unwrap();
    assert_eq!(first.bytes, 8);
    assert!(first.generation.is_some());
    let lock = Bytes::from_static(b"{\"expire_time\": 1.5}");
    all.put("run/_locks/me", std::slice::from_ref(&lock))
        .await
        .unwrap();
    assert_eq!(all.get("run/_locks/me").await.unwrap().unwrap(), lock);
    // Written in parts, a value of three of them.
    let big = Bytes::from(pattern(2 * PART + 3, 22));
    all.put("run/big", &[big.slice(..5), big.slice(5..)])
        .await
        .unwrap();
    let (got, info) = all.get_with_info("run/big").await.unwrap().unwrap();
    assert!(got == big);
    assert_eq!(info.bytes, big.len() as u64);
    all.put("run/index", &[Bytes::from_static(b"12345678")])
        .await
        .unwrap();
    let second = all.head("run/index").await.unwrap().unwrap();
    assert_ne!(first.generation, second.generation);
    assert!(all.delete("run/_locks/me").await.unwrap());
    assert!(!all.delete("run/_locks/me").await.unwrap());
    assert_eq!(all.get("run/_locks/me").await.unwrap(), None);
    let e = all.put_new("run/new", &[lock]).await.unwrap_err();
    assert!(e.to_string().contains("create-only"), "{e}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn registered_memory_is_served_and_read_over_loopback_at_the_version_published() {
    let a = agent();
    let server = GrpcServer::bind("127.0.0.1:0").await.unwrap();
    let want = pattern(3 * PART + 1, 30);
    let held = a.register_vec(want.clone());
    // SAFETY: nothing writes the region.
    let v1 = unsafe { server.publish("w/a", &held, 0, held.len()) }.unwrap();
    // SAFETY: as above.
    unsafe { server.publish("w/inner", &held, 1000, 5000) }.unwrap();
    let url = |key: &str| format!("grpc://{}/{key}", server.addr());

    let object = a.register_object(&url("w/a"), None).await.unwrap();
    assert_eq!(object.len(), want.len() as u64);
    assert!(read_whole(&a, &object).await.unwrap() == want);
    let inner = a.register_object(&url("w/inner"), None).await.unwrap();
    assert!(read_whole(&a, &inner).await.unwrap() == want[1000..6000]);

    let objects = Objects::open(
        &format!("grpc://{}", server.addr()),
        &HttpOptions::default(),
        Arc::default(),
    );
    let objects = objects.unwrap();
    let info = objects.head("w/a").await.unwrap().unwrap();
    assert_eq!(info.generation, Some(format!("{v1:016x}")));
    let mut listed = objects.list("w").await.unwrap();
    listed.sort();
    assert_eq!(
        listed,
        [
            ("w/a".to_string(), want.len() as u64),
            ("w/inner".to_string(), 5000)
        ]
    );
    // The server is read-only.
    let e = objects
        .put("w/a", &[Bytes::from_static(b"x")])
        .await
        .unwrap_err();
    assert!(e.to_string().contains("takes no writes"), "{e}");
    assert!(objects.delete("w/a").await.is_err());

    // Published again, the key is a new generation: a read of the object looked up before fails.
    // SAFETY: nothing writes the region.
    let v2 = unsafe { server.publish("w/a", &held, 0, held.len()) }.unwrap();
    assert!(v2 > v1);
    let e = read_whole(&a, &object).await.unwrap_err();
    assert!(is_not_found(&e), "{e:?}");
    let object = a.register_object(&url("w/a"), None).await.unwrap();
    assert!(read_whole(&a, &object).await.unwrap() == want);

    assert!(server.withdraw("w/a").await);
    assert!(!server.withdraw("w/a").await);
    let e = read_whole(&a, &object).await.unwrap_err();
    assert!(is_not_found(&e), "{e:?}");
    let e = a.register_object(&url("w/a"), None).await.err().unwrap();
    assert!(is_not_found(&e), "{e:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_object_of_a_server_lands_in_pageable_and_pinned_memory_and_in_a_file_through_a_ring() {
    let fake = FakeKv::start().await;
    // A whole number of 64 KiB chunks and a shorter last one, as the GCS tests' ring request.
    let n = (3 << 16) + (5 << 12);
    let want = pattern(n, 40);
    fake.put("w/k", want.clone());
    let a = agent();
    let object = a.register_object(&fake.url("w/k", ""), None).await.unwrap();
    assert_eq!(object.kind().name(), "object");

    let pageable = a.register_vec(vec![0; n]);
    read(&a, object.descs(), pageable.descs()).await.unwrap();
    assert!(bytes_of(&pageable) == want);

    let pinned = a.alloc_pinned(n as u64, n as u64, None, None).unwrap();
    let report = read(&a, object.descs(), pinned.descs()).await.unwrap();
    assert_eq!(
        report
            .hops
            .iter()
            .map(|h| h.backend.as_str())
            .collect::<Vec<_>>(),
        ["object"]
    );
    assert!(bytes_of(&pinned) == want);

    // No backend moves an object to a file: the request runs through a ring, as GCS's does.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dst.bin");
    let file = a
        .register_file(
            &path,
            n as u64,
            FileMode {
                direct: false,
                write: true,
            },
        )
        .unwrap();
    let mut opts = ReqOpts::new(T);
    opts.chunk_bytes = Some(1 << 16);
    let req = a
        .request(Side::Local(object.descs()), Side::Local(file.descs()), opts)
        .unwrap();
    let report = req.post().unwrap().done().await.unwrap();
    assert_eq!(report.bytes, n as u64);
    let hops: Vec<(String, u64)> = report
        .hops
        .into_iter()
        .map(|h| (h.backend, h.bytes))
        .collect();
    assert_eq!(
        hops,
        [
            ("object".to_string(), n as u64),
            ("disk".to_string(), n as u64)
        ]
    );
    assert!(std::fs::read(&path).unwrap() == want);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reads_of_a_server_are_in_flight_up_to_the_grpc_limit() {
    let fake = FakeKv::start().await;
    let n = GRPC_MAX_REQUESTS + 76;
    let want = pattern(n, 50);
    for (i, b) in want.iter().enumerate() {
        fake.put(&format!("k/{i}"), vec![*b]);
    }
    let a = agent();
    let urls: Vec<String> = (0..n).map(|i| fake.url(&format!("k/{i}"), "")).collect();
    // Registered of a size, with no lookup: the first request to the server is a read.
    let objects: Vec<(&str, Option<u64>)> = urls.iter().map(|u| (u.as_str(), Some(1))).collect();
    let regions = a.register_objects(&objects).await.unwrap();
    let into = a.register_vec(vec![0; n]);
    let src = DescList(regions.iter().map(|r| r.desc(0, 1)).collect());
    fake.hold();
    let request = a.request(Side::Local(src), Side::Local(into.descs()), ReqOpts::new(T));
    let posted = request.unwrap().post().unwrap();
    // The reads arrive until the limit's are held, and no more.
    let mut waited = 0;
    while fake.in_flight() < GRPC_MAX_REQUESTS {
        waited += 1;
        assert!(waited < 6000, "{} reads in flight", fake.in_flight());
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    fake.release();
    tokio::time::timeout(T, posted.done())
        .await
        .expect("the request ends")
        .unwrap();
    assert!(bytes_of(&into) == want);
    assert_eq!(fake.max_in_flight(), GRPC_MAX_REQUESTS);
}
