//! A read of copies from a source in another process that stops mid-read, its connections still
//! open, as a relay's host does on TPU when another of its processes is killed: the reads in
//! flight from it hang. The test runs its own binary again for the ignored test
//! [`stopped_source_process`], which arms the first [`ARMED`] of the read's descriptors and never
//! the rest, so that the read cannot finish from it alone; the parent stops that process once a
//! descriptor has landed from it, and the read finishes from the other copy, one of the parent's
//! own. The two trade the source's fields through a file in a directory both
//! know. The parent fails the stopped source as soon as it stops, as a caller that learns a
//! source has gone does, rather than at the source's stall bound.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tpu_xfer::{
    Agent, AgentConfig, Desc, DescList, ExposeOpts, Grant, HostKind, Region, ReqOpts, Side, Sum,
};

const DIR: &str = "TPU_XFER_FAILOVER_DIR";
/// The read's descriptors and their bytes: large enough that the stopped source's reads in flight
/// are mid-transfer when it stops.
const DESCS: usize = 64;
const DESC: usize = 8 << 20;
/// The descriptors the stopped source arms. A source that armed every descriptor could serve the
/// whole read before its stop takes effect, as a read keeps every one of them in flight from it.
const ARMED: usize = DESCS / 2;
const T: Duration = Duration::from_secs(60);
/// How long a source with descriptors in flight may land none before the read fails it, a bound
/// a relay's read of copies on TPU may set.
const SOURCE_STALL: Duration = Duration::from_millis(2600);
/// The most the read may take, from its source's stop, to land every descriptor.
const FAILOVER_BOUND: Duration = Duration::from_secs(2);

/// What the source process gives the parent.
#[derive(Serialize, Deserialize)]
struct Fields {
    meta: String,
    read: Grant,
    pid: u32,
}

/// The read's bytes: the same in both copies.
fn pattern() -> Vec<u8> {
    let mut rng = fastrand::Rng::with_seed(7);
    let mut out = Vec::with_capacity(DESCS * DESC);
    while out.len() < DESCS * DESC {
        out.extend_from_slice(&rng.u64(..).to_le_bytes());
    }
    out
}

fn listening(name: &str) -> Agent {
    let cfg = AgentConfig {
        listen: Some("127.0.0.1:0".into()),
        ..AgentConfig::default()
    };
    Agent::new(name, cfg).unwrap()
}

/// `buf` registered with `agent`; the caller reads `buf` only while no request writes it.
fn register(agent: &Agent, buf: &mut [u8]) -> Region {
    let (ptr, len) = (buf.as_mut_ptr(), buf.len() as u64);
    // SAFETY: `buf` outlives the region in every caller, which reads it only between requests.
    unsafe { agent.register_host(ptr, len, HostKind::Pageable, Box::new(())) }.unwrap()
}

/// `region`, holding `bytes`, as `DESCS` descriptors with their CRC-32Cs.
fn summed(region: &Region, bytes: &[u8]) -> DescList {
    let descs = (0..DESCS)
        .map(|i| Desc {
            sum: Some(Sum::Crc32c(crc32c::crc32c(
                &bytes[i * DESC..(i + 1) * DESC],
            ))),
            ..region.desc((i * DESC) as u64, DESC as u64)
        })
        .collect();
    DescList(descs)
}

/// Writes `body` to `path` whole, so that a reader never sees part of it.
fn publish(path: &Path, body: &str) {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, body).unwrap();
    std::fs::rename(tmp, path).unwrap();
}

fn signal(sig: &str, pid: u32) {
    let ok = Command::new("kill")
        .args([sig, &pid.to_string()])
        .status()
        .unwrap();
    assert!(ok.success(), "kill {sig} {pid}");
}

#[test]
fn a_read_of_copies_whose_source_stops_mid_read_lands_the_rest_from_another_within_its_bound() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("xfer-copies-failover");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "stopped_source_process",
            "--ignored",
            "--nocapture",
        ])
        .env(DIR, &dir)
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + T;
    let fields: Fields = loop {
        if let Ok(text) = std::fs::read_to_string(dir.join("fields.json")) {
            break serde_json::from_str(&text).unwrap();
        }
        assert!(
            Instant::now() < deadline,
            "the source never wrote its fields"
        );
        assert!(child.try_wait().unwrap().is_none(), "the source exited");
        std::thread::sleep(Duration::from_millis(20));
    };
    let rt = tokio::runtime::Runtime::new().unwrap();
    let want = pattern();
    let mut held = want.clone();
    let mut into = vec![0u8; DESCS * DESC];
    let took = rt.block_on(async {
        let me = listening("reader");
        let root = listening("root");
        let src = register(&root, &mut held);
        // The other copy arms its descriptors only once the stopped source has them in flight, so
        // that the stopped source has reads in flight however many a source may take at once.
        let armed = summed(&src, &want);
        let sizes: Vec<(u64, Option<Sum>)> = armed.0.iter().map(|d| (d.len, d.sum)).collect();
        let grant = root.expose_pending(&sizes, ExposeOpts::read(T)).unwrap();
        let stopped = me.load_remote(fields.meta.as_bytes()).unwrap();
        let other = me.load_remote(&root.local_meta()).unwrap();
        let dst = register(&me, &mut into);
        let copies = Side::Copies(vec![
            vec![(stopped, fields.read)],
            vec![(other, grant.clone())],
        ]);
        let mut opts = ReqOpts::new(T);
        opts.source_stall = Some(SOURCE_STALL);
        let descs = (0..DESCS).map(|i| dst.desc((i * DESC) as u64, DESC as u64));
        let read = me.request(copies, Side::Local(DescList(descs.collect())), opts);
        let posted = read.unwrap().post().unwrap();
        let mut watch = posted.copies_watch().unwrap();
        // The source stops once a descriptor has landed from it, its next reads in flight.
        loop {
            assert!(
                watch.changed().await,
                "the read ended before its source stopped"
            );
            let st = watch.state();
            assert!(
                st.landed.iter().any(|l| !l),
                "the read landed all before its source stopped"
            );
            if st.from.contains(&Some(0)) {
                break;
            }
        }
        signal("-STOP", fields.pid);
        let stopped_at = Instant::now();
        for (i, d) in armed.0.iter().enumerate() {
            root.land(&grant, i, d).unwrap();
        }
        // The caller knows the source has gone, as from its own session with the source ending.
        posted.fail_source(0, "its process stopped").unwrap();
        let report = posted.done().await.unwrap();
        let took = stopped_at.elapsed();
        let failed = report.sources[0].failed.as_deref();
        assert_eq!(failed, Some("its process stopped"), "{:?}", report.sources);
        assert!(report.sources[1].failed.is_none(), "{:?}", report.sources);
        took
    });
    signal("-KILL", fields.pid);
    let _ = child.wait();
    assert!(into == want, "the read landed other bytes");
    assert!(
        took < FAILOVER_BOUND,
        "the read took {took:?} from its source's stop to land every descriptor, over its bound \
         of {FAILOVER_BOUND:?}"
    );
}

/// The source process: exposes the read's bytes for one read, arming the first [`ARMED`]
/// descriptors, publishes its fields, then waits to be stopped and killed.
#[test]
#[ignore = "the source of a_read_of_copies_whose_source_stops_mid_read_lands_the_rest_from_another_within_its_bound"]
fn stopped_source_process() {
    let dir = PathBuf::from(std::env::var_os(DIR).expect("run by the failover test"));
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut bytes = pattern();
    let want = bytes.clone();
    rt.block_on(async {
        let me = listening("stopped");
        let src = register(&me, &mut bytes);
        let descs = summed(&src, &want);
        let sizes: Vec<(u64, Option<Sum>)> = descs.0.iter().map(|d| (d.len, d.sum)).collect();
        let read = me.expose_pending(&sizes, ExposeOpts::read(T)).unwrap();
        for (i, d) in descs.0.iter().take(ARMED).enumerate() {
            me.land(&read, i, d).unwrap();
        }
        let fields = Fields {
            meta: String::from_utf8(me.local_meta()).unwrap(),
            read,
            pid: std::process::id(),
        };
        publish(
            &dir.join("fields.json"),
            &serde_json::to_string(&fields).unwrap(),
        );
        tokio::time::sleep(T).await;
    });
}
