//! A read and a write between two processes over localhost. The test runs its own binary again
//! for the ignored test [`peer_process`], which exposes a region to read and one to write, then
//! checks what was written and the notifications both requests sent it. The two trade their
//! fields through files in a directory both know.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tpu_xfer::{
    Agent, AgentConfig, Desc, DescList, ExposeOpts, Grant, HostKind, Notif, Region, ReqOpts, Side,
    Sum,
};

const DIR: &str = "TPU_XFER_TEST_DIR";
const N: usize = 5 << 20;
const T: Duration = Duration::from_secs(30);

/// What the peer gives the parent.
#[derive(Serialize, Deserialize)]
struct Fields {
    meta: String,
    read: Grant,
    write: Grant,
}

fn pattern(n: usize, seed: u64) -> Vec<u8> {
    let mut rng = fastrand::Rng::with_seed(seed);
    (0..n).map(|_| rng.u8(..)).collect()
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

/// The whole of `region`, holding `bytes`, with their CRC-32C.
fn summed(region: &Region, bytes: &[u8]) -> DescList {
    DescList(vec![Desc {
        sum: Some(Sum::Crc32c(crc32c::crc32c(bytes))),
        ..region.desc(0, bytes.len() as u64)
    }])
}

fn notifying(bytes: &[u8]) -> ReqOpts {
    let mut opts = ReqOpts::new(T);
    opts.notify = Some(bytes.to_vec());
    opts
}

/// Writes `body` to `path` whole, so that a reader never sees part of it.
fn publish(path: &Path, body: &str) {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, body).unwrap();
    std::fs::rename(tmp, path).unwrap();
}

#[test]
fn a_read_and_a_write_between_two_processes_land_checked_and_tell_the_peer() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("xfer-two-processes");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "peer_process", "--ignored", "--nocapture"])
        .env(DIR, &dir)
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + T;
    let fields: Fields = loop {
        if let Ok(text) = std::fs::read_to_string(dir.join("fields.json")) {
            break serde_json::from_str(&text).unwrap();
        }
        assert!(Instant::now() < deadline, "the peer never wrote its fields");
        assert!(child.try_wait().unwrap().is_none(), "the peer exited");
        std::thread::sleep(Duration::from_millis(20));
    };
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut into = vec![0u8; N];
    let mut from = pattern(N, 2);
    rt.block_on(async {
        let me = listening("parent");
        let peer = me.load_remote(fields.meta.as_bytes()).unwrap();
        let dst = register(&me, &mut into);
        let read = Side::Remote(peer.clone(), fields.read);
        let req = me.request(read, Side::Local(dst.descs()), notifying(b"read"));
        req.unwrap().post().unwrap().done().await.unwrap();
        let src = register(&me, &mut from);
        let descs = summed(&src, &pattern(N, 2));
        let write = Side::Remote(peer, fields.write);
        let req = me.request(Side::Local(descs), write, notifying(b"written"));
        req.unwrap().post().unwrap().done().await.unwrap();
    });
    assert!(into == pattern(N, 1));
    let deadline = Instant::now() + T;
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s;
        }
        assert!(Instant::now() < deadline, "the peer is still running");
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(status.success(), "the peer failed its checks: {status}");
}

/// The peer process: publishes its metadata and its two grants, then checks what was written
/// into the write grant once both notifications have come.
#[test]
#[ignore = "the peer of a_read_and_a_write_between_two_processes_land_checked_and_tell_the_peer"]
fn peer_process() {
    let dir = PathBuf::from(std::env::var_os(DIR).expect("run by the two-process test"));
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut readable = pattern(N, 1);
    let mut writable = vec![0u8; N];
    rt.block_on(async {
        let me = listening("peer");
        let src = register(&me, &mut readable);
        let read = me.expose(&summed(&src, &pattern(N, 1)), ExposeOpts::read(T));
        let dst = register(&me, &mut writable);
        let write = me.expose(&dst.descs(), ExposeOpts::write(T));
        let fields = Fields {
            meta: String::from_utf8(me.local_meta()).unwrap(),
            read: read.unwrap(),
            write: write.unwrap(),
        };
        publish(
            &dir.join("fields.json"),
            &serde_json::to_string(&fields).unwrap(),
        );
        let notes = me.notifications();
        let mut got = Vec::new();
        for _ in 0..2 {
            got.push(tokio::time::timeout(T, notes.recv()).await.unwrap());
        }
        let from = |bytes: &[u8]| Notif {
            peer: "parent".into(),
            bytes: bytes.to_vec(),
            verified: Vec::new(),
        };
        assert_eq!(got, [from(b"read"), from(b"written")]);
    });
    assert!(writable == pattern(N, 2));
}
