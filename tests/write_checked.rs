//! Writes of chunks between two processes over localhost into a write grant whose descriptors
//! carry sums. The test runs its own binary again for the ignored test [`node_process`], which
//! exposes one write grant per case and checks, once the writer has finished the case, whether the
//! write was reported to it and which descriptors the report says were checked. The two trade
//! their fields through files in a directory both know.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tpu_xfer::sums::crc32c_concat;
use tpu_xfer::{
    Agent, AgentConfig, Desc, DescList, Error, ExposeOpts, Grant, HostKind, Region, ReqOpts, Side,
    Sum,
};

const DIR: &str = "TPU_XFER_TEST_DIR";
const T: Duration = Duration::from_secs(30);
const FRAME: usize = 64 << 10;
const CHUNK: usize = 3 * FRAME;
const CHUNKS: usize = 24;

/// Which descriptors of the node's write grant carry a sum, and what the writer's descriptors
/// are.
#[derive(Clone, Copy, Serialize, Deserialize)]
enum Grants {
    /// A sum on each chunk; the writer sums each chunk.
    Every,
    /// A sum on each even chunk; the writer sums each chunk.
    Even,
    /// A sum on each chunk, the CRC-32C of the CRCs of its frames put together; the writer sums
    /// each frame.
    Frames,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
enum Outcome {
    /// The write lands, and the node is told these chunks matched.
    Told(Told),
    /// The write fails at this chunk, and the node is told nothing; the same grant then takes a
    /// write of the right bytes, which tells the node these chunks matched.
    Fails(usize, Told),
}

#[derive(Clone, Copy, Serialize, Deserialize)]
enum Told {
    All,
    Even,
    Nothing,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Case {
    name: &'static str,
    grants: Grants,
    /// The chunk the writer holds a wrong byte in, with a sum that matches what it holds.
    flipped: Option<usize>,
    /// Whether the node takes CRC-32Cs as bytes land.
    crc: bool,
    outcome: Outcome,
}

const CASES: [Case; 7] = [
    Case {
        name: "every chunk summed and right",
        grants: Grants::Every,
        flipped: None,
        crc: true,
        outcome: Outcome::Told(Told::All),
    },
    // The 24th chunk of the grant is wrong: the 23 before it landed, and none is told.
    Case {
        name: "the last chunk of many wrong",
        grants: Grants::Every,
        flipped: Some(CHUNKS - 1),
        crc: true,
        outcome: Outcome::Fails(CHUNKS - 1, Told::All),
    },
    Case {
        name: "a wrong chunk that has no sum",
        grants: Grants::Even,
        flipped: Some(5),
        crc: true,
        outcome: Outcome::Told(Told::Even),
    },
    Case {
        name: "a wrong chunk that has a sum",
        grants: Grants::Even,
        flipped: Some(4),
        crc: true,
        outcome: Outcome::Fails(4, Told::Even),
    },
    Case {
        name: "chunks written as frames, right",
        grants: Grants::Frames,
        flipped: None,
        crc: true,
        outcome: Outcome::Told(Told::All),
    },
    Case {
        name: "chunks written as frames, one wrong",
        grants: Grants::Frames,
        flipped: Some(10),
        crc: true,
        outcome: Outcome::Fails(10, Told::All),
    },
    Case {
        name: "no CRC-32C taken as bytes land",
        grants: Grants::Every,
        flipped: Some(7),
        crc: false,
        outcome: Outcome::Told(Told::Nothing),
    },
];

/// What the node gives the writer: its metadata, and for each case a metadata of the agent that
/// takes the case's write and its grant.
#[derive(Serialize, Deserialize)]
struct Fields {
    cases: Vec<(String, Grant)>,
}

fn original() -> Vec<u8> {
    let mut rng = fastrand::Rng::with_seed(11);
    (0..CHUNKS * CHUNK).map(|_| rng.u8(..)).collect()
}

/// The bytes the writer holds for `case`: the original but for one byte of its flipped chunk,
/// in the chunk's second frame.
fn held(case: &Case) -> Vec<u8> {
    let mut bytes = original();
    if let Some(chunk) = case.flipped {
        bytes[chunk * CHUNK + FRAME + 5] ^= 0xff;
    }
    bytes
}

fn agent(name: &str, crc: bool) -> Agent {
    let cfg = AgentConfig {
        listen: Some("127.0.0.1:0".into()),
        chunk_crc: crc,
        ..AgentConfig::default()
    };
    Agent::new(name, cfg).unwrap()
}

/// `region` in descriptors of `piece` bytes, each with the CRC-32C `sum` gives for its index and
/// bytes.
fn descs(
    region: &Region,
    bytes: &[u8],
    piece: usize,
    sum: impl Fn(usize, &[u8]) -> bool,
) -> DescList {
    let chunks = bytes.chunks(piece).enumerate();
    DescList(
        chunks
            .map(|(i, c)| Desc {
                sum: sum(i, c).then(|| Sum::Crc32c(crc32c::crc32c(c))),
                ..region.desc((i * piece) as u64, c.len() as u64)
            })
            .collect(),
    )
}

/// The node's destination of `case`: a grant of its chunks, summed as the case says, of the bytes
/// the writer should write.
fn target(region: &Region, case: &Case) -> DescList {
    let want = original();
    let mut list = descs(region, &want, CHUNK, |i, _| match case.grants {
        Grants::Every => true,
        Grants::Even => i % 2 == 0,
        Grants::Frames => false,
    });
    if let Grants::Frames = case.grants {
        // A chunk's sum put together from the sums of its frames, as a writer that sums frames
        // gives it.
        for (d, chunk) in list.0.iter_mut().zip(want.chunks(CHUNK)) {
            let frames = chunk.chunks(FRAME).map(|f| (f.len(), crc32c::crc32c(f)));
            d.sum = Some(Sum::Crc32c(crc32c_concat(frames)));
        }
    }
    list
}

/// `buf` registered with `agent`; the caller reads `buf` only while no request writes it.
fn register(agent: &Agent, buf: &mut [u8]) -> Region {
    let (ptr, len) = (buf.as_mut_ptr(), buf.len() as u64);
    // SAFETY: `buf` outlives the region in the node process, which reads it only between writes.
    unsafe { agent.register_host(ptr, len, HostKind::Pageable, Box::new(())) }.unwrap()
}

fn publish(path: &Path, body: &str) {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, body).unwrap();
    std::fs::rename(tmp, path).unwrap();
}

fn wait_for(path: &Path, what: &str) -> String {
    let deadline = Instant::now() + T;
    loop {
        if let Ok(text) = std::fs::read_to_string(path) {
            return text;
        }
        assert!(Instant::now() < deadline, "{what} never came");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_write_is_checked_against_the_sums_of_its_grant_and_is_all_or_nothing() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("xfer-write-checked");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "node_process", "--ignored", "--nocapture"])
        .env(DIR, &dir)
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let text = wait_for(&dir.join("fields.json"), "the node's fields");
    let fields: Fields = serde_json::from_str(&text).unwrap();
    let metas = std::fs::read_to_string(dir.join("metas.json")).unwrap();
    let metas: Vec<String> = serde_json::from_str(&metas).unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let me = agent("writer", true);
        for (k, ((case, meta), (_, grant))) in
            CASES.iter().zip(&metas).zip(fields.cases).enumerate()
        {
            let peer = me.load_remote(meta.as_bytes()).unwrap();
            let write = |bytes: Vec<u8>, notify: String| {
                let src = me.register_vec(bytes.clone());
                let piece = match case.grants {
                    Grants::Frames => FRAME,
                    _ => CHUNK,
                };
                let from = descs(&src, &bytes, piece, |_, _| true);
                let mut opts = ReqOpts::new(T);
                opts.notify = Some(notify.into_bytes());
                let to = Side::Remote(peer.clone(), grant.clone());
                let req = me.request(Side::Local(from), to, opts).unwrap();
                async move { (req.post().unwrap().done().await, src, bytes.len()) }
            };
            let (got, _src, len) = write(held(case), case.name.to_string()).await;
            match (case.outcome, got) {
                (Outcome::Told(_), Ok(report)) => assert_eq!(report.bytes, len as u64),
                (Outcome::Fails(at, _), Err(Error::Integrity { desc, .. })) => {
                    assert_eq!(desc, at, "{}", case.name);
                    let (again, _src, _) = write(original(), format!("{} again", case.name)).await;
                    again.unwrap_or_else(|e| panic!("{}: the second write: {e}", case.name));
                }
                (_, got) => panic!("{}: {got:?}", case.name),
            }
            publish(&dir.join(format!("done-{k}")), "");
            // The node reads its notifications before the next case writes.
            wait_for(
                &dir.join(format!("checked-{k}")),
                "the node's checks of a case",
            );
        }
    });
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(status.success(), "the node failed its checks: {status}");
}

/// The node process: one agent for the cases that take CRCs as bytes land, and one for the case
/// that does not, each with a write grant per case. After each case it checks what the writer
/// was told of the write and what landed.
#[test]
#[ignore = "the node of a_write_is_checked_against_the_sums_of_its_grant_and_is_all_or_nothing"]
fn node_process() {
    let dir = PathBuf::from(std::env::var_os(DIR).expect("run by the writer's test"));
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let (crc, nocrc) = (agent("node", true), agent("node-nocrc", false));
        let mut bufs: Vec<Vec<u8>> = CASES.iter().map(|_| vec![0; CHUNKS * CHUNK]).collect();
        let (mut cases, mut metas, mut regions) = (Vec::new(), Vec::new(), Vec::new());
        for (case, buf) in CASES.iter().zip(&mut bufs) {
            let node = if case.crc { &crc } else { &nocrc };
            let region = register(node, buf);
            let grant = node
                .expose(&target(&region, case), ExposeOpts::write(T))
                .unwrap();
            cases.push((case.name.to_string(), grant));
            metas.push(String::from_utf8(node.local_meta()).unwrap());
            regions.push(region);
        }
        publish(
            &dir.join("metas.json"),
            &serde_json::to_string(&metas).unwrap(),
        );
        publish(
            &dir.join("fields.json"),
            &serde_json::to_string(&Fields { cases }).unwrap(),
        );
        for (k, case) in CASES.iter().enumerate() {
            wait_for(&dir.join(format!("done-{k}")), "the writer's end of a case");
            let node = if case.crc { &crc } else { &nocrc };
            let told = node.notifications().try_recv();
            let every: Vec<usize> = (0..CHUNKS).collect();
            let evens: Vec<usize> = (0..CHUNKS).step_by(2).collect();
            let (checked, name, bytes) = match case.outcome {
                Outcome::Told(checked) => (checked, case.name.to_string(), held(case)),
                // Only the second write of the case notifies.
                Outcome::Fails(_, checked) => (checked, format!("{} again", case.name), original()),
            };
            let told = told.unwrap_or_else(|| panic!("{}: nothing told", case.name));
            assert_eq!(told.peer, "writer");
            assert_eq!(told.bytes, name.as_bytes());
            let want = match checked {
                Told::All => every,
                Told::Even => evens,
                Told::Nothing => Vec::new(),
            };
            assert_eq!(told.verified, want, "{}", case.name);
            assert!(bufs[k] == bytes, "{}: the bytes", case.name);
            assert_eq!(node.notifications().try_recv(), None, "{}", case.name);
            publish(&dir.join(format!("checked-{k}")), "");
        }
    });
}
