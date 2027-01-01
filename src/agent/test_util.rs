//! What the tests of requests beside the agent's own (`deferred_tests`, `xform`) share: an agent
//! of two worker threads, a pattern, the bytes of a region, a peer of another process, and a fake
//! device whose backend sums what lands in it and counts the moves of each batch.

use super::*;

pub(super) const T: Duration = Duration::from_secs(30);

pub(super) fn small(name: &str) -> Agent {
    let cfg = AgentConfig {
        listen: Some("127.0.0.1:0".into()),
        threads_per_node: 2,
        ..AgentConfig::default()
    };
    Agent::new(name, cfg).unwrap()
}

pub(super) fn pattern(n: usize, seed: u64) -> Vec<u8> {
    let mut rng = fastrand::Rng::with_seed(seed);
    (0..n).map(|_| rng.u8(..)).collect()
}

/// `region`'s bytes, read while no request writes them.
pub(super) fn bytes_of(region: &Region) -> Vec<u8> {
    let mem = &region.0.mem;
    // SAFETY: the region's memory, which no request writes meanwhile.
    unsafe { std::slice::from_raw_parts(mem.addr as *const u8, mem.len as usize) }.to_vec()
}

/// Writes `bytes` into `region` at `at`, while no request reads or writes them.
pub(super) fn fill(region: &Region, at: usize, bytes: &[u8]) {
    let mem = &region.0.mem;
    assert!(at + bytes.len() <= mem.len as usize);
    // SAFETY: the region's memory, which no request touches meanwhile, and the range is inside it.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), (mem.addr as *mut u8).add(at), bytes.len())
    };
}

/// The bytes `agent`'s data server has sent, once they have settled: a server counts a stripe
/// once its write returns, which may be after the reader has it.
pub(super) async fn sent(agent: &Agent) -> u64 {
    let total = || agent.stats().nics.iter().map(|n| n.sent).sum::<u64>();
    let mut last = total();
    loop {
        tokio::time::sleep(Duration::from_millis(50)).await;
        let now = total();
        if now == last {
            return now;
        }
        last = now;
    }
}

/// `of`'s peer `at`, one of another process's, which `of` reaches over tcp, if `tcp`.
pub(super) fn peer_of(of: &Agent, at: &Agent, tcp: bool) -> Peer {
    let mut peer = of.load_remote(&at.local_meta()).unwrap();
    if tcp {
        peer.process = !process();
    }
    peer
}

pub(super) fn crc(bytes: &[u8]) -> Sum {
    Sum::Crc32c(crc32c::crc32c(bytes))
}

/// The descriptors of `region` of `piece` bytes, the last one shorter, each with the CRC-32C of
/// its bytes if `crcs`.
pub(super) fn cut(region: &Region, piece: u64, crcs: bool) -> DescList {
    let bytes = bytes_of(region);
    let descs = (0..region.len()).step_by(piece as usize).map(|at| {
        let len = piece.min(region.len() - at);
        let part = &bytes[at as usize..(at + len) as usize];
        Desc {
            sum: crcs.then(|| crc(part)),
            ..region.desc(at, len)
        }
    });
    DescList(descs.collect())
}

pub(super) fn chunked(timeout: Duration, chunk: u64) -> ReqOpts {
    let mut opts = ReqOpts::new(timeout);
    opts.chunk_bytes = Some(chunk);
    opts
}

/// A device's memory in a test: bytes a [`Dev`] backend alone moves.
pub(super) struct DeviceMem(pub(super) Mutex<Vec<u8>>);

/// Moves pinned memory into [`DeviceMem`], summing what lands in it as the device checksum of its
/// uint32 words, and counts the moves of each batch it is posted.
#[derive(Default)]
pub(super) struct Dev {
    pub(super) batches: Mutex<Vec<usize>>,
}

const DEV_PAIRS: [Pair; 1] = [Pair::Local(MemKind::Pinned, MemKind::Device)];

impl Backend for Dev {
    fn name(&self) -> &str {
        "dev"
    }

    fn pairs(&self) -> &[Pair] {
        &DEV_PAIRS
    }

    fn post(&self, batch: Batch, done: Completion) {
        self.batches.lock().unwrap().push(batch.moves.len());
        for (i, m) in batch.moves.iter().enumerate() {
            let Source::Local(src) = &m.src else {
                unreachable!()
            };
            let device = m.dst.owner().downcast_ref::<DeviceMem>().expect("a device");
            // SAFETY: the move's source, which nothing writes meanwhile.
            let bytes = unsafe { src.bytes() };
            let at = m.dst.offset() as usize..(m.dst.offset() + m.dst.len()) as usize;
            device.0.lock().unwrap()[at].copy_from_slice(bytes);
            let word = m.dst.offset() / 4;
            done.device_summed(i, crate::sums::run_sum(bytes, 4, &[word]));
            done.landed(m.dst.len());
        }
        done.done(Ok(()));
    }

    fn cancel(&self, _batch: BatchId) {}
}

/// An agent with a [`Dev`] backend and a device region of `n` bytes.
pub(super) fn with_device(name: &str, n: usize) -> (Agent, Region, Arc<Dev>) {
    let a = small(name);
    let dev = Arc::new(Dev::default());
    a.add_backend(dev.clone());
    let mem = Box::new(DeviceMem(Mutex::new(vec![0; n])));
    let hbm = a.register_device(n as u64, 0, None, mem);
    (a, hbm, dev)
}

pub(super) fn device_bytes(region: &Region) -> Vec<u8> {
    let mem = region.0.mem.owner.downcast_ref::<DeviceMem>().unwrap();
    mem.0.lock().unwrap().clone()
}

/// The device checksum of `bytes`, a part of a region at byte `offset`.
pub(super) fn device_sum(bytes: &[u8], offset: u64) -> Sum {
    Sum::Device(crate::sums::run_sum(bytes, 4, &[offset / 4]))
}
