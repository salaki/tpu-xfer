//! A request with a transform ([`crate::transform`]): each pair of a source and a destination
//! descriptor of the same index is one chunk, whose source bytes land in a slot of a ring of pinned
//! memory, are transformed by a worker thread into the destination (host memory, or a slot of the
//! destination device's ring that a second hop moves on), and are checked on the way: the source's
//! CRC-32C before the transform, the destination's sum after it.

use std::panic::{catch_unwind, AssertUnwindSafe};

use super::*;

/// The pinned bytes of the ring a transform's source bytes land in, at most, once its slots are
/// large: it keeps at least [`RING_LOOKAHEAD`] slots whatever their size.
const SCRATCH_BYTES: u64 = 4 << 30;

/// A request's source descriptors as moves, each one's CRC-32C if known, and the backend that
/// reads them into pinned memory, none for host memory.
type Sources = (Vec<Source>, Vec<Option<Sum>>, Option<Arc<dyn Backend>>);

/// A planned request with a transform.
pub(super) struct Xform {
    transform: Arc<dyn Transform>,
    items: Vec<Item>,
    /// Moves a source descriptor into a slot of its item's `scratch`; none where the sources are
    /// host memory.
    first: Option<Arc<dyn Backend>>,
    /// Moves a transform's output on from a slot of an item's ring into device memory.
    second: Option<Arc<dyn Backend>>,
    verify: Verify,
}

/// A source descriptor and the destination descriptor its bytes are transformed into.
struct Item {
    src: Source,
    /// The CRC-32C of the source descriptor's bytes, if known.
    src_sum: Option<Sum>,
    dst: Span,
    dst_sum: Option<Sum>,
    /// Where the source's bytes are read into, on the node of the workers that transform them.
    scratch: Option<Arc<Ring>>,
    /// Where the transform's output is placed before it moves on to device memory.
    out: Option<Arc<Ring>>,
}

impl Xform {
    pub(super) fn bytes(&self) -> u64 {
        self.items.iter().map(|it| it.dst.len()).sum()
    }
}

impl Inner {
    /// A request from `src` to the local destination `dst` through `transform`, its descriptors
    /// paired by index.
    pub(super) fn plan_transform(
        self: &Arc<Self>,
        src: Side,
        dst: Side,
        opts: &ReqOpts,
        transform: Arc<dyn Transform>,
    ) -> Result<Plan> {
        let verify = opts.verify;
        let invalid = |msg: &str| Err(Error::Invalid(format!("a request with a transform: {msg}")));
        if opts.notify.is_some() {
            return invalid("tells no peer");
        }
        let Side::Local(d) = dst else {
            return invalid("its destination is local descriptors");
        };
        let to = self.resolve_writable(&d)?;
        let dst_kind = kind_of(&to);
        if !matches!(dst_kind, MemKind::Host | MemKind::Pinned | MemKind::Device) {
            return invalid("its destination is host or device memory");
        }
        if opts.ring.is_some() && dst_kind != MemKind::Device {
            return invalid("a ring is named, but nothing moves through one");
        }
        // The source: each descriptor's move, and its CRC-32C, if it has one.
        let (srcs, src_sums, first): Sources = match src {
            Side::Local(s) => {
                let from = self.resolve(&s)?;
                let kind = kind_of(&from);
                let sums = (sums_of(&s.0).into_iter().zip(&from))
                    .map(|(s, f)| s.or(f.known_crc32c().map(Sum::Crc32c)))
                    .collect();
                let first = match kind {
                    MemKind::Host | MemKind::Pinned => None,
                    MemKind::File | MemKind::Object => {
                        Some(self.backend(Pair::Local(kind, MemKind::Pinned))?)
                    }
                    _ => return invalid("its source is host memory, a file or an object"),
                };
                (from.into_iter().map(Source::Local).collect(), sums, first)
            }
            Side::Remote(peer, g) => self.remote_sources(vec![(peer, g)])?,
            Side::Remotes(parts) => self.remote_sources(parts)?,
            Side::Copies(_) => return invalid("its source is not copies"),
        };
        if src_sums
            .iter()
            .flatten()
            .any(|s| !matches!(s, Sum::Crc32c(_)))
        {
            return invalid("a source descriptor's sum is a CRC-32C");
        }
        let dst_sums = sums_of(&d.0);
        check_device_sums(dst_kind, dst_sums.iter().flatten(), verify)?;
        if srcs.len() != to.len() {
            return Err(Error::Invalid(format!(
                "a request with a transform pairs descriptors by index, but {} source descriptors \
                 meet {} destination descriptors",
                srcs.len(),
                to.len()
            )));
        }
        let chunk = opts.chunk_bytes.unwrap_or(CHUNK_BYTES);
        if chunk == 0 || !chunk.is_multiple_of(pool::PAGE as u64) {
            return Err(Error::Invalid(format!(
                "chunks of {chunk} bytes, not a positive multiple of 4 KiB"
            )));
        }
        let (longest_src, longest_dst) = (
            srcs.iter().map(Source::len).max().unwrap_or(0),
            to.iter().map(Span::len).max().unwrap_or(0),
        );
        for (i, (s, d)) in srcs.iter().zip(&to).enumerate() {
            if s.is_empty() || d.is_empty() {
                return Err(Error::Invalid(format!("descriptor {i} holds no bytes")));
            }
        }
        if longest_src.max(longest_dst) > chunk {
            return Err(Error::Invalid(format!(
                "a descriptor of {} bytes is larger than the request's chunks of {chunk} bytes: \
                 a transform takes each descriptor whole",
                longest_src.max(longest_dst)
            )));
        }
        let moves: Vec<Move> = (srcs.iter().zip(&to))
            .map(|(s, d)| Move {
                src: s.clone(),
                dst: d.clone(),
            })
            .collect();
        check_bound(None, &moves)?;
        let scratch_slot = ring_slot(longest_src).min(chunk);
        let second = match dst_kind {
            MemKind::Device => Some(self.backend(Pair::Local(MemKind::Pinned, MemKind::Device))?),
            _ => None,
        };
        let out_slot = ring_slot(longest_dst).min(chunk);
        let mut items = Vec::with_capacity(srcs.len());
        for (i, (src, dst)) in srcs.into_iter().zip(to).enumerate() {
            let out = match &second {
                Some(b) => {
                    let ring = self.ring(opts.ring, out_slot, dst.mem.node(), dst.mem.device)?;
                    if !reaches(&**b, &ring.mem, dst.mem.device) {
                        return invalid(&format!(
                            "ring region {} is pinned memory that backend {} did not allocate \
                             for the destination's device",
                            ring.mem.id,
                            b.name()
                        ));
                    }
                    Some(ring)
                }
                None => None,
            };
            // The transform runs on the node of its output.
            let node = match &out {
                Some(ring) => ring.mem.node(),
                None => dst.mem.node(),
            };
            let scratch = match first {
                Some(_) => Some(self.scratch_ring(scratch_slot, node)?),
                None => None,
            };
            items.push(Item {
                src,
                src_sum: src_sums[i],
                dst,
                dst_sum: dst_sums[i],
                scratch,
                out,
            });
        }
        Ok(Plan::Transform(Xform {
            transform,
            items,
            first,
            second,
            verify,
        }))
    }

    /// The sources of the grants of `parts`, peers of other processes, their descriptors in
    /// order, with each one's sum and the backend that reads them into pinned memory.
    fn remote_sources(&self, parts: Vec<(Peer, Grant)>) -> Result<Sources> {
        let (mut srcs, mut sums) = (Vec::new(), Vec::new());
        for (peer, g) in &parts {
            check_grant(peer, g, false)?;
            if g.via.is_some() || peer.process == process() {
                return Err(Error::Invalid(format!(
                    "a request with a transform reads {}'s grant over tcp, not in process or \
                     through a lending backend",
                    peer.name
                )));
            }
            let addr = peer
                .data
                .clone()
                .ok_or_else(|| Error::Invalid(format!("{} serves no reads", peer.name)))?;
            for s in &g.descs {
                srcs.push(Source::Remote {
                    addr: addr.clone(),
                    uuid: s.uuid,
                    token: g.token,
                    at: 0,
                    len: s.len,
                });
                sums.push(s.sum);
            }
        }
        let first = self.backend(Pair::Read(MemKind::Host, MemKind::Pinned))?;
        Ok((srcs, sums, Some(first)))
    }

    /// The ring of agent-owned pinned memory on `node` (by default, the TPUs' node if they are
    /// on one) whose slots of `slot` bytes hold a transform's source bytes: a slot for each worker
    /// thread of a node and a few more, so that every worker has a chunk to transform while
    /// others are read.
    fn scratch_ring(self: &Arc<Self>, slot: u64, node: Option<u32>) -> Result<Arc<Ring>> {
        let node = node.or_else(|| self.topology.device_node().ok().flatten());
        if let Some(r) = self.xform_scratch.lock().unwrap().get(&(slot, node)) {
            return Ok(r.clone());
        }
        let wanted = self.workers.threads() as u64 + RING_LOOKAHEAD;
        let slots = wanted.min(SCRATCH_BYTES / slot).max(RING_LOOKAHEAD);
        // Not under the lock: registering the pool tells the backends of it.
        let pool = Agent(self.clone()).pinned_on(slots * slot, slot, node, None)?;
        let ring = Ring::new(pool.0.mem.clone(), slot)?;
        let mut rings = self.xform_scratch.lock().unwrap();
        Ok(rings.entry((slot, node)).or_insert(ring).clone())
    }

    /// Runs the pairs of `x` at once, as many as its rings have slots, until they have all landed,
    /// one fails, `deadline` or `cancel`. Every transform has ended when this returns: one that
    /// has not started when the request stops never starts.
    pub(super) async fn run_transform(
        &self,
        x: &Xform,
        deadline: Instant,
        progress: Arc<Progress>,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<()> {
        let (stop, stopped) = watch::channel(false);
        let halt = Arc::new(AtomicBool::new(false));
        let failed: Mutex<Option<Error>> = Mutex::default();
        let runs = x.items.iter().enumerate().map(|(i, it)| {
            let mut stopped = stopped.clone();
            let (stop, failed, halt, progress) = (&stop, &failed, &halt, &progress);
            async move {
                let got = self
                    .transform_item(x, i, it, deadline, halt, progress, &mut stopped)
                    .await;
                if let Err(e) = got {
                    failed.lock().unwrap().get_or_insert(e);
                    halt.store(true, Ordering::Relaxed);
                    stop.send_replace(true);
                }
            }
        });
        let all = futures::future::join_all(runs);
        tokio::pin!(all);
        let by_caller = tokio::select! {
            _ = &mut all => false,
            () = cancelled(cancel) => {
                halt.store(true, Ordering::Relaxed);
                stop.send_replace(true);
                (&mut all).await;
                true
            }
        };
        if by_caller {
            return Err(Error::Cancelled);
        }
        let first = failed.lock().unwrap().take();
        first.map_or(Ok(()), Err)
    }

    /// Moves pair `i`, `it`, through its hops and the transform. Its slots go back once it ends.
    #[allow(clippy::too_many_arguments)]
    async fn transform_item(
        &self,
        x: &Xform,
        i: usize,
        it: &Item,
        deadline: Instant,
        halt: &Arc<AtomicBool>,
        progress: &Progress,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<()> {
        let verify = x.verify;
        let waiting = Instant::now();
        let scratch = match &it.scratch {
            Some(ring) => Some(take_slot(ring, deadline, cancel).await?),
            None => None,
        };
        let out = match &it.out {
            Some(ring) => Some(take_slot(ring, deadline, cancel).await?),
            None => None,
        };
        let waited = waiting.elapsed().as_secs_f64();
        let _ = REQUEST_HOPS.try_with(|c| *c.ring_wait_s.lock().unwrap() += waited);
        // Source bytes in a slot, read by the first hop, which checks the source's CRC-32C; or
        // where they are, in host memory.
        let input = match (&scratch, &it.src) {
            (Some(slot), src) => {
                let mid = slot.span(src.len());
                let checks = (it.src_sum.filter(|_| verify != Verify::None).into_iter())
                    .map(|sum| SumCheck {
                        desc: i,
                        sum,
                        moves: 0..1,
                        expected: true,
                    })
                    .collect();
                let into = Moves {
                    backend: x.first.clone().expect("a source in a slot has a first hop"),
                    moves: vec![Move {
                        src: src.clone(),
                        dst: mid.clone(),
                    }],
                    checks,
                    verify: if verify == Verify::None {
                        Verify::None
                    } else {
                        Verify::Sums
                    },
                    arm_checks: Vec::new(),
                };
                self.run_batch(&into, deadline, Arc::default(), cancel)
                    .await?;
                mid
            }
            (None, Source::Local(span)) => span.clone(),
            (None, Source::Remote { .. }) => unreachable!("a remote source lands in a slot"),
        };
        let _ = REQUEST_HOPS.try_with(|c| {
            c.source_bytes.fetch_add(it.src.len(), Ordering::Relaxed);
        });
        let output = match &out {
            Some(slot) => slot.span(it.dst.len()),
            None => it.dst.clone(),
        };
        let work = Work {
            transform: x.transform.clone(),
            index: i,
            input,
            output: output.clone(),
            halt: halt.clone(),
            until: deadline.into_std(),
            // A source in host memory has its CRC-32C checked here, else the first hop did.
            check: it
                .src_sum
                .filter(|_| scratch.is_none() && verify != Verify::None),
            crc: out.is_none()
                && (verify == Verify::Deferred || (verify == Verify::Sums && it.dst_sum.is_some())),
        };
        let (tx, rx) = oneshot::channel();
        let started = Instant::now();
        self.workers.spawn(
            output.mem.node(),
            Box::new(move || {
                let _ = tx.send(work.run());
            }),
        );
        let crc = rx.await.expect("a worker runs the job it is given")?;
        let seconds = started.elapsed().as_secs_f64();
        let _ = REQUEST_HOPS.try_with(|c| c.batch("transform", it.dst.len(), seconds));
        drop(scratch);
        match (&out, crc) {
            (None, Some(crc)) => {
                let got = Sum::Crc32c(crc);
                match (verify, it.dst_sum) {
                    (Verify::Deferred, expected) => {
                        let landed = LandedSum {
                            desc: i,
                            got,
                            expected,
                        };
                        let _ = REQUEST_HOPS.try_with(|c| c.sums.lock().unwrap().push(landed));
                    }
                    (_, Some(expected)) if expected != got => {
                        return Err(Error::Integrity {
                            desc: i,
                            expected,
                            got,
                        })
                    }
                    _ => {}
                }
            }
            (Some(_), _) => {
                let checks = match (verify, it.dst_sum) {
                    (Verify::None, _) | (Verify::Sums, None) => Vec::new(),
                    (_, sum) => vec![SumCheck {
                        desc: i,
                        sum: sum.unwrap_or(Sum::Device([0, 0])),
                        moves: 0..1,
                        expected: sum.is_some(),
                    }],
                };
                let on = Moves {
                    backend: x.second.clone().expect("a device has a second hop"),
                    moves: vec![Move {
                        src: Source::Local(output),
                        dst: it.dst.clone(),
                    }],
                    checks,
                    verify,
                    arm_checks: Vec::new(),
                };
                self.run_batch(&on, deadline, Arc::default(), cancel)
                    .await?;
            }
            (None, None) => {}
        }
        progress.bytes.fetch_add(it.dst.len(), Ordering::Relaxed);
        progress.moves.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// A free slot of `ring`, once there is one, unless `deadline` or `cancel` comes first.
async fn take_slot(
    ring: &Arc<Ring>,
    deadline: Instant,
    cancel: &mut watch::Receiver<bool>,
) -> Result<Slot> {
    tokio::select! {
        s = ring.take() => Ok(s),
        () = tokio::time::sleep_until(deadline) => Err(Error::Deadline),
        () = cancelled(cancel) => Err(Error::Cancelled),
    }
}

/// One transform on a worker thread.
struct Work {
    transform: Arc<dyn Transform>,
    index: usize,
    input: Span,
    output: Span,
    /// Set once the request stops, which keeps a transform not yet started from starting.
    halt: Arc<AtomicBool>,
    until: std::time::Instant,
    /// The CRC-32C the input is checked against before the transform.
    check: Option<Sum>,
    /// Whether to take the CRC-32C of the output, which is cache-hot once written.
    crc: bool,
}

impl Work {
    /// The transform of the input into the output; the CRC-32C of the output, if asked for.
    fn run(self) -> Result<Option<u32>> {
        if self.halt.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        if std::time::Instant::now() >= self.until {
            return Err(Error::Deadline);
        }
        // SAFETY: the input has landed and the output is the request's alone, written only here.
        let (input, output) = unsafe { (self.input.bytes(), self.output.bytes_mut()) };
        if let Some(expected @ Sum::Crc32c(want)) = self.check {
            let got = crate::sums::crc32c(input);
            if got != want {
                return Err(Error::Integrity {
                    desc: self.index,
                    expected,
                    got: Sum::Crc32c(got),
                });
            }
        }
        let applied = catch_unwind(AssertUnwindSafe(|| {
            self.transform.apply(self.index, input, output)
        }));
        let failed = |msg: String| Error::Transform {
            desc: self.index,
            msg,
        };
        match applied {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(failed(e.to_string())),
            Err(panic) => {
                let msg = (panic.downcast_ref::<&str>().map(|s| s.to_string()))
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "panicked".into());
                return Err(failed(format!("panicked: {msg}")));
            }
        }
        Ok(self.crc.then(|| crate::sums::crc32c(output)))
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;
    use crate::transform::{TransformError, Zstd};

    /// `n` bytes that compress about 3 to 1.
    fn compressible(n: usize, seed: u64) -> Vec<u8> {
        let mut rng = fastrand::Rng::with_seed(seed);
        (0..n)
            .map(|i| if i % 64 < 40 { 0 } else { rng.u8(..) })
            .collect()
    }

    /// `data` cut in chunks of `chunk` bytes, each compressed, laid end to end: the bytes and
    /// each compressed chunk's offset and length in them.
    fn compressed(data: &[u8], chunk: usize) -> (Vec<u8>, Vec<(u64, u64)>) {
        let (mut blob, mut parts) = (Vec::new(), Vec::new());
        for c in data.chunks(chunk) {
            let packed = zstd::bulk::compress(c, 3).unwrap();
            parts.push((blob.len() as u64, packed.len() as u64));
            blob.extend(packed);
        }
        (blob, parts)
    }

    /// The descriptors of `parts` of region `of`, each with the CRC-32C of its bytes of `blob`.
    fn summed_parts(of: &Region, blob: &[u8], parts: &[(u64, u64)]) -> DescList {
        let descs = parts.iter().map(|&(at, len)| Desc {
            sum: Some(crc(&blob[at as usize..(at + len) as usize])),
            ..of.desc(at, len)
        });
        DescList(descs.collect())
    }

    fn transforming(t: impl Transform + 'static) -> ReqOpts {
        let mut opts = ReqOpts::new(T);
        opts.transform = Some(Arc::new(t));
        opts
    }

    async fn run(req: Result<Req>) -> Result<Report> {
        req.unwrap().post().unwrap().done().await
    }

    const CHUNK: usize = 65536;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_zstd_compressed_file_lands_decoded_bytes_exactly_and_the_report_counts_both_sides() {
        let a = small("a");
        let want = compressible(5 * CHUNK + 777, 1);
        let (blob, parts) = compressed(&want, CHUNK);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chunks.zst");
        std::fs::write(&path, &blob).unwrap();
        let file = a.register_file(&path, blob.len() as u64, FileMode::default());
        let file = file.unwrap();
        let src = summed_parts(&file, &blob, &parts);
        let into = a.register_vec(vec![0; want.len()]);
        let req = a.request(
            Side::Local(src),
            Side::Local(cut(&into, CHUNK as u64, false)),
            transforming(Zstd),
        );
        let report = run(req).await.unwrap();
        assert!(bytes_of(&into) == want);
        assert_eq!(
            (report.bytes, report.source_bytes),
            (want.len() as u64, blob.len() as u64)
        );
        let hops: Vec<(&str, u64, u64)> = (report.hops.iter())
            .map(|h| (h.backend.as_str(), h.batches, h.bytes))
            .collect();
        let (packed, plain) = (blob.len() as u64, want.len() as u64);
        assert_eq!(hops, [("disk", 6, packed), ("transform", 6, plain)]);
        // The agent's ring of source slots holds slots of the longest chunk, rounded up.
        let longest = parts.iter().map(|p| p.1).max().unwrap();
        let slots: Vec<u64> = (a.0.xform_scratch.lock().unwrap().keys())
            .map(|&(slot, _)| slot)
            .collect();
        assert_eq!(slots, [ring_slot(longest)]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_transform_on_a_host_whose_tpus_span_nodes_reads_its_sources_on_its_outputs_node() {
        let sys = tempfile::tempdir().unwrap();
        crate::topology::fake::v5p(sys.path());
        let cpus: Vec<usize> = (Topology::read().nodes().iter())
            .flat_map(|n| n.cpus.clone())
            .collect();
        let cfg = AgentConfig {
            threads_per_node: 2,
            ..AgentConfig::default()
        };
        let a = Agent::with_topology("a", cfg, Topology::read_from(sys.path(), &cpus)).unwrap();
        let want = compressible(4 * CHUNK, 3);
        let (blob, parts) = compressed(&want, CHUNK);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chunks.zst");
        std::fs::write(&path, &blob).unwrap();
        let file = a.register_file(&path, blob.len() as u64, FileMode::default());
        let file = file.unwrap();
        let src = summed_parts(&file, &blob, &parts);
        let pool = a.alloc_pinned(want.len() as u64, want.len() as u64, Some(0), None);
        let pool = pool.unwrap();
        let req = a.request(
            Side::Local(src),
            Side::Local(cut(&pool, CHUNK as u64, false)),
            transforming(Zstd),
        );
        run(req).await.unwrap();
        assert!(bytes_of(&pool) == want);
        let nodes: Vec<Option<u32>> = (a.0.xform_scratch.lock().unwrap().values())
            .map(|ring| ring.mem.node())
            .collect();
        assert_eq!(nodes, [Some(0)]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn zstd_chunks_in_host_memory_decode_into_a_pinned_pool_and_a_peers_over_tcp() {
        let (src, dst) = (small("src"), small("dst"));
        let want = compressible(6 * CHUNK, 2);
        let (blob, parts) = compressed(&want, CHUNK);
        let held = src.register_vec(blob.clone());
        let descs = summed_parts(&held, &blob, &parts);
        let pool = dst.alloc_pinned(want.len() as u64, want.len() as u64, None, None);
        let pool = pool.unwrap();
        let into = DescList(
            (0..6)
                .map(|i| pool.desc((i * CHUNK) as u64, CHUNK as u64))
                .collect(),
        );
        // In this agent's memory.
        let held = dst.register_vec(blob.clone());
        let local = summed_parts(&held, &blob, &parts);
        let req = dst.request(
            Side::Local(local),
            Side::Local(into.clone()),
            transforming(Zstd),
        );
        let report = run(req).await.unwrap();
        assert!(bytes_of(&pool) == want);
        assert_eq!(report.hops.len(), 1, "no hop reads memory into a slot");
        // A peer's grant, over tcp.
        let pool2 = dst
            .alloc_pinned(want.len() as u64, want.len() as u64, None, None)
            .unwrap();
        let into2 = DescList(
            (0..6)
                .map(|i| pool2.desc((i * CHUNK) as u64, CHUNK as u64))
                .collect(),
        );
        let grant = src.expose(&descs, ExposeOpts::read(T)).unwrap();
        let peer = peer_of(&dst, &src, true);
        let req = dst.request(
            Side::Remote(peer, grant),
            Side::Local(into2),
            transforming(Zstd),
        );
        let report = run(req).await.unwrap();
        assert!(bytes_of(&pool2) == want);
        assert_eq!(report.source_bytes, blob.len() as u64);
        let backends: Vec<&str> = report.hops.iter().map(|h| h.backend.as_str()).collect();
        assert_eq!(backends, ["tcp", "transform"]);
        // An agent of this process is read as local memory, not through its grant.
        let grant = src.expose(&descs, ExposeOpts::read(T)).unwrap();
        let peer = peer_of(&dst, &src, false);
        let r = dst.request(
            Side::Remote(peer, grant),
            Side::Local(into),
            transforming(Zstd),
        );
        assert!(matches!(r.err(), Some(Error::Invalid(m)) if m.contains("tcp")));
    }

    #[cfg(feature = "gcs")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn zstd_chunks_of_an_object_decode_into_host_memory() {
        let a = small("a");
        let want = compressible(4 * CHUNK + 5, 3);
        let (blob, parts) = compressed(&want, CHUNK);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("object.zst");
        std::fs::write(&path, &blob).unwrap();
        let object = a
            .register_object(path.to_str().unwrap(), None)
            .await
            .unwrap();
        let src = summed_parts(&object, &blob, &parts);
        let into = a.register_vec(vec![0; want.len()]);
        let req = a.request(
            Side::Local(src),
            Side::Local(cut(&into, CHUNK as u64, false)),
            transforming(Zstd),
        );
        let report = run(req).await.unwrap();
        assert!(bytes_of(&into) == want);
        assert_eq!(report.hops[0].backend, "object");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_corrupt_compressed_chunk_fails_the_request_naming_the_descriptor() {
        let a = small("a");
        let want = compressible(5 * CHUNK, 4);
        let (blob, parts) = compressed(&want, CHUNK);
        let at = |i: usize| parts[i].0 as usize;
        let held = a.register_vec(blob.clone());
        let sums = summed_parts(&held, &blob, &parts);
        let dst = |a: &Agent| {
            let into = a.register_vec(vec![0; want.len()]);
            let descs = cut(&into, CHUNK as u64, false);
            (into, descs)
        };
        // A chunk whose bytes are not the ones its CRC-32C is of: the transform never sees it.
        let mut flipped = blob.clone();
        flipped[at(2) + 3] ^= 0xff;
        let held = a.register_vec(flipped);
        let bad = DescList(
            sums.0
                .iter()
                .map(|d| Desc {
                    region: held.id(),
                    ..*d
                })
                .collect(),
        );
        let (_into, descs) = dst(&a);
        let got = run(a.request(Side::Local(bad), Side::Local(descs), transforming(Zstd))).await;
        match got {
            Err(Error::Integrity { desc: 2, .. }) => {}
            other => panic!("{other:?}"),
        }
        // A chunk that is not a zstd frame, with no sum to give it away: the transform fails.
        let mut garbage = blob.clone();
        garbage[at(3)..at(3) + parts[3].1 as usize].fill(0xaa);
        let held = a.register_vec(garbage);
        let unsummed = DescList(parts.iter().map(|&(o, n)| held.desc(o, n)).collect());
        let (into, descs) = dst(&a);
        let got = run(a.request(
            Side::Local(unsummed),
            Side::Local(descs),
            transforming(Zstd),
        ))
        .await;
        match got {
            Err(Error::Transform { desc: 3, .. }) => {}
            other => panic!("{other:?}"),
        }
        assert_ne!(bytes_of(&into), want);
        // A destination descriptor of another length than the frame decodes to.
        let held = a.register_vec(blob.clone());
        let src = summed_parts(&held, &blob, &parts);
        let into = a.register_vec(vec![0; want.len() + 1]);
        let lens = [CHUNK, CHUNK, CHUNK, CHUNK + 1, CHUNK];
        let mut at = 0;
        let mut descs = Vec::new();
        for n in lens {
            descs.push(into.desc(at, n as u64));
            at += n as u64;
        }
        let got = run(a.request(
            Side::Local(src),
            Side::Local(DescList(descs)),
            transforming(Zstd),
        ))
        .await;
        match got {
            Err(Error::Transform { desc: 3, msg }) => assert!(msg.contains("decodes to"), "{msg}"),
            other => panic!("{other:?}"),
        }
    }

    /// Keeps the high byte of each little-endian u16 of its input.
    #[derive(Debug)]
    struct Truncate;

    impl Transform for Truncate {
        fn apply(
            &self,
            _: usize,
            input: &[u8],
            output: &mut [u8],
        ) -> std::result::Result<(), TransformError> {
            if input.len() != 2 * output.len() {
                return Err(format!("{} bytes into {}", input.len(), output.len()).into());
            }
            for (o, w) in output.iter_mut().zip(input.as_chunks::<2>().0) {
                *o = w[1];
            }
            Ok(())
        }
    }

    /// Widens each byte of its input to a little-endian u16, and counts its calls at once.
    #[derive(Debug, Default)]
    struct Widen {
        active: AtomicUsize,
        most: AtomicUsize,
    }

    impl Transform for Arc<Widen> {
        fn apply(
            &self,
            _: usize,
            input: &[u8],
            output: &mut [u8],
        ) -> std::result::Result<(), TransformError> {
            let now = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.most.fetch_max(now, Ordering::SeqCst);
            for (w, b) in output.as_chunks_mut::<2>().0.iter_mut().zip(input) {
                w.copy_from_slice(&u16::from(*b).to_le_bytes());
            }
            self.active.fetch_sub(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_transform_into_a_shorter_output_fills_slots_sized_for_the_longest_input() {
        let a = small("a");
        // 24 descriptors of 2 to 5 KiB, more than the ring of source slots holds.
        let lens: Vec<usize> = (0..24).map(|i| 2048 + 128 * (i % 24)).collect();
        let words = pattern(lens.iter().sum::<usize>(), 5);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("words.bin");
        std::fs::write(&path, &words).unwrap();
        let file = a.register_file(&path, words.len() as u64, FileMode::default());
        let file = file.unwrap();
        let mut at = 0;
        let descs: Vec<Desc> = (lens.iter())
            .map(|&n| {
                at += n as u64;
                file.desc(at - n as u64, n as u64)
            })
            .collect();
        let into = a.register_vec(vec![0; words.len() / 2]);
        let mut out = 0;
        let dsts: Vec<Desc> = (lens.iter())
            .map(|&n| {
                out += n as u64 / 2;
                into.desc(out - n as u64 / 2, n as u64 / 2)
            })
            .collect();
        let req = a.request(
            Side::Local(DescList(descs)),
            Side::Local(DescList(dsts)),
            transforming(Truncate),
        );
        let report = run(req).await.unwrap();
        let want: Vec<u8> = words.as_chunks::<2>().0.iter().map(|w| w[1]).collect();
        assert!(bytes_of(&into) == want);
        assert_eq!(report.source_bytes, 2 * report.bytes);
        let slots: Vec<u64> = (a.0.xform_scratch.lock().unwrap().keys())
            .map(|&(slot, _)| slot)
            .collect();
        assert_eq!(slots, [ring_slot(*lens.iter().max().unwrap() as u64)]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_transform_into_a_longer_output_lands_in_device_memory_checked_by_its_sums() {
        let lens: Vec<usize> = (0..12).map(|i| 1024 + 512 * (i % 3)).collect();
        let total: usize = lens.iter().sum();
        let (a, hbm, _dev) = with_device("a", 2 * total);
        let bytes = pattern(total, 6);
        let held = a.register_vec(bytes.clone());
        let widened: Vec<u8> = bytes.iter().flat_map(|&b| [b, 0]).collect();
        let mut at = 0;
        let (mut srcs, mut dsts, mut wrong) = (Vec::new(), Vec::new(), Vec::new());
        for &n in &lens {
            srcs.push(held.desc(at as u64, n as u64));
            let part = &widened[2 * at..2 * (at + n)];
            let sum = device_sum(part, (2 * at) as u64);
            dsts.push(Desc {
                sum: Some(sum),
                ..hbm.desc((2 * at) as u64, (2 * n) as u64)
            });
            wrong.push(Desc {
                sum: Some(Sum::Device([1, 2])),
                ..dsts[dsts.len() - 1]
            });
            at += n;
        }
        let (srcs, dsts) = (DescList(srcs), DescList(dsts));
        let widen = Arc::new(Widen::default());
        let req = a.request(
            Side::Local(srcs.clone()),
            Side::Local(dsts.clone()),
            transforming(widen.clone()),
        );
        let report = run(req).await.unwrap();
        assert!(device_bytes(&hbm)[..2 * total] == widened);
        let backends: Vec<&str> = report.hops.iter().map(|h| h.backend.as_str()).collect();
        assert_eq!(backends, ["transform", "dev"]);
        assert_eq!(report.bytes, (2 * total) as u64);
        // At most as many transforms at once as the node's workers.
        assert!(widen.most.load(Ordering::SeqCst) <= 2);
        // A sum that is not the output's fails the request, naming the descriptor.
        let req = a.request(
            Side::Local(srcs.clone()),
            Side::Local(DescList(wrong.clone())),
            transforming(widen.clone()),
        );
        match run(req).await {
            Err(Error::Integrity {
                desc,
                expected: Sum::Device([1, 2]),
                ..
            }) => assert!(desc < 12),
            other => panic!("{other:?}"),
        }
        // Deferred, it is reported.
        let mut opts = transforming(widen);
        opts.verify = Verify::Deferred;
        let req = a.request(Side::Local(srcs), Side::Local(DescList(wrong)), opts);
        let report = run(req).await.unwrap();
        assert_eq!(report.mismatches().len(), 12);
        let landed: Vec<Sum> = report.sums.iter().map(|s| s.got).collect();
        let right: Vec<Option<Sum>> = dsts.0.iter().map(|d| d.sum).collect();
        assert_eq!(landed.iter().map(|s| Some(*s)).collect::<Vec<_>>(), right);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_destinations_crc_is_checked_after_the_transform_or_deferred_and_reported() {
        let a = small("a");
        let want = compressible(3 * CHUNK, 7);
        let (blob, parts) = compressed(&want, CHUNK);
        let held = a.register_vec(blob.clone());
        let src = summed_parts(&held, &blob, &parts);
        let into = a.register_vec(vec![0; want.len()]);
        let mut dst = cut(&into, CHUNK as u64, false);
        for (i, d) in dst.0.iter_mut().enumerate() {
            let part = &want[i * CHUNK..(i + 1) * CHUNK];
            d.sum = Some(if i == 1 { Sum::Crc32c(9) } else { crc(part) });
        }
        let go = |verify: Verify, src: DescList| {
            let mut opts = transforming(Zstd);
            opts.verify = verify;
            a.request(Side::Local(src), Side::Local(dst.clone()), opts)
        };
        match run(go(Verify::Sums, src.clone())).await {
            Err(Error::Integrity {
                desc: 1,
                expected: Sum::Crc32c(9),
                got,
            }) => {
                assert_eq!(got, crc(&want[CHUNK..2 * CHUNK]));
            }
            other => panic!("{other:?}"),
        }
        let report = run(go(Verify::Deferred, src.clone())).await.unwrap();
        assert_eq!(report.sums.len(), 3);
        let differs = LandedSum {
            desc: 1,
            got: crc(&want[CHUNK..2 * CHUNK]),
            expected: Some(Sum::Crc32c(9)),
        };
        assert_eq!(report.mismatches(), vec![differs]);
        assert!(bytes_of(&into) == want);
        // The source's CRC-32C is checked before the transform even when the rest is deferred.
        let mut flipped = blob.clone();
        flipped[parts[0].0 as usize + 3] ^= 1;
        let held = a.register_vec(flipped);
        let bad = DescList(
            src.0
                .iter()
                .map(|d| Desc {
                    region: held.id(),
                    ..*d
                })
                .collect(),
        );
        let got = run(go(Verify::Deferred, bad)).await;
        assert!(
            matches!(got, Err(Error::Integrity { desc: 0, .. })),
            "{got:?}"
        );
    }

    /// Copies its input, holding each call until `open`.
    #[derive(Debug, Default)]
    struct Gated {
        open: AtomicBool,
        started: AtomicUsize,
    }

    impl Transform for Arc<Gated> {
        fn apply(
            &self,
            _: usize,
            input: &[u8],
            output: &mut [u8],
        ) -> std::result::Result<(), TransformError> {
            self.started.fetch_add(1, Ordering::SeqCst);
            while !self.open.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
            output.copy_from_slice(input);
            Ok(())
        }
    }

    /// A request of `n` descriptors of 4 KiB read from a file through `gate`, and its source's
    /// bytes.
    fn gated_read(a: &Agent, n: usize, gate: &Arc<Gated>, timeout: Duration) -> (Req, Vec<u8>) {
        let bytes = pattern(n * 4096, 8);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("src.bin");
        std::fs::write(&path, &bytes).unwrap();
        let file = a.register_file(&path, bytes.len() as u64, FileMode::default());
        let file = file.unwrap();
        let descs = (0..n).map(|i| file.desc(i as u64 * 4096, 4096));
        let into = a.register_vec(vec![0; bytes.len()]);
        let mut opts = transforming(gate.clone());
        opts.timeout = timeout;
        let req = a.request(
            Side::Local(DescList(descs.collect())),
            Side::Local(cut(&into, 4096, false)),
            opts,
        );
        (req.unwrap(), bytes)
    }

    /// Waits until `gate` has been called, with no bound on the time but the test's.
    async fn started(gate: &Gated) {
        while gate.started.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cancelled_request_ends_once_its_running_transforms_have_and_starts_no_more() {
        let a = small("a");
        let gate = Arc::new(Gated::default());
        let (req, bytes) = gated_read(&a, 40, &gate, T);
        let posted = req.post().unwrap();
        started(&gate).await;
        posted.cancel();
        // The request has seen the cancel by then: it halts what has not started.
        tokio::time::sleep(Duration::from_millis(200)).await;
        gate.open.store(true, Ordering::SeqCst);
        assert!(matches!(posted.done().await, Err(Error::Cancelled)));
        let started = gate.started.load(Ordering::SeqCst);
        // Only the descriptors that held a slot of the ring while the gate was closed started.
        assert!(started < 40, "{started}");
        // The same request posted again, its gate open, moves every descriptor.
        let report = req.post().unwrap().done().await.unwrap();
        assert_eq!(report.bytes, bytes.len() as u64);
        assert_eq!(gate.started.load(Ordering::SeqCst), started + 40);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_request_past_its_deadline_fails_once_its_running_transforms_end_and_starts_no_more()
    {
        let a = small("a");
        let gate = Arc::new(Gated::default());
        let (req, _) = gated_read(&a, 40, &gate, Duration::from_millis(200));
        let posted = req.post().unwrap();
        started(&gate).await;
        // Twice the deadline, for the request to have failed what waits for a slot.
        tokio::time::sleep(Duration::from_millis(400)).await;
        gate.open.store(true, Ordering::SeqCst);
        assert!(matches!(posted.done().await, Err(Error::Deadline)));
        assert!(gate.started.load(Ordering::SeqCst) < 40);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_request_with_a_transform_it_cannot_serve_is_refused() {
        let (a, hbm, _dev) = with_device("a", 8192);
        let from = a.register_vec(pattern(8192, 9));
        let into = a.register_vec(vec![0; 8192]);
        let refused = |r: Result<Req>, what: &str| match r {
            Err(Error::Invalid(m)) => assert!(m.contains(what), "{m}"),
            r => panic!("{:?}", r.err()),
        };
        let one = |r: &Region| DescList(vec![r.desc(0, 4096)]);
        let two = |r: &Region| DescList(vec![r.desc(0, 4096), r.desc(4096, 4096)]);
        // Descriptors pair by index, so their counts agree.
        let r = a.request(
            Side::Local(two(&from)),
            Side::Local(one(&into)),
            transforming(Zstd),
        );
        refused(r, "pairs descriptors by index");
        // A descriptor is taken whole, so it fits a chunk.
        let mut opts = transforming(Truncate);
        opts.chunk_bytes = Some(4096);
        let big = DescList(vec![from.desc(0, 8192)]);
        let r = a.request(
            Side::Local(big),
            Side::Local(DescList(vec![into.desc(0, 4096)])),
            opts,
        );
        refused(r, "larger than the request's chunks");
        // The destination is memory the transform writes: not a device's source, nor a ring
        // named where nothing moves through one, nor a notification.
        let r = a.request(
            Side::Local(one(&hbm)),
            Side::Local(one(&into)),
            transforming(Zstd),
        );
        refused(r, "source is host memory");
        let ring = a.alloc_pinned(4096, 4096, None, None).unwrap();
        let mut opts = transforming(Zstd);
        opts.ring = Some(ring.id());
        let r = a.request(Side::Local(one(&from)), Side::Local(one(&into)), opts);
        refused(r, "a ring is named");
        let mut opts = transforming(Zstd);
        opts.notify = Some(vec![1]);
        let r = a.request(Side::Local(one(&from)), Side::Local(one(&into)), opts);
        refused(r, "tells no peer");
        let r = a.request(
            Side::Local(one(&from)),
            Side::Local(one(&into)),
            transforming(Zstd),
        );
        assert!(r.is_ok());
    }
}
