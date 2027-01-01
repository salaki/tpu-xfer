//! A read of copies ([`super::Side::Copies`]): several copies of the same descriptors, each the
//! grants of one or more peers that each hold a part, each descriptor read whole from the part
//! that holds it within one copy, over tcp or, of a part of this process, in process; the copies
//! (sources) sharing the descriptors as each serves, and a descriptor read again from another
//! copy once its copy fails or it lands corrupt.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::future::{AbortHandle, BoxFuture};
use futures::stream::{FuturesUnordered, StreamExt};
use tokio::sync::{mpsc, watch};
use tokio::time::Instant;

use super::{
    cancelled, check_device_sums, check_grant, checkable, kind_of, lens, local_agent, process,
    sums_of, ArmCheck, Claimed, DescList, Grant, Inner, Lending, Moves, Peer, ReqOpts, Result, Sum,
    SumCheck, Verify,
};
use crate::backend::{Backend, MemKind, Move, Pair, Progress, Source, Span};
use crate::sums::CrcTime;
use crate::tcp::Watched;
use crate::Error;

/// What the reason of a source failed for a stall begins with ([`SourceReport::failed`]).
pub(crate) const STALL: &str = "landed nothing in";

/// The fewest descriptors a read of copies keeps in flight from one source (copy) at once, across
/// its parts, whatever their bytes: the next one is asked for while the last one lands.
pub const COPIES_IN_FLIGHT: usize = 2;

/// The bytes a read of copies has in flight from one source at once, across its parts, past its
/// first [`COPIES_IN_FLIGHT`] descriptors: the source is given another descriptor while its bytes
/// in flight and the descriptor's stay within them. A source's rate is at most these bytes over a
/// descriptor's time from going out to landing, tens of ms between two serving v5p hosts, so they
/// cover about 100 ms of a host's line rate (about 19 GB/s): 28 descriptors of 75 MB at once. At
/// 320 MiB, 4 of them, a relay read a host copy at 10-11.5 GB/s a host, where the chunk
/// transport, with 6.8 GB in flight, carried 18-19 between the same hosts.
pub const COPIES_IN_FLIGHT_BYTES: u64 = 2 << 30;

/// The descriptors of `len` bytes each that a read of copies has in flight from one source at
/// once: as many as [`COPIES_IN_FLIGHT_BYTES`] hold, and at least [`COPIES_IN_FLIGHT`].
pub fn copies_in_flight(len: u64) -> usize {
    (COPIES_IN_FLIGHT_BYTES / len.max(1)).max(COPIES_IN_FLIGHT as u64) as usize
}

/// The descriptors of `len` bytes each that a source of a read of copies that watches its arms
/// ([`Peer::arm_watch`]) keeps armed and not yet read, of any of the reader's, at most: twice
/// what the reader takes from it at once ([`copies_in_flight`]), so that the next ones are armed
/// while those land. A reader that waits for one arm at a time reads only its first pending
/// descriptors, `copies_armed` of its largest descriptor's length per source, in order, and its
/// sources arm only those.
pub fn copies_armed(len: u64) -> usize {
    2 * copies_in_flight(len)
}

/// What a read of copies ([`super::Side::Copies`]) has read from one of its sources.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SourceReport {
    /// The source's name: the peer's of its first part.
    pub peer: String,
    /// The descriptors landed and checked from the source, and their bytes.
    pub descs: usize,
    pub bytes: u64,
    /// Why the request read the source no more, if one of its parts failed: a read's error, a
    /// descriptor landed corrupt (`corrupt descriptor i`), or a stall ([`ReqOpts::source_stall`]).
    /// Of a source of more than one part, prefixed by the failed part's peer: `peer: reason`.
    pub failed: Option<String>,
}

/// A descriptor of a read of copies that landed from `source`, the name of the peer of the part
/// that held it, with sum `got` rather than `expected`: the destination's sum, else the grants',
/// else the one its source armed it with. Or, of a descriptor neither the destination nor the
/// grants have a sum of, a source that armed it with `got` where the sum that won
/// ([`CopiesState::armed_sums`]) is `expected`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Corrupt {
    pub source: String,
    pub desc: usize,
    pub expected: Sum,
    pub got: Sum,
}

/// How far a post of a read of copies has got ([`super::Posted::copies`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopiesState {
    /// Per descriptor of the copies, whether the destination holds it, checked: landed, or held
    /// from the start ([`ReqOpts::have`]).
    pub landed: Vec<bool>,
    /// Per descriptor, the source it landed from, by its index in the request's order; `None`
    /// until it has landed, and of one held from the start.
    pub from: Vec<Option<usize>>,
    /// Per descriptor, once it has landed, the sum the source it landed from armed it with, if
    /// it armed it with one ([`crate::Agent::landed_summed`]). A device checksum of a descriptor
    /// landed in host memory is not checked: the caller checks it once the bytes are in device
    /// memory.
    ///
    /// Of a descriptor that neither the destination nor the grants have a sum of, the sources'
    /// arm-time sums are compared as it lands: the sum of the source it landed from, which its
    /// bytes matched (of a CRC-32C, checked unless the agent takes no CRC at land), against those
    /// the other live sources were seen to arm it with. The sum the most of them armed it with
    /// wins, of a tie the earliest source's in the request's order; each source that armed it
    /// with another fails, recorded in [`Self::corrupt`] against the winning sum, and if the
    /// source it landed from is one, it is read again from another. A source seen to arm it only
    /// after it landed is not compared.
    pub armed_sums: Vec<Option<Sum>>,
    /// Per descriptor, once it has landed, the CRC-32C of its bytes as they landed, whatever
    /// its own sum: over tcp taken of each stripe as it lands, in process of the copy once it has
    /// ended. A caller arms its own grant of the bytes with it ([`crate::Agent::landed_summed`])
    /// where their sum is a device checksum, which host memory cannot be checked against. None
    /// of any descriptor if the agent takes no CRC at land ([`crate::AgentConfig::chunk_crc`]).
    pub landed_crcs: Vec<Option<u32>>,
    /// Per source, in the request's order.
    pub sources: Vec<SourceReport>,
    /// Each descriptor that landed corrupt, in the order they landed.
    pub corrupt: Vec<Corrupt>,
}

/// The state of a post of a read of copies as it changes ([`super::Posted::copies_watch`]).
#[derive(Clone)]
pub struct CopiesWatch(pub(super) watch::Receiver<CopiesState>);

impl CopiesWatch {
    /// The state now, which a later [`Self::changed`] waits for a change of.
    pub fn state(&mut self) -> CopiesState {
        self.0.borrow_and_update().clone()
    }

    /// Resolves once the state has changed since [`Self::state`] last read it, or since the
    /// post if it has not: true; false once the request has ended and every change has been
    /// read, after which the state changes no more.
    pub async fn changed(&mut self) -> bool {
        self.0.changed().await.is_ok()
    }
}

/// A read of copies as planned: its sources, and per descriptor its destination, the sum it is
/// checked against and whether the destination holds it already; and its largest descriptor's
/// bytes.
pub(super) struct Copies {
    sources: Vec<Arc<CopySource>>,
    /// What a source added to a post must match.
    shape: Shape,
    to: Vec<Span>,
    largest: u64,
    sums: Vec<Option<Sum>>,
    have: Vec<bool>,
    backend: Arc<dyn Backend>,
    verify: Verify,
    stall: Option<Duration>,
    /// Whether each descriptor's CRC-32C is taken as it lands and checked
    /// ([`crate::AgentConfig::chunk_crc`]).
    crc: bool,
}

/// Per descriptor of a copy, its length and the grants' sum.
type Shape = Vec<(u64, Option<Sum>)>;

/// The parts of a source as a post reads them, each of this process's with its grant's read
/// taken (`None` of another's and of one that refuses it), and the refusals with their parts'
/// indices.
type Parts = (Vec<Option<Arc<Local>>>, Vec<(usize, Error)>);

/// A source of a read of copies, a copy: its name, the first part's peer's; its parts; and per
/// descriptor, the part that holds it and its index in that part's grant.
struct CopySource {
    peer: String,
    parts: Vec<CopyPart>,
    descs: Vec<(usize, usize)>,
}

/// A part of a copy: its peer and grant, and the address of the peer's data server, of a part of
/// another process; `None` of a part of this process, which is read in process. A part is
/// watched for its arms, every pending descriptor at once, if it is of this process or its peer
/// answers watches ([`Peer::arm_watch`]); else each of the descriptors ahead is waited for.
struct CopyPart {
    peer: Peer,
    grant: Grant,
    addr: Option<String>,
    watched: bool,
}

/// A part of this process's as a post of a read of copies reads it: its agent, and the read of
/// its grant the post has taken ([`Inner::claim_read`]).
struct Local {
    agent: Arc<Inner>,
    claimed: Claimed,
}

impl Local {
    /// Resolves once descriptor `i` of the part's grant, `grant`, is armed, with the sum it was
    /// armed with: at once, of a grant not pending; `Revoked` if the grant ends first.
    async fn armed(&self, grant: &Grant, i: usize) -> Result<Option<Sum>> {
        let Claimed::Pending(_, landed) = &self.claimed else {
            return Ok(None);
        };
        let mut landed = landed.clone();
        let marked = landed.wait_for(|l| l[i]).await;
        marked.map(drop).map_err(|_| Error::Revoked)?;
        let grants = self.agent.grants.lock().unwrap();
        let rec = grants.get(&grant.id);
        let rec = rec.filter(|r| crate::tcp::same(&r.token, &grant.token));
        let p = rec.ok_or(Error::Revoked)?.pending.as_ref();
        let p = p.expect("claimed as a pending grant");
        // Withdrawn since it was marked: no sum is known, and a read of it waits again.
        Ok(p.armed[i].as_ref().and_then(|a| a.lending.sum))
    }

    /// Resolves once any of descriptors `idx` of the part's grant, `grant`, is armed: each armed
    /// then, by its position in `idx`, with the sum it was armed with; every one at once, of a
    /// grant not pending; `Revoked` if the grant ends first.
    async fn armed_any(&self, grant: &Grant, idx: &[usize]) -> Result<Vec<(usize, Option<Sum>)>> {
        let Claimed::Pending(_, landed) = &self.claimed else {
            return Ok((0..idx.len()).map(|k| (k, None)).collect());
        };
        let mut landed = landed.clone();
        let marked = landed.wait_for(|l| idx.iter().any(|&i| l[i])).await;
        marked.map(drop).map_err(|_| Error::Revoked)?;
        let grants = self.agent.grants.lock().unwrap();
        let rec = grants.get(&grant.id);
        let rec = rec.filter(|r| crate::tcp::same(&r.token, &grant.token));
        let p = rec.ok_or(Error::Revoked)?.pending.as_ref();
        let p = p.expect("claimed as a pending grant");
        let armed = |(k, &i): (usize, &usize)| p.armed[i].as_ref().map(|a| (k, a.lending.sum));
        Ok(idx.iter().enumerate().filter_map(armed).collect())
    }

    /// Takes descriptor `i` of the part's grant for a copy of it, as a pull of it over tcp would
    /// take its arm's use: its span, and of a pending grant what lends it, held until the copy
    /// has ended. `None`, taking nothing, if it is not armed; `Revoked` once the grant has ended.
    fn take(&self, grant: &Grant, i: usize) -> Result<Option<(Span, Option<Arc<Lending>>)>> {
        let spans = match &self.claimed {
            Claimed::Whole(spans) => spans,
            Claimed::Pending(..) => {
                let lent = self.agent.take_armed(grant, i..i + 1)?;
                return Ok(lent.map(|mut l| {
                    let l = l.remove(0);
                    (l.span.clone(), Some(l))
                }));
            }
        };
        if self.agent.data.is_none() {
            // The post's one read of the grant was counted as it was claimed; the grant need
            // only still be live.
            let grants = self.agent.grants.lock().unwrap();
            let rec = grants.get(&grant.id);
            let rec = rec.filter(|r| crate::tcp::same(&r.token, &grant.token));
            let live = rec.and_then(|r| r.unarmed);
            if !live.is_some_and(|(_, deadline)| deadline > Instant::now()) {
                return Err(Error::Revoked);
            }
        }
        self.agent.take_arms(grant, i..i + 1)?;
        Ok(Some((spans[i].clone(), None)))
    }
}

impl Copies {
    /// The state of a post of the read before it has read anything.
    pub(super) fn state(&self) -> CopiesState {
        let sources = (self.sources.iter())
            .map(|s| SourceReport {
                peer: s.peer.clone(),
                descs: 0,
                bytes: 0,
                failed: None,
            })
            .collect();
        CopiesState {
            landed: self.have.clone(),
            from: vec![None; self.have.len()],
            armed_sums: vec![None; self.have.len()],
            landed_crcs: vec![None; self.have.len()],
            sources,
            corrupt: Vec::new(),
        }
    }
}

impl Inner {
    /// A read of copies from `sources`, each a copy: the grants of peers, of this process or
    /// others, their descriptors in order the copy's, every copy's the same count, lengths and
    /// sums. Into `d`, host memory cut as the copies are.
    pub(super) fn copies(
        &self,
        sources: Vec<Vec<(Peer, Grant)>>,
        d: DescList,
        opts: &ReqOpts,
    ) -> Result<Copies> {
        if sources.is_empty() {
            return Err(Error::Invalid("a read of copies from no source".into()));
        }
        let mut planned: Vec<Arc<CopySource>> = Vec::with_capacity(sources.len());
        // Per descriptor of the first copy, its length and the grants' sum.
        let mut first = Shape::new();
        for parts in &sources {
            let (copy, descs) = plan_copy(parts)?;
            match planned.first() {
                None => first = descs,
                Some(c0) if descs != first => {
                    return Err(Error::Invalid(format!(
                        "{}'s grants are not a copy of {}'s: their descriptors' count, lengths or \
                         sums differ",
                        copy.peer, c0.peer
                    )));
                }
                Some(_) => {}
            }
            planned.push(Arc::new(copy));
        }
        let to = self.resolve_writable(&d)?;
        let kind = kind_of(&to);
        if !kind.is_host() {
            return Err(Error::Invalid(format!(
                "a read of copies lands in host memory, not {}",
                kind.name()
            )));
        }
        if lens(&to) != first.iter().map(|&(len, _)| len).collect::<Vec<_>>() {
            return Err(Error::Invalid(
                "the destination of a read of copies is not cut as its copies are".into(),
            ));
        }
        let n = to.len();
        let mut have = vec![false; n];
        for &i in &opts.have {
            if i >= n {
                return Err(Error::Invalid(format!("descriptor {i} held, of {n}")));
            }
            have[i] = true;
        }
        if opts.notify.is_some() {
            return Err(Error::Invalid("a read of copies notifies no peer".into()));
        }
        let sums: Vec<Option<Sum>> = (sums_of(&d.0).into_iter().zip(&first))
            .map(|(d, &(_, sum))| d.or(sum))
            .collect();
        check_device_sums(kind, sums.iter().flatten(), opts.verify)?;
        Ok(Copies {
            sources: planned,
            largest: first.iter().map(|&(len, _)| len).max().unwrap_or(0),
            shape: first,
            to,
            sums,
            have,
            backend: self.backend(Pair::Read(MemKind::Host, kind))?,
            verify: opts.verify,
            stall: opts.source_stall,
            crc: self.chunk_crc,
        })
    }

    /// Runs a post of read of copies `c` until each descriptor it does not hold has landed and
    /// checked, every source has failed, `deadline` or `cancel`, and tells `io`'s state of each
    /// change, failing each source its caller fails and taking each it adds as they come: the
    /// bytes it read. Every read has ended when this returns. Takes a read of the grant of each
    /// part of this process first; a source one of whose grants refuses it fails.
    pub(super) async fn run_copies(
        &self,
        c: &Copies,
        deadline: Instant,
        progress: Arc<Progress>,
        cancel: &mut watch::Receiver<bool>,
        io: CopiesIo,
    ) -> Result<u64> {
        let pending: BTreeSet<usize> = (0..c.to.len()).filter(|&i| !c.have[i]).collect();
        let bytes = pending.iter().map(|&i| c.to[i].len()).sum();
        let mut local = Vec::with_capacity(c.sources.len());
        let mut refused = Vec::new();
        for (k, s) in c.sources.iter().enumerate() {
            let (parts, errs) = self.claim_parts(s);
            local.push(parts);
            refused.extend(errs.into_iter().map(|(j, e)| (k, j, e)));
        }
        let mut run = Run {
            agent: self,
            c,
            deadline,
            left: pending.len(),
            pending,
            sources: c.sources.clone(),
            srcs: c.sources.iter().map(|s| Live::new(s.parts.len())).collect(),
            local,
            events: FuturesUnordered::new(),
            state: io.state,
            progress,
            lost: None,
            fails: io.fails,
            added: io.added,
            adds: io.adds,
        };
        for (k, j, e) in refused {
            run.fail(k, Some(j), e.to_string(), None);
        }
        run.run(cancel).await.map(|()| bytes)
    }

    /// Takes a read of the grant of each part of `s` that is of this process: each part as the
    /// post reads it, `None` of a part of another process and of one whose grant refuses it,
    /// which is returned with its index.
    fn claim_parts(&self, s: &CopySource) -> Parts {
        let mut parts = Vec::with_capacity(s.parts.len());
        let mut refused = Vec::new();
        for (j, p) in s.parts.iter().enumerate() {
            if p.addr.is_some() {
                parts.push(None);
                continue;
            }
            let claimed = local_agent(&p.peer).and_then(|agent| {
                let claimed = agent.claim_read(&p.grant)?;
                Ok(Arc::new(Local { agent, claimed }))
            });
            match claimed {
                Ok(l) => parts.push(Some(l)),
                Err(e) => {
                    refused.push((j, e));
                    parts.push(None);
                }
            }
        }
        (parts, refused)
    }
}

/// A source of a read of copies as planned from `parts`, its peers' grants, and per descriptor
/// its length and the grants' sum.
fn plan_copy(parts: &[(Peer, Grant)]) -> Result<(CopySource, Shape)> {
    let Some((p0, _)) = parts.first() else {
        return Err(Error::Invalid(
            "a read of copies from a copy of no parts".into(),
        ));
    };
    let mut copy = CopySource {
        peer: p0.name.clone(),
        parts: Vec::with_capacity(parts.len()),
        descs: Vec::new(),
    };
    let mut descs = Vec::new();
    for (peer, g) in parts {
        check_grant(peer, g, false)?;
        let addr = if peer.process == process() {
            None
        } else {
            let addr = (peer.data.clone())
                .ok_or_else(|| Error::Invalid(format!("{} serves no reads", peer.name)))?;
            Some(addr)
        };
        for (i, x) in g.descs.iter().enumerate() {
            copy.descs.push((copy.parts.len(), i));
            descs.push((x.len, x.sum));
        }
        let watched = addr.is_none() || peer.arm_watch;
        copy.parts.push(CopyPart {
            peer: peer.clone(),
            grant: g.clone(),
            addr,
            watched,
        });
    }
    Ok((copy, descs))
}

/// Where the callers of a post of a read of copies add sources to it as it runs
/// ([`super::Posted::add_source`]).
pub(super) struct Adds {
    shape: Shape,
    queue: mpsc::UnboundedSender<CopySource>,
    gate: Mutex<Gate>,
}

/// The sources a post has been given, and whether it still takes more: the run closes it, under
/// the lock, as it decides to end, so that a source is either added to a post that reads it or
/// refused.
struct Gate {
    sources: usize,
    open: bool,
}

/// The sources added to a post, in the order they were added, as its run takes them.
type Added = mpsc::UnboundedReceiver<CopySource>;

impl Adds {
    fn new(c: &Copies) -> (Arc<Adds>, Added) {
        let (queue, added) = mpsc::unbounded_channel();
        let gate = Mutex::new(Gate {
            sources: c.sources.len(),
            open: true,
        });
        let adds = Adds {
            shape: c.shape.clone(),
            queue,
            gate,
        };
        (Arc::new(adds), added)
    }

    /// The sources the post has, those it was given and those added since.
    pub(super) fn sources(&self) -> usize {
        self.gate.lock().unwrap().sources
    }

    pub(super) fn add(&self, copy: &[(Peer, Grant)]) -> Result<usize> {
        let (copy, descs) = plan_copy(copy)?;
        if descs != self.shape {
            return Err(Error::Invalid(format!(
                "{}'s grants are not a copy of the request's: their descriptors' count, lengths \
                 or sums differ",
                copy.peer
            )));
        }
        let mut gate = self.gate.lock().unwrap();
        if !gate.open {
            return Err(Error::Invalid(
                "a source is added to a read of copies that has ended".into(),
            ));
        }
        self.queue
            .send(copy)
            .expect("a post's run holds the queue while its gate is open");
        gate.sources += 1;
        Ok(gate.sources - 1)
    }
}

/// What a post of a read of copies shares with its caller as it runs: the state it tells, the
/// sources the caller fails and adds.
pub(super) struct CopiesIo {
    state: watch::Sender<CopiesState>,
    fails: Fails,
    added: Added,
    adds: Arc<Adds>,
}

impl Copies {
    /// A post's [`CopiesIo`], and the ends of it its caller keeps: the state it watches, and
    /// where it fails and adds sources.
    pub(super) fn io(&self) -> (CopiesIo, CopiesCaller) {
        let (tx, state) = watch::channel(self.state());
        let (fail, fails) = mpsc::unbounded_channel();
        let (adds, added) = Adds::new(self);
        let io = CopiesIo {
            state: tx,
            fails,
            added,
            adds: adds.clone(),
        };
        (io, CopiesCaller { state, fail, adds })
    }
}

/// A post's [`CopiesIo`] as its caller holds it.
#[derive(Clone)]
pub(super) struct CopiesCaller {
    pub(super) state: watch::Receiver<CopiesState>,
    pub(super) fail: mpsc::UnboundedSender<(usize, String)>,
    pub(super) adds: Arc<Adds>,
}

/// A source of a post of a read of copies as it runs.
struct Live {
    /// The descriptors in flight from the source, from any of its parts, and their bytes.
    in_flight: Vec<usize>,
    in_flight_bytes: u64,
    /// The bytes landed from the source, and the time it had descriptors in flight up to its
    /// last landing.
    landed_bytes: u64,
    busy: Duration,
    /// While the source has descriptors in flight: its last landing, or the first of them going
    /// out if none has landed since.
    since: Option<Instant>,
    /// The same per part, of the part's descriptors in flight and landings: when the part
    /// stalls.
    part_since: Vec<Option<Instant>>,
    /// When each descriptor in flight went out, and the longest a landing from the source took
    /// from its going out.
    sent: HashMap<usize, Instant>,
    slowest: Duration,
    /// The descriptors the source was seen to have armed, with the sum each was armed with, its
    /// waits for the arms of others, and per part its watch of them, if one is out.
    armed: HashMap<usize, Option<Sum>>,
    waits: HashMap<usize, AbortHandle>,
    watches: Vec<Option<AbortHandle>>,
    failed: bool,
    /// Set once the source fails or the request stops: stops its reads in flight.
    stop: watch::Sender<bool>,
}

impl Live {
    fn new(parts: usize) -> Self {
        Self {
            in_flight: Vec::new(),
            in_flight_bytes: 0,
            landed_bytes: 0,
            busy: Duration::ZERO,
            since: None,
            part_since: vec![None; parts],
            sent: HashMap::new(),
            slowest: Duration::ZERO,
            armed: HashMap::new(),
            waits: HashMap::new(),
            watches: vec![None; parts],
            failed: false,
            stop: watch::channel(false).0,
        }
    }

    /// The source's rate, in bytes a second: the bytes landed from it over the time it had
    /// descriptors in flight up to its last landing, once one has landed.
    fn rate(&self) -> Option<f64> {
        (self.landed_bytes > 0 && !self.busy.is_zero())
            .then(|| self.landed_bytes as f64 / self.busy.as_secs_f64())
    }

    /// The seconds the source is expected to take to finish a descriptor of `len` bytes given it
    /// now: its bytes in flight and those, over its rate; over `fastest`, the fastest source's,
    /// if it has none yet; and over the same rate for every source while none has one.
    fn finish(&self, len: u64, fastest: Option<f64>) -> f64 {
        let rate = self.rate().or(fastest).unwrap_or(1.0);
        (self.in_flight_bytes + len) as f64 / rate
    }

    /// How long a part of the source may have descriptors in flight and land none: the request's
    /// `stall` times its sources over those still live, whose share of the descriptors the
    /// source now takes on, and at least twice its slowest landing so far.
    fn stall_bound(&self, stall: Duration, sources: usize, live: usize) -> Duration {
        let shared = stall.mul_f64(sources as f64 / live as f64);
        shared.max(2 * self.slowest)
    }
}

/// What ended in a post of a read of copies: a read of a descriptor from a source, or a wait for
/// a source's arm of one.
enum Event {
    /// `sum`: the sum the descriptor was armed with, as it was read; `crc`: the CRC-32C of its
    /// bytes as they landed, once they have.
    Read {
        src: usize,
        desc: usize,
        got: Result<()>,
        sum: Option<Sum>,
        crc: Option<u32>,
    },
    Armed {
        src: usize,
        desc: usize,
        got: Result<Option<Sum>>,
    },
    /// A watch of a part's arms: the descriptors armed, each with its sum, or refused.
    Watched {
        src: usize,
        part: usize,
        got: Result<Vec<(usize, Result<Option<Sum>>)>>,
    },
}

/// A post of a read of copies as it runs.
struct Run<'a> {
    agent: &'a Inner,
    c: &'a Copies,
    deadline: Instant,
    /// The descriptors neither landed nor in flight, taken in index order; and the descriptors
    /// not landed.
    pending: BTreeSet<usize>,
    left: usize,
    /// The sources, those the request was planned with and those added since, as `srcs` and
    /// `local` have them.
    sources: Vec<Arc<CopySource>>,
    srcs: Vec<Live>,
    /// Per source, per part, the part as the post reads it, of a part of this process whose
    /// grant's read was taken.
    local: Vec<Vec<Option<Arc<Local>>>>,
    /// The reads in flight and the waits for arms; an aborted wait ends as `None`.
    events: FuturesUnordered<BoxFuture<'a, Option<Event>>>,
    state: watch::Sender<CopiesState>,
    progress: Arc<Progress>,
    /// The error of the last source to fail, if a corrupt descriptor failed it.
    lost: Option<Error>,
    /// The sources the caller fails ([`super::Posted::fail_source`]), each with why.
    fails: Fails,
    /// The sources the caller has added ([`super::Posted::add_source`]) that the run has not
    /// taken yet, and the gate they come through.
    added: Added,
    adds: Arc<Adds>,
}

/// The sources a caller fails in a post of a read of copies, each with why, as it runs.
pub(super) type Fails = mpsc::UnboundedReceiver<(usize, String)>;

impl Run<'_> {
    async fn run(&mut self, cancel: &mut watch::Receiver<bool>) -> Result<()> {
        // Set once the request stops, at its deadline or by its caller: its reads are then
        // stopped and waited for.
        let mut stopped: Option<Error> = None;
        loop {
            if self.left == 0 {
                if self.ends() {
                    return Ok(());
                }
                continue;
            }
            if stopped.is_none() && Instant::now() >= self.deadline {
                stopped = Some(Error::Deadline);
                self.stop_all();
            }
            if stopped.is_none() {
                self.fail_stalled();
                self.assign();
                self.wait_for_arms();
            }
            if self.srcs.iter().all(|s| s.in_flight.is_empty()) {
                if let Some(e) = &stopped {
                    if self.ends() {
                        return Err(e.clone());
                    }
                    continue;
                }
                if self.srcs.iter().all(|s| s.failed) {
                    if self.ends() {
                        return Err(self.all_failed());
                    }
                    continue;
                }
            }
            let stall_at = if stopped.is_none() {
                self.stall_at()
            } else {
                None
            };
            let stall = async {
                match stall_at {
                    Some(t) => tokio::time::sleep_until(t).await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                Some(ev) = self.events.next() => {
                    if let Some(ev) = ev {
                        self.on(ev);
                    }
                }
                () = stall => {}
                () = tokio::time::sleep_until(self.deadline), if stopped.is_none() => {}
                () = cancelled(cancel), if stopped.is_none() => {
                    stopped = Some(Error::Cancelled);
                    self.stop_all();
                }
                Some(copy) = self.added.recv(), if stopped.is_none() => {
                    self.join(copy);
                }
                Some((src, why)) = self.fails.recv(), if stopped.is_none() => {
                    // A source its caller fails may be one it has just added.
                    self.join_added();
                    self.fail(src, None, why, None);
                }
            }
        }
    }

    /// Takes `copy`, a source its caller added, into the run: it serves the descriptors still
    /// pending from the next assignment on, with the others, and is read from where they are not
    /// in flight.
    fn join(&mut self, copy: CopySource) {
        let copy = Arc::new(copy);
        let k = self.sources.len();
        let (parts, refused) = self.agent.claim_parts(&copy);
        self.state.send_modify(|st| {
            st.sources.push(SourceReport {
                peer: copy.peer.clone(),
                descs: 0,
                bytes: 0,
                failed: None,
            })
        });
        self.srcs.push(Live::new(copy.parts.len()));
        self.sources.push(copy);
        self.local.push(parts);
        for (j, e) in refused {
            self.fail(k, Some(j), e.to_string(), None);
        }
    }

    fn join_added(&mut self) {
        while let Ok(copy) = self.added.try_recv() {
            self.join(copy);
        }
    }

    /// Whether the request ends now: not if a source was added meanwhile, which it takes in. If
    /// it does, it takes no more sources: later ones are refused.
    fn ends(&mut self) -> bool {
        let mut gate = self.adds.gate.lock().unwrap();
        match self.added.try_recv() {
            Ok(copy) => {
                drop(gate);
                self.join(copy);
                false
            }
            Err(_) => {
                gate.open = false;
                true
            }
        }
    }

    /// The descriptors ahead: as many of the first pending as twice the reads the sources can
    /// have in flight at once, of the read's largest descriptor. A part that is not watched
    /// ([`CopyPart::watched`]) is waited for only for its arms of those.
    fn ahead(&self) -> usize {
        copies_armed(self.c.largest) * self.srcs.len()
    }

    /// The descriptors given out ([`Self::assign`]): every pending one once a live source has a
    /// part that is watched, whose arms of any of them it learns; else those ahead.
    fn front(&self) -> usize {
        let watched =
            |(k, s): (usize, &Live)| !s.failed && self.sources[k].parts.iter().any(|p| p.watched);
        if self.srcs.iter().enumerate().any(watched) {
            usize::MAX
        } else {
            self.ahead()
        }
    }

    /// Gives the descriptors of the front ([`Self::front`]), in index order, to the live sources
    /// with room for them ([`COPIES_IN_FLIGHT_BYTES`]) that have armed them: each to the one
    /// expected to finish it soonest ([`Live::finish`]), the earlier in the list on a tie. A
    /// descriptor no live source has armed yet waits for one that does, and the next ones go on
    /// past it; one that only sources without room have armed waits for room, and so do the next
    /// ones.
    fn assign(&mut self) {
        let fastest = (self.srcs.iter().filter(|s| !s.failed))
            .filter_map(Live::rate)
            .reduce(f64::max);
        let front = self.front();
        let mut taken = Vec::new();
        for desc in self.pending.iter().copied().take(front) {
            let len = self.c.to[desc].len();
            let (mut best, mut held): (Option<(usize, f64)>, bool) = (None, false);
            for (k, s) in self.srcs.iter().enumerate() {
                if s.failed || !s.armed.contains_key(&desc) {
                    continue;
                }
                held = true;
                let room = s.in_flight.len() < COPIES_IN_FLIGHT
                    || s.in_flight_bytes + len <= COPIES_IN_FLIGHT_BYTES;
                if !room {
                    continue;
                }
                let t = s.finish(len, fastest);
                if best.is_none_or(|(_, b)| t < b) {
                    best = Some((k, t));
                }
            }
            match best {
                Some((k, _)) => {
                    taken.push(desc);
                    let part = self.sources[k].descs[desc].0;
                    let now = Instant::now();
                    let s = &mut self.srcs[k];
                    if s.in_flight.is_empty() {
                        s.since = Some(now);
                    }
                    if s.part_since[part].is_none() {
                        s.part_since[part] = Some(now);
                    }
                    s.in_flight.push(desc);
                    s.in_flight_bytes += len;
                    s.sent.insert(desc, now);
                    let stop = s.stop.subscribe();
                    let local = self.local[k][part].clone();
                    let copy = self.sources[k].clone();
                    let reading = read(
                        self.agent,
                        self.c,
                        copy,
                        local,
                        k,
                        desc,
                        self.deadline,
                        stop,
                    );
                    self.events.push(reading);
                }
                None if held => break,
                None => {}
            }
        }
        for desc in taken {
            self.pending.remove(&desc);
        }
    }

    /// Has each live source watch each of its watched parts for its arms of the descriptors not
    /// landed that it was not seen to have armed, a watch a part at once, and wait for its arms
    /// of the descriptors ahead in its other parts, stopping its waits for those no longer ahead.
    fn wait_for_arms(&mut self) {
        let ahead: Vec<usize> = self.pending.iter().copied().take(self.ahead()).collect();
        let in_flight = self.srcs.iter().flat_map(|s| s.in_flight.iter().copied());
        let unlanded: BTreeSet<usize> = self.pending.iter().copied().chain(in_flight).collect();
        let (agent, local) = (self.agent, &self.local);
        for (k, s) in self.srcs.iter_mut().enumerate() {
            if s.failed {
                continue;
            }
            let src = self.sources[k].clone();
            for (part, p) in src.parts.iter().enumerate() {
                if !p.watched || s.watches[part].is_some() {
                    continue;
                }
                let descs: Vec<usize> = (unlanded.iter().copied())
                    .filter(|d| src.descs[*d].0 == part && !s.armed.contains_key(d))
                    .collect();
                if descs.is_empty() {
                    continue;
                }
                let idx: Vec<usize> = descs.iter().map(|&d| src.descs[d].1).collect();
                let l = local[k][part].clone();
                let owned = src.clone();
                let watched = async move {
                    let p = &owned.parts[part];
                    let rows = match (&p.addr, l) {
                        (Some(addr), _) => {
                            let uuid = |&i: &usize| p.grant.descs[i].uuid;
                            let uuids: Vec<u64> = idx.iter().map(uuid).collect();
                            let rows = agent.client.watch_arms(addr, p.grant.token, &uuids);
                            let rows = rows.await.map_err(Error::from)?;
                            let seen = |(k, w)| match w {
                                Watched::Armed(sum) => (k, Ok(sum)),
                                Watched::Refused => (k, Err(Error::Revoked)),
                            };
                            rows.into_iter().map(seen).collect::<Vec<_>>()
                        }
                        (None, Some(l)) => {
                            let rows = l.armed_any(&p.grant, &idx).await?;
                            rows.into_iter().map(|(k, sum)| (k, Ok(sum))).collect()
                        }
                        (None, None) => unreachable!("a live source's grants claimed"),
                    };
                    let rows = rows.into_iter().map(|(k, got)| (descs[k], got));
                    Ok::<_, Error>(rows.collect())
                };
                let (watch, handle) = futures::future::abortable(watched);
                s.watches[part] = Some(handle);
                self.events.push(Box::pin(async move {
                    let got = watch.await.ok()?;
                    Some(Event::Watched { src: k, part, got })
                }));
            }
            s.waits.retain(|d, w| {
                let keep = ahead.contains(d);
                if !keep {
                    w.abort();
                }
                keep
            });
            for &desc in &ahead {
                if s.armed.contains_key(&desc) || s.waits.contains_key(&desc) {
                    continue;
                }
                let (part, i) = src.descs[desc];
                let p = &src.parts[part];
                // A part not watched is another process's, its peer's server one of no watches.
                if p.addr.is_none() || p.watched {
                    continue;
                }
                let owned = src.clone();
                let armed = async move {
                    let p = &owned.parts[part];
                    let addr = p.addr.as_deref().expect("a part of another process");
                    let armed = agent
                        .client
                        .armed_sum(addr, p.grant.descs[i].uuid, p.grant.token);
                    armed.await.map_err(Error::from)
                };
                let (wait, handle) = futures::future::abortable(armed);
                s.waits.insert(desc, handle);
                self.events.push(Box::pin(async move {
                    let got = wait.await.ok()?;
                    Some(Event::Armed { src: k, desc, got })
                }));
            }
        }
    }

    fn on(&mut self, ev: Event) {
        match ev {
            Event::Watched { src, part, got } => {
                let s = &mut self.srcs[src];
                s.watches[part] = None;
                if s.failed {
                    return;
                }
                let refused = match got {
                    Ok(rows) => {
                        let mut refused = None;
                        for (desc, armed) in rows {
                            match armed {
                                Ok(sum) => {
                                    s.armed.insert(desc, sum);
                                }
                                Err(e) => refused = Some(e),
                            }
                        }
                        refused
                    }
                    Err(e) => Some(e),
                };
                if let Some(e) = refused {
                    self.fail(src, Some(part), e.to_string(), None);
                }
            }
            Event::Armed { src, desc, got } => {
                let s = &mut self.srcs[src];
                s.waits.remove(&desc);
                if s.failed {
                    return;
                }
                match got {
                    Ok(sum) => {
                        s.armed.insert(desc, sum);
                    }
                    Err(e) => {
                        let part = self.sources[src].descs[desc].0;
                        self.fail(src, Some(part), e.to_string(), None);
                    }
                }
            }
            Event::Read {
                src,
                desc,
                got,
                sum,
                crc,
            } => {
                let len = self.c.to[desc].len();
                let now = Instant::now();
                let copy = self.sources[src].clone();
                let part = copy.descs[desc].0;
                let s = &mut self.srcs[src];
                s.in_flight.retain(|&d| d != desc);
                s.in_flight_bytes -= len;
                let sent = s.sent.remove(&desc).expect("a read in flight went out");
                let part_busy = s.in_flight.iter().any(|&d| copy.descs[d].0 == part);
                let e = match got {
                    Ok(()) => {
                        s.slowest = s.slowest.max(now - sent);
                        s.landed_bytes += len;
                        if let Some(t) = s.since {
                            s.busy += now - t;
                        }
                        s.since = (!s.in_flight.is_empty()).then_some(now);
                        s.part_since[part] = part_busy.then_some(now);
                        if self.disagreed(src, desc, sum) {
                            self.pending.insert(desc);
                            return;
                        }
                        self.left -= 1;
                        self.progress.moves.fetch_add(1, Ordering::Relaxed);
                        self.progress.bytes.fetch_add(len, Ordering::Relaxed);
                        self.state.send_modify(|st| {
                            st.landed[desc] = true;
                            st.from[desc] = Some(src);
                            st.armed_sums[desc] = sum;
                            st.landed_crcs[desc] = crc;
                            st.sources[src].descs += 1;
                            st.sources[src].bytes += len;
                        });
                        return;
                    }
                    Err(e) => e,
                };
                if s.in_flight.is_empty() {
                    s.since = None;
                }
                if !part_busy {
                    s.part_since[part] = None;
                }
                self.pending.insert(desc);
                match e {
                    // The request's stop, or its source's failure.
                    Error::Cancelled | Error::Deadline => {}
                    Error::Integrity { expected, got, .. } => {
                        let source = copy.parts[part].peer.name.clone();
                        self.state.send_modify(|st| {
                            st.corrupt.push(Corrupt {
                                source,
                                desc,
                                expected,
                                got,
                            })
                        });
                        let lost = Error::Integrity {
                            desc,
                            expected,
                            got,
                        };
                        self.fail(
                            src,
                            Some(part),
                            format!("corrupt descriptor {desc}"),
                            Some(lost),
                        );
                    }
                    e => self.fail(src, Some(part), e.to_string(), None),
                }
            }
        }
    }

    /// Compares `sum`, the sum source `src` armed descriptor `desc` with and that its bytes
    /// matched as they landed, with the sums the other live sources were seen to arm it with,
    /// where the request has no sum of its own for it ([`CopiesState::armed_sums`]): fails each
    /// source whose sum is not the winning one, recording it in [`CopiesState::corrupt`].
    /// Whether `src` is one.
    fn disagreed(&mut self, src: usize, desc: usize, sum: Option<Sum>) -> bool {
        let own = self.c.sums[desc].is_some() || self.c.verify == Verify::None;
        let Some(mine) = sum.filter(|_| !own) else {
            return false;
        };
        let seen: Vec<(usize, Sum)> = (self.srcs.iter().enumerate())
            .filter_map(|(j, s)| {
                if j == src {
                    return Some((j, mine));
                }
                let armed = (!s.failed).then(|| s.armed.get(&desc).copied().flatten());
                armed.flatten().map(|x| (j, x))
            })
            .collect();
        let count = |x: Sum| seen.iter().filter(|&&(_, y)| y == x).count();
        let most = seen
            .iter()
            .map(|&(_, x)| count(x))
            .max()
            .expect("`src` armed it");
        let won = (seen.iter())
            .find(|&&(_, x)| count(x) == most)
            .expect("one has the most")
            .1;
        let lost: Vec<(usize, Sum)> = seen.into_iter().filter(|&(_, x)| x != won).collect();
        for &(j, got) in &lost {
            let copy = self.sources[j].clone();
            let part = copy.descs[desc].0;
            let source = copy.parts[part].peer.name.clone();
            self.state.send_modify(|st| {
                st.corrupt.push(Corrupt {
                    source,
                    desc,
                    expected: won,
                    got,
                })
            });
            let lost = Error::Integrity {
                desc,
                expected: won,
                got,
            };
            let reason = format!("descriptor {desc} armed with {got:?}, not {won:?}");
            self.fail(j, Some(part), reason, Some(lost));
        }
        lost.iter().any(|&(j, _)| j == src)
    }

    /// Fails source `src` for `reason`, met at its part `part` (`None`: given by the caller),
    /// unless it has failed: stops its reads in flight, whose descriptors are pending again as
    /// each ends, and its waits, and gives it nothing more. `lost`: what the request ends with if
    /// every source has failed, this one last.
    fn fail(&mut self, src: usize, part: Option<usize>, reason: String, lost: Option<Error>) {
        let s = &mut self.srcs[src];
        if s.failed {
            return;
        }
        let copy = self.sources[src].clone();
        let reason = match part {
            Some(part) if copy.parts.len() > 1 => {
                format!("{}: {reason}", copy.parts[part].peer.name)
            }
            _ => reason,
        };
        s.failed = true;
        s.stop.send_replace(true);
        for (_, w) in s.waits.drain() {
            w.abort();
        }
        for w in s.watches.iter_mut().filter_map(Option::take) {
            w.abort();
        }
        self.lost = lost;
        self.state
            .send_modify(|st| st.sources[src].failed = Some(reason));
    }

    /// Fails each live source with a part with descriptors in flight that has landed none for its
    /// stall bound ([`Live::stall_bound`] of the request's [`ReqOpts::source_stall`]), but never
    /// the last live one: that source fails by its own reads' errors or at the request's
    /// deadline, since failing it would end the request.
    fn fail_stalled(&mut self) {
        let Some(stall) = self.c.stall else {
            return;
        };
        let live = self.srcs.iter().filter(|s| !s.failed).count();
        if live < 2 {
            return;
        }
        let (now, sources) = (Instant::now(), self.srcs.len());
        let mut stalled = Vec::new();
        for (k, s) in self.srcs.iter().enumerate().filter(|(_, s)| !s.failed) {
            let descs = &self.sources[k].descs;
            let bound = s.stall_bound(stall, sources, live);
            let late = |&&d: &&usize| s.part_since[descs[d].0].is_some_and(|t| now >= t + bound);
            if let Some(&desc) = s.in_flight.iter().find(late) {
                stalled.push((k, descs[desc].0, bound));
            }
        }
        // Every live source stalled at once: the one that has landed the most stays.
        if stalled.len() == live {
            let kept = (0..stalled.len())
                .max_by_key(|&i| self.srcs[stalled[i].0].landed_bytes)
                .expect("a live source stalled");
            stalled.remove(kept);
        }
        for (k, part, bound) in stalled {
            self.fail(k, Some(part), format!("{STALL} {bound:?}"), None);
        }
    }

    /// When the first part of a live source to stall stalls, if one has descriptors in flight
    /// and another source is live ([`Self::fail_stalled`]).
    fn stall_at(&self) -> Option<Instant> {
        let stall = self.c.stall?;
        let live = self.srcs.iter().filter(|s| !s.failed).count();
        if live < 2 {
            return None;
        }
        let sources = self.srcs.len();
        let parts = (self.srcs.iter().filter(|s| !s.failed)).flat_map(|s| {
            let bound = s.stall_bound(stall, sources, live);
            s.part_since.iter().flatten().map(move |&t| t + bound)
        });
        parts.min()
    }

    /// Stops every read in flight and every wait: the request has stopped.
    fn stop_all(&mut self) {
        for s in &mut self.srcs {
            s.stop.send_replace(true);
            for (_, w) in s.waits.drain() {
                w.abort();
            }
            for w in s.watches.iter_mut().filter_map(Option::take) {
                w.abort();
            }
        }
    }

    /// What the request ends with once every source has failed with descriptors left.
    fn all_failed(&mut self) -> Error {
        if let Some(e) = self.lost.take() {
            return e;
        }
        let st = self.state.borrow();
        let why: Vec<String> = (st.sources.iter())
            .map(|s| {
                let reason = s.failed.as_deref().expect("every source has failed");
                format!("{}: {reason}", s.peer)
            })
            .collect();
        Error::PeerFailed(format!(
            "all {} sources failed: {}",
            why.len(),
            why.join("; ")
        ))
    }
}

/// A read of descriptor `desc` of `c` whole from the part of source `src`, `copy`, that holds it,
/// checked against its sum, until `deadline` or `stop`: over tcp, or of a part of this process, `local`,
/// a copy in process.
#[allow(clippy::too_many_arguments)]
fn read<'a>(
    agent: &'a Inner,
    c: &'a Copies,
    copy: Arc<CopySource>,
    local: Option<Arc<Local>>,
    src: usize,
    desc: usize,
    deadline: Instant,
    mut stop: watch::Receiver<bool>,
) -> BoxFuture<'a, Option<Event>> {
    let (part, i) = copy.descs[desc];
    Box::pin(async move {
        let p = &copy.parts[part];
        let (got, sum, crc) = match (&p.addr, local) {
            (Some(addr), _) => {
                let from = Source::Remote {
                    addr: addr.clone(),
                    uuid: p.grant.descs[i].uuid,
                    token: p.grant.token,
                    at: 0,
                    len: c.to[desc].len(),
                };
                let mut m = checked(c, desc, c.backend.clone(), from, None);
                if c.crc && c.sums[desc].is_none() {
                    m.arm_checks = vec![ArmCheck {
                        desc,
                        moves: 0..1,
                        checked: true,
                    }];
                }
                let progress: Arc<Progress> = Arc::default();
                let got = agent.run_batch(&m, deadline, progress.clone(), &mut stop);
                let got = got.await;
                let sum = progress.arm_sums.lock().unwrap().get(&0).copied();
                let crc = progress.crcs.lock().unwrap().get(&0).copied();
                (got, sum, crc)
            }
            (None, Some(l)) => {
                let read = read_local(agent, c, &l, &p.grant, i, desc, deadline, &mut stop);
                match read.await {
                    Ok((sum, crc)) => (Ok(()), sum, crc),
                    Err(e) => (Err(e), None, None),
                }
            }
            (None, None) => unreachable!("a live source's grants claimed"),
        };
        Some(Event::Read {
            src,
            desc,
            got,
            sum,
            crc,
        })
    })
}

/// A copy of descriptor `i` of `grant`, a part of this process's read as `l`, into descriptor
/// `desc` of `c`, checked against its sum, until `deadline` or `stop`: once the descriptor is
/// armed, holding what lends it until the copy has ended; the sum it was armed with, and the
/// CRC-32C of the bytes it landed if `c` takes it. A descriptor withdrawn since it was seen armed
/// is waited for again.
#[allow(clippy::too_many_arguments)]
async fn read_local(
    agent: &Inner,
    c: &Copies,
    l: &Local,
    grant: &Grant,
    i: usize,
    desc: usize,
    deadline: Instant,
    stop: &mut watch::Receiver<bool>,
) -> Result<(Option<Sum>, Option<u32>)> {
    let (span, lent) = loop {
        if let Some(taken) = l.take(grant, i)? {
            break taken;
        }
        tokio::select! {
            r = l.armed(grant, i) => {
                r?;
            }
            () = tokio::time::sleep_until(deadline) => return Err(Error::Deadline),
            () = cancelled(stop) => return Err(Error::Cancelled),
        }
    };
    let sum = lent.as_ref().and_then(|l| l.sum);
    let to = &c.to[desc];
    let backend = agent.backend(Pair::Local(span.kind(), to.kind()))?;
    let mut m = checked(c, desc, backend, Source::Local(span), sum);
    // The bytes landed are read once, for the CRC reported and the check against it alike: a
    // sum of host memory is a CRC-32C.
    let check = m.checks.pop();
    agent.run_batch(&m, deadline, Arc::default(), stop).await?;
    if !c.crc {
        return Ok((sum, None));
    }
    let crc = landed_crc(to, &agent.crc_time).await;
    if let Some(check) = check.filter(|_| c.verify == Verify::Sums) {
        let got = Sum::Crc32c(crc);
        if check.sum != got {
            return Err(Error::Integrity {
                desc,
                expected: check.sum,
                got,
            });
        }
    }
    Ok((sum, Some(crc)))
}

/// The CRC-32C of `span`, host memory a move has landed in and that nothing writes: on this
/// thread if it is no larger than a batch the memcpy backend copies on the thread that posts it,
/// else on a blocking thread, so that a long sum holds no thread of the runtime. Its time is
/// added to `time`.
async fn landed_crc(span: &Span, time: &Arc<CrcTime>) -> u32 {
    if span.len() <= crate::memcpy::PART_BYTES {
        return crc_of(span, time);
    }
    let (span, time) = (span.clone(), time.clone());
    let summed = tokio::task::spawn_blocking(move || crc_of(&span, &time));
    summed.await.expect("a CRC's thread does not panic")
}

/// The CRC-32C of `span`, host memory that nothing writes meanwhile, on this thread. Its time is
/// added to `time`.
pub(super) fn crc_of(span: &Span, time: &CrcTime) -> u32 {
    // SAFETY: the caller's: nothing writes the span while its bytes are summed.
    time.timed(|| crate::sums::crc32c(unsafe { span.bytes() }))
}

/// The move of descriptor `desc` of `c` whole from `from` by `backend`, checked against its sum:
/// the request's, else `armed`, the sum its source armed it with, where that is of the memory it
/// lands in. Unchecked if `c` takes no CRC: in host memory, every sum checked is a CRC-32C.
fn checked(
    c: &Copies,
    desc: usize,
    backend: Arc<dyn Backend>,
    from: Source,
    armed: Option<Sum>,
) -> Moves {
    let to = &c.to[desc];
    let armed = armed.filter(|s| checkable(to.kind(), s));
    Moves {
        backend,
        moves: vec![Move {
            src: from,
            dst: to.clone(),
        }],
        checks: (c.sums[desc].or(armed).filter(|_| c.crc).into_iter())
            .map(|sum| SumCheck {
                desc,
                sum,
                moves: 0..1,
                expected: true,
            })
            .collect(),
        verify: c.verify,
        arm_checks: Vec::new(),
    }
}

impl super::Posted {
    /// Of a read of copies that has a live source: adds `copy`, a source as [`super::Side::Copies`]
    /// takes it (a list of parts, whose descriptors in order are the copies' list, of the same
    /// count, lengths and sums as the request's), to the running read, and returns its index in
    /// the request's order. The new source serves the descriptors still pending at once, sharing
    /// them with the others as each serves; a descriptor in flight is not read again, so no
    /// window is read twice. `Invalid` for another request, for one that has ended (including
    /// one whose last source failed: it is posted again with [`ReqOpts::have`]), or a copy
    /// whose descriptors are not the request's.
    pub fn add_source(&self, copy: Vec<(Peer, Grant)>) -> Result<usize> {
        let Some(read) = &self.copies else {
            return Err(Error::Invalid(
                "a source is added to a read of copies".into(),
            ));
        };
        read.adds.add(&copy)
    }
}
