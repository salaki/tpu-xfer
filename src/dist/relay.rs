//! One peer's side of one broadcast: [`Relay`] reads the payload from its sources, arms its
//! children's grants as chunks land, and reports what happened. It runs on the agent's runtime
//! with no thread, port or wire message of its own, and holds none of the caller's memory.
//!
//! A relay's life: it is `Idle` until it has a source, `Reading` while it reads, `Complete` once
//! every chunk is held and checked (it stays so, serving its open edges, since it is a holder for
//! repairs and late joiners, until [`Relay::close`] or its deadline), and `Closed` after. A
//! `Reading` relay whose every source has failed is `Starved`: its landed chunks are kept and a
//! new source resumes it. A `Pending` root is `Staging` while the caller lands chunks into it.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::time::Instant;

use super::{opt_secs, secs, Chunks};
use crate::{
    Agent, CopiesState, Corrupt, DescList, Error, ExposeOpts, Grant, Peer, Posted, ReqOpts, Side,
    SourceReport, Sum,
};

/// What a relay is in its broadcast.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Role {
    /// Reads from none of the broadcast's peers: its bytes are in its own memory ([`RootKind`]).
    Root { root: RootKind },
    /// Reads from the peers it is given as sources.
    Node,
}

/// How a root has its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RootKind {
    /// The destination already holds every chunk: a host copy.
    Held,
    /// The caller lands chunks into the destination ([`Relay::land`]): a stage. The last chunk
    /// is held back until [`Relay::commit`], so a stage that fails ([`Relay::fail`]) completes
    /// no child.
    Pending,
}

/// What a plan tells a process to start a relay with: everything of a relay but its memory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelayParams {
    /// The broadcast's id, the key of [`Agent::relays`]. Unique among a process's relays.
    pub id: String,
    /// This peer's [`super::PeerSpec::id`].
    pub peer: String,
    pub role: Role,
    pub chunks: Chunks,
    /// The chunks the destination holds already: not read, and armed for children at once.
    pub have: Vec<usize>,
    /// The relay closes itself this long after it starts, so a dead coordinator leaks nothing.
    #[serde(with = "secs")]
    pub deadline: Duration,
    /// A source that lands nothing for this long while others are live fails
    /// ([`crate::ReqOpts::source_stall`]).
    #[serde(with = "opt_secs", default)]
    pub stall: Option<Duration>,
}

/// A relay's state, as [`RelayInfo`] and the module's overview describe it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelayState {
    Idle,
    Reading,
    Starved,
    Staging,
    Complete,
    Closed,
}

/// What [`Agent::relays`] reports of a relay: enough for a restarted coordinator to resume the
/// plan, since the survey wins over a snapshot for chunk state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelayInfo {
    pub id: String,
    pub peer: String,
    pub state: RelayState,
    /// The chunks held and checked.
    pub held: Vec<usize>,
    /// The peers it reads from now.
    pub sources: Vec<String>,
    /// The children whose edge grants are open.
    pub edges: Vec<String>,
}

/// Why a source failed a read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailKind {
    /// A chunk landed with a sum other than the one it was armed with.
    Corrupt,
    /// Nothing landed for the stall bound.
    Stall,
    /// A read failed.
    Error,
    /// The source's grant was revoked or expired.
    Revoked,
}

/// What happened at a relay that the plan needs to hear.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RelayEvent {
    /// Chunks landed and checked since the last such event: coalesced.
    Landed { chunks: usize, bytes: u64 },
    /// A source failed. `chunk` names the first chunk that served bad bytes, of `Corrupt`; the
    /// chunks the source had not served are read from the others, if any.
    SourceFailed {
        from: String,
        fail: FailKind,
        chunk: Option<usize>,
        why: String,
    },
    /// Every source failed with `missing` chunks unheld; landed chunks are kept, and the relay
    /// reads again once it has a source ([`Relay::add_source`]).
    Starved { missing: usize },
    /// The relay has these sources again.
    Reattached { sources: Vec<String> },
    /// Every chunk is held and checked; open edges are still served.
    Complete { report: RelayReport },
    /// The relay closed. `phases` are its phases until then: of a relay that served children
    /// after it completed, the arms its completion's report could not hold.
    Closed {
        why: String,
        #[serde(default)]
        phases: Phases,
    },
}

/// What a relay did, once it holds every chunk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelayReport {
    /// The bytes landed since the relay started, read from its sources or landed by the caller
    /// of a `Pending` root; the chunks held at the start are not in it.
    pub bytes: u64,
    pub seconds: f64,
    /// Seconds from the start to the first chunk landed and checked.
    pub first_chunk_s: f64,
    pub sources: Vec<SourceReport>,
    pub corrupt: Vec<Corrupt>,
    /// The CRC-32C each chunk landed with: equal at every peer of a broadcast, and to the root's
    /// armed sums.
    pub chunk_crcs: Vec<u32>,
    /// The chunks held when the relay started.
    pub held_at_start: usize,
    /// Sources added after the read began, by [`Relay::add_source`].
    pub repairs: usize,
    /// The bytes armed for each child.
    pub egress: Vec<(String, u64)>,
    #[serde(default)]
    pub phases: Phases,
}

/// The first and the last of a phase's events, in seconds from the relay's start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Span {
    pub first: f64,
    pub last: f64,
}

/// When the phases of a relay ran. A chunk is armed for a child only once its CRC-32C is taken,
/// as the bytes land or, of a chunk held from the start, in the sum pass.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Phases {
    /// The relay's start, in seconds since the Unix epoch.
    pub started_unix_s: f64,
    /// Chunks landed from sources and checked, if any did.
    pub recv: Option<Span>,
    /// CRC-32Cs taken of the chunks held from the start, if any were.
    pub sum: Option<Span>,
    /// Chunks armed for children, if any were.
    pub arm: Option<Span>,
    /// Seconds spent taking CRC-32Cs by the agent, summed over its threads, since the relay
    /// started; the agent's other reads are in it.
    pub crc_s: f64,
}

impl Span {
    /// Extends `span` to `t`.
    fn mark(span: &mut Option<Span>, t: f64) {
        let s = span.get_or_insert(Span { first: t, last: t });
        s.last = t;
    }
}

/// One peer's side of a broadcast. Dropping it does not close it: the relay lives, registered with
/// its agent ([`Agent::relays`]), until [`Self::close`] or its deadline.
pub struct Relay {
    shared: Arc<Shared>,
}

/// What a relay is made of: its handle, its tasks and its agent's registry share it.
pub(crate) struct Shared {
    agent: Agent,
    params: RelayParams,
    dest: DescList,
    started: Instant,
    started_unix_s: f64,
    deadline: Instant,
    state: Mutex<State>,
    /// Bumped on each change of `state`, for what waits for one.
    changed: watch::Sender<u64>,
    /// The tasks [`Relay::close`] joins, those of the read, of edges closing and of the teardown.
    tasks: Mutex<Vec<JoinHandle<()>>>,
    /// The task that closes the relay at its deadline.
    timer: Mutex<Option<JoinHandle<()>>>,
}

struct State {
    state: RelayState,
    /// Per chunk, whether its bytes are in `dest` (landed and checked, or held from the start),
    /// and once taken their CRC-32C: what its edges are armed with.
    held: Vec<bool>,
    crcs: Vec<Option<u32>>,
    held_at_start: usize,
    /// Of a `Pending` root: whether [`Relay::commit`] has armed the last chunk.
    committed: bool,
    /// The read of the sources now, if one is posted.
    reading: Option<Reading>,
    /// Sources added to a read that had ended, which the next read starts with.
    queued: Vec<Source>,
    /// The names of the sources ever added.
    added: BTreeSet<String>,
    edges: BTreeMap<String, Edge>,
    /// Bytes armed for each child that has had an edge, as chunks were armed on it.
    egress: BTreeMap<String, u64>,
    /// Every event so far, which each watch reads from its own place.
    log: Vec<RelayEvent>,
    /// Why the relay closed, once it has.
    ended: Option<Error>,
    /// Seconds from the start to completion, once complete.
    complete_s: Option<f64>,
    first_chunk_s: Option<f64>,
    /// What the reads that have ended did: the bytes landed from sources, their reports and the
    /// descriptors that landed corrupt.
    bytes: u64,
    sources: Vec<SourceReport>,
    corrupt: Vec<Corrupt>,
    /// Sources added after the first.
    repairs: usize,
    /// The reads posted so far, to tell a read from the one that replaced it.
    reads: u64,
    recv: Option<Span>,
    sum: Option<Span>,
    arm: Option<Span>,
    /// The agent's CRC seconds when the relay started.
    crc_at_start: f64,
    /// The chunks held from the start, in the order they were armed.
    #[cfg(test)]
    summed: Vec<usize>,
}

struct Reading {
    posted: Posted,
    read: u64,
    /// Per source of the read, in its order.
    sources: Vec<Live>,
    /// What the read has done, as of the last time the relay looked.
    last: CopiesState,
}

struct Live {
    from: String,
    /// Whether the source's failure has been told, or the relay was told to drop it.
    failed: bool,
    dropped: bool,
}

/// A source as it is given to [`Relay::add_source`].
#[derive(Clone)]
struct Source {
    from: String,
    peer: Peer,
    grant: Grant,
}

struct Edge {
    grant: Grant,
    armed: Vec<bool>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap()
    }

    fn chunks(&self) -> &Chunks {
        &self.params.chunks
    }

    fn pending_root(&self) -> bool {
        matches!(
            self.params.role,
            Role::Root {
                root: RootKind::Pending
            }
        )
    }

    fn remaining(&self) -> Duration {
        self.deadline.saturating_duration_since(Instant::now())
    }

    fn push(&self, st: &mut State, ev: RelayEvent) {
        st.log.push(ev);
        self.changed.send_modify(|v| *v += 1);
    }

    fn track(&self, task: JoinHandle<()>) {
        let mut tasks = self.tasks.lock().unwrap();
        tasks.retain(|t| !t.is_finished());
        tasks.push(task);
    }

    /// Arms each of `chunks` that has a CRC on every open edge that lacks it, except the last
    /// chunk of a `Pending` root's grid until it commits. An edge whose grant has ended (its child
    /// has read every chunk, or the grant was revoked) is dropped.
    fn arm(&self, st: &mut State, chunks: impl IntoIterator<Item = usize> + Clone) {
        let last = self.chunks().count() - 1;
        let hold = self.pending_root() && !st.committed;
        let mut ended = Vec::new();
        let mut armed = false;
        for (child, edge) in st.edges.iter_mut() {
            for i in chunks.clone() {
                let Some(crc) = st.crcs[i] else { continue };
                if edge.armed[i] || (hold && i == last) {
                    continue;
                }
                match self
                    .agent
                    .land_summed(&edge.grant, i, &self.dest.0[i], Sum::Crc32c(crc))
                {
                    Ok(()) => {
                        armed = true;
                        edge.armed[i] = true;
                        *st.egress.entry(child.clone()).or_default() += self.chunks().lens[i];
                    }
                    Err(Error::Revoked) => {
                        ended.push(child.clone());
                        break;
                    }
                    Err(e) => unreachable!("arming chunk {i} of an edge to {child}: {e}"),
                }
            }
        }
        for child in ended {
            st.edges.remove(&child);
        }
        if armed {
            Span::mark(&mut st.arm, self.started.elapsed().as_secs_f64());
        }
    }

    /// Records the CRC-32C of chunk `i`, whose bytes are in `dest`, and arms it for the edges.
    fn sum_taken(&self, st: &mut State, i: usize, crc: u32) {
        st.held[i] = true;
        st.crcs[i] = Some(crc);
        self.arm(st, [i]);
    }

    fn missing(&self, st: &State) -> usize {
        st.held.iter().filter(|&&h| !h).count()
    }

    /// Completes a relay that is not a `Pending` root once every chunk is held with its CRC-32C.
    fn complete_if_held(&self, st: &mut State) {
        let open = matches!(
            st.state,
            RelayState::Idle | RelayState::Reading | RelayState::Starved
        );
        if open && !self.pending_root() && st.crcs.iter().all(Option::is_some) {
            self.complete(st);
        }
    }

    fn complete(&self, st: &mut State) {
        st.state = RelayState::Complete;
        st.complete_s = Some(self.started.elapsed().as_secs_f64());
        self.end_read(st);
        let report = self.report(st);
        self.push(st, RelayEvent::Complete { report });
    }

    /// Takes the report of the read, which is no more the relay's, into the totals.
    fn end_read(&self, st: &mut State) {
        if let Some(r) = st.reading.take() {
            st.sources.extend(r.last.sources);
            st.corrupt.extend(r.last.corrupt);
        }
    }

    fn report(&self, st: &State) -> RelayReport {
        RelayReport {
            bytes: st.bytes,
            seconds: st.complete_s.unwrap_or(0.0),
            first_chunk_s: st.first_chunk_s.unwrap_or(0.0),
            sources: st.sources.clone(),
            corrupt: st.corrupt.clone(),
            chunk_crcs: st
                .crcs
                .iter()
                .map(|c| c.expect("every chunk is held"))
                .collect(),
            held_at_start: st.held_at_start,
            repairs: st.repairs,
            egress: st.egress.iter().map(|(c, &b)| (c.clone(), b)).collect(),
            phases: self.phases(st),
        }
    }

    fn phases(&self, st: &State) -> Phases {
        Phases {
            started_unix_s: self.started_unix_s,
            recv: st.recv,
            sum: st.sum,
            arm: st.arm,
            crc_s: self.agent.crc_seconds() - st.crc_at_start,
        }
    }

    /// Posts a read of `sources`, which replaces any read that has ended, into the chunks not
    /// held.
    fn start_read(self: &Arc<Self>, st: &mut State, sources: Vec<Source>) -> Result<(), Error> {
        let copies = (sources.iter())
            .map(|s| vec![(s.peer.clone(), s.grant.clone())])
            .collect();
        let posted = self.plan_read(st, copies)?.post()?;
        st.reads += 1;
        let read = st.reads;
        let live = |s: &Source| Live {
            from: s.from.clone(),
            failed: false,
            dropped: false,
        };
        let last = posted.copies().expect("a read of copies");
        st.reading = Some(Reading {
            posted: posted.clone(),
            read,
            sources: sources.iter().map(live).collect(),
            last,
        });
        st.state = RelayState::Reading;
        let me = self.clone();
        self.track(
            self.agent
                .spawn(async move { me.follow(posted, read).await }),
        );
        Ok(())
    }

    /// The read of `copies` into the chunks not held.
    fn plan_read(&self, st: &State, copies: Vec<Vec<(Peer, Grant)>>) -> Result<crate::Req, Error> {
        let mut opts = ReqOpts::new(self.remaining());
        opts.have = (0..st.held.len()).filter(|&i| st.held[i]).collect();
        opts.source_stall = self.params.stall;
        self.agent
            .request(Side::Copies(copies), Side::Local(self.dest.clone()), opts)
    }

    /// Follows `posted`, the read numbered `read`, until it ends.
    async fn follow(self: Arc<Self>, posted: Posted, read: u64) {
        let mut watch = posted.copies_watch().expect("a read of copies");
        loop {
            if !self.absorb(read, watch.state()) || !watch.changed().await {
                break;
            }
        }
        let ended = posted.done().await;
        self.read_ended(read, watch.state(), ended.err());
    }

    /// Takes what the read numbered `read` has done, `cs`: chunks landed, sources failed. False
    /// once that read is no more the relay's.
    fn absorb(&self, read: u64, cs: CopiesState) -> bool {
        let mut st = self.lock();
        if !st.reading.as_ref().is_some_and(|r| r.read == read) {
            return false;
        }
        self.take(&mut st, cs);
        true
    }

    fn take(&self, st: &mut State, cs: CopiesState) {
        let landed: Vec<usize> = (0..cs.landed.len())
            .filter(|&i| cs.landed[i] && !st.held[i])
            .collect();
        for &i in &landed {
            let crc = cs.landed_crcs[i].expect("a relay's agent takes CRC-32Cs");
            self.sum_taken(st, i, crc);
        }
        if !landed.is_empty() {
            let bytes: u64 = landed.iter().map(|&i| self.chunks().lens[i]).sum();
            st.bytes += bytes;
            let first = self.started.elapsed().as_secs_f64();
            st.first_chunk_s.get_or_insert(first);
            Span::mark(&mut st.recv, first);
            let chunks = landed.len();
            self.push(st, RelayEvent::Landed { chunks, bytes });
        }
        let reading = st.reading.as_mut().expect("a read being followed");
        let mut failed = Vec::new();
        for (k, live) in reading.sources.iter_mut().enumerate() {
            // A source just added is not in the read's state until the read takes it in.
            let Some(why) = (cs.sources.get(k)).and_then(|r| r.failed.clone()) else {
                continue;
            };
            if live.failed {
                continue;
            }
            live.failed = true;
            let name = &cs.sources[k].peer;
            let corrupt = cs.corrupt.iter().find(|c| &c.source == name);
            let fail = match corrupt {
                Some(_) => FailKind::Corrupt,
                None if live.dropped => FailKind::Error,
                None if why.starts_with(crate::agent::STALL) => FailKind::Stall,
                None if why.contains(&Error::Revoked.to_string()) => FailKind::Revoked,
                None => FailKind::Error,
            };
            failed.push(RelayEvent::SourceFailed {
                from: live.from.clone(),
                fail,
                chunk: corrupt.map(|c| c.desc),
                why,
            });
        }
        reading.last = cs;
        for ev in failed {
            self.push(st, ev);
        }
        self.complete_if_held(st);
    }

    /// The read numbered `read` has ended, with `err` if it failed.
    fn read_ended(self: &Arc<Self>, read: u64, cs: CopiesState, err: Option<Error>) {
        let mut st = self.lock();
        if !st.reading.as_ref().is_some_and(|r| r.read == read) {
            return;
        }
        self.take(&mut st, cs);
        if st.state == RelayState::Complete {
            return;
        }
        self.end_read(&mut st);
        if matches!(err, Some(Error::Cancelled | Error::Deadline)) {
            self.shut(&mut st, "deadline", Error::Cancelled);
            return;
        }
        let missing = self.missing(&st);
        self.push(&mut st, RelayEvent::Starved { missing });
        st.state = RelayState::Starved;
        if st.queued.is_empty() {
            return;
        }
        let queued = std::mem::take(&mut st.queued);
        let sources = queued.iter().map(|s| s.from.clone()).collect();
        match self.start_read(&mut st, queued) {
            Ok(()) => self.push(&mut st, RelayEvent::Reattached { sources }),
            Err(e) => self.shut(&mut st, &format!("a read of the sources added: {e}"), e),
        }
    }

    /// Closes the relay for `why`: stops its read, and has its edges' grants withdrawn and
    /// revoked by a task that [`Relay::close`] joins. Does nothing if it is closed.
    fn shut(self: &Arc<Self>, st: &mut State, why: &str, err: Error) {
        if st.state == RelayState::Closed {
            return;
        }
        st.state = RelayState::Closed;
        st.ended = Some(err);
        if let Some(r) = st.reading.take() {
            r.posted.cancel();
        }
        let grants: Vec<Grant> = std::mem::take(&mut st.edges)
            .into_values()
            .map(|e| e.grant)
            .collect();
        let name = self.params.id.clone();
        self.agent.relay_registry().lock().unwrap().remove(&name);
        let phases = self.phases(st);
        self.push(
            st,
            RelayEvent::Closed {
                why: why.into(),
                phases,
            },
        );
        self.track(self.end_grants(grants));
    }

    /// A task that withdraws and revokes each of `grants`: once its withdrawal returns, no read
    /// of the grant reads `dest`.
    fn end_grants(&self, grants: Vec<Grant>) -> JoinHandle<()> {
        let agent = self.agent.clone();
        let all: Vec<usize> = (0..self.chunks().count()).collect();
        self.agent.spawn(async move {
            for grant in grants {
                // A grant that has ended (its child read it all) is refused, and is revoked.
                let _ = agent.withdraw(&grant, &all).await;
                agent.revoke(&grant);
            }
        })
    }

    /// Takes the CRC-32C of each chunk held from the start, several at once on the agent's
    /// workers, and arms each chunk as its own sum is taken, in the order the sums end; completes
    /// the relay of a `Held` root or a node that holds all.
    async fn sum_held(self: Arc<Self>) {
        let todo: Vec<usize> = {
            let st = self.lock();
            (0..st.held.len()).filter(|&i| st.held[i]).collect()
        };
        let descs: Vec<_> = todo.iter().map(|&i| self.dest.0[i]).collect();
        let mut sums = match self.agent.crcs_of(&descs) {
            Ok(sums) => sums,
            Err(e) => {
                let mut st = self.lock();
                self.shut(
                    &mut st,
                    &format!("the destination of the held chunks: {e}"),
                    e,
                );
                return;
            }
        };
        while let Some((k, crc)) = sums.recv().await {
            let mut st = self.lock();
            if st.state == RelayState::Closed {
                return;
            }
            let i = todo[k];
            st.crcs[i] = Some(crc);
            Span::mark(&mut st.sum, self.started.elapsed().as_secs_f64());
            #[cfg(test)]
            st.summed.push(i);
            self.arm(&mut st, [i]);
            self.complete_if_held(&mut st);
            self.changed.send_modify(|v| *v += 1);
        }
    }

    fn info(&self) -> RelayInfo {
        let st = self.lock();
        RelayInfo {
            id: self.params.id.clone(),
            peer: self.params.peer.clone(),
            state: st.state,
            held: (0..st.crcs.len())
                .filter(|&i| st.crcs[i].is_some())
                .collect(),
            sources: (st.reading.iter())
                .flat_map(|r| r.sources.iter())
                .filter(|s| !s.failed)
                .map(|s| s.from.clone())
                .collect(),
            edges: st.edges.keys().cloned().collect(),
        }
    }
}

impl Agent {
    /// Starts a relay into `dest`, one host descriptor for each chunk, in this process's own
    /// memory, which the relay writes and never frees. `Invalid` for an id this agent has a
    /// relay of, a `dest` of other lengths than the chunks', or a `have` that is not a chunk set,
    /// or an agent that takes no CRC-32C of bytes as they land
    /// ([`crate::AgentConfig::chunk_crc`]), since a relay checks every chunk. A `Held` root holds
    /// every chunk, whatever its `have` says.
    pub fn relay(&self, params: RelayParams, dest: DescList) -> Result<Relay, Error> {
        params.chunks.check()?;
        params.chunks.check_have(&params.have)?;
        let n = params.chunks.count();
        if self.host_lens(&dest)? != params.chunks.lens {
            return Err(Error::Invalid(format!(
                "the destination of relay {} is not cut as its chunks are",
                params.id
            )));
        }
        if !self.takes_crcs() {
            return Err(Error::Invalid(
                "a relay needs an agent that takes the CRC-32C of bytes as they land".into(),
            ));
        }
        if params.deadline.is_zero() {
            return Err(Error::Invalid("a relay with a deadline of 0".into()));
        }
        let mut held = vec![false; n];
        match params.role {
            Role::Root {
                root: RootKind::Held,
            } => held = vec![true; n],
            _ => params.have.iter().for_each(|&i| held[i] = true),
        }
        let held_at_start = held.iter().filter(|&&h| h).count();
        let state = match params.role {
            Role::Root {
                root: RootKind::Pending,
            } => RelayState::Staging,
            _ => RelayState::Idle,
        };
        let now = Instant::now();
        let started_unix_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64());
        let shared = Arc::new(Shared {
            agent: self.clone(),
            deadline: now + params.deadline,
            started: now,
            started_unix_s,
            dest,
            state: Mutex::new(State {
                state,
                held,
                crcs: vec![None; n],
                held_at_start,
                committed: false,
                reading: None,
                queued: Vec::new(),
                added: BTreeSet::new(),
                edges: BTreeMap::new(),
                egress: BTreeMap::new(),
                log: Vec::new(),
                ended: None,
                complete_s: None,
                first_chunk_s: None,
                bytes: 0,
                sources: Vec::new(),
                corrupt: Vec::new(),
                repairs: 0,
                reads: 0,
                recv: None,
                sum: None,
                arm: None,
                crc_at_start: self.crc_seconds(),
                #[cfg(test)]
                summed: Vec::new(),
            }),
            changed: watch::channel(0).0,
            tasks: Mutex::default(),
            timer: Mutex::default(),
            params,
        });
        {
            let mut relays = self.relay_registry().lock().unwrap();
            relays.retain(|_, r| r.strong_count() > 0);
            if relays.contains_key(&shared.params.id) {
                return Err(Error::Invalid(format!(
                    "agent {} has a relay {} already",
                    self.name(),
                    shared.params.id
                )));
            }
            relays.insert(shared.params.id.clone(), Arc::downgrade(&shared));
        }
        let me = shared.clone();
        let timer = self.spawn(async move {
            tokio::time::sleep_until(me.deadline).await;
            let mut st = me.lock();
            me.shut(&mut st, "deadline", Error::Cancelled);
        });
        *shared.timer.lock().unwrap() = Some(timer);
        if held_at_start > 0 {
            shared.track(self.spawn(shared.clone().sum_held()));
        }
        Ok(Relay { shared })
    }

    /// The relays of this agent whose id starts with `id_prefix`: the survey a coordinator
    /// resumes from, and the sweep key of an abandoned broadcast.
    pub fn relays(&self, id_prefix: &str) -> Vec<RelayInfo> {
        let open: Vec<Arc<Shared>> = (self
            .relay_registry()
            .lock()
            .unwrap()
            .range(id_prefix.to_string()..))
        .take_while(|(id, _)| id.starts_with(id_prefix))
        .filter_map(|(_, r)| r.upgrade())
        .collect();
        open.iter().map(|r| r.info()).collect()
    }
}

impl Relay {
    /// The chunks held from the start, in the order they were armed.
    #[cfg(test)]
    pub(crate) fn summed(&self) -> Vec<usize> {
        self.shared.lock().summed.clone()
    }

    /// Adds a source: the chunks this relay lacks are also read from `from`, whose grant for this
    /// relay is `grant` and whose agent is `peer`. A source added while the relay reads joins the
    /// running read, and no chunk window is read twice ([`crate::Posted::add_source`]); one added
    /// to a `Starved` relay resumes it with the chunks it holds. `Invalid` once the relay is
    /// `Complete` or `Closed`, of a root, or for a source it has.
    pub fn add_source(&self, from: &str, peer: Peer, grant: Grant) -> Result<(), Error> {
        let s = &self.shared;
        let mut guard = s.lock();
        let st = &mut *guard;
        match st.state {
            RelayState::Complete | RelayState::Closed => {
                return Err(Error::Invalid(format!(
                    "a source is added to a relay that is {:?}",
                    st.state
                )));
            }
            _ if matches!(s.params.role, Role::Root { .. }) => {
                return Err(Error::Invalid("a root reads from no source".into()));
            }
            _ => {}
        }
        let live = (st.reading.iter()).flat_map(|r| r.sources.iter());
        let has = { live }.any(|l| l.from == from && !l.failed);
        if has || st.queued.iter().any(|q| q.from == from) {
            return Err(Error::Invalid(format!(
                "the relay reads from {from} already"
            )));
        }
        let source = Source {
            from: from.to_string(),
            peer,
            grant,
        };
        let state = st.state;
        let added = match &mut st.reading {
            Some(r) => {
                let copy = vec![(source.peer.clone(), source.grant.clone())];
                match r.posted.add_source(copy) {
                    Ok(k) => {
                        assert_eq!(
                            k,
                            r.sources.len(),
                            "sources of a read are numbered in order"
                        );
                        r.sources.push(Live {
                            from: source.from.clone(),
                            failed: false,
                            dropped: false,
                        });
                        Ok(())
                    }
                    // The read has ended, or the source is not a copy of the chunks: planning
                    // the source with the ones queued says which.
                    Err(Error::Invalid(_)) => {
                        let mut copies: Vec<_> = (st.queued.iter())
                            .map(|q| vec![(q.peer.clone(), q.grant.clone())])
                            .collect();
                        copies.push(vec![(source.peer.clone(), source.grant.clone())]);
                        s.plan_read(st, copies).map(|_| st.queued.push(source))
                    }
                    Err(e) => Err(e),
                }
            }
            None => s.start_read(st, vec![source]),
        };
        added?;
        st.added.insert(from.to_string());
        if state == RelayState::Starved {
            st.repairs += 1;
            let sources = vec![from.to_string()];
            s.push(st, RelayEvent::Reattached { sources });
        } else if state == RelayState::Reading {
            st.repairs += 1;
        }
        s.changed.send_modify(|v| *v += 1);
        Ok(())
    }

    /// Fails the source `from` as [`crate::Posted::fail_source`] does, for `why`. A source that
    /// has failed already, or whose read has ended, is dropped: not an error. `Invalid` for a
    /// source that was never added.
    pub fn drop_source(&self, from: &str, why: &str) -> Result<(), Error> {
        let mut st = self.shared.lock();
        if let Some(k) = st.queued.iter().position(|q| q.from == from) {
            st.queued.remove(k);
            return Ok(());
        }
        let reading = st.reading.as_mut();
        let live = reading.and_then(|r| {
            let k = r.sources.iter().position(|l| l.from == from && !l.failed)?;
            r.sources[k].dropped = true;
            Some((r.posted.clone(), k))
        });
        let Some((posted, k)) = live else {
            if st.added.contains(from) {
                return Ok(());
            }
            return Err(Error::Invalid(format!("the relay has no source {from}")));
        };
        posted.fail_source(k, why)
    }

    /// Opens an edge to `child`: one pending grant (one use) over the chunks, for the child to
    /// read, with the chunks held armed at once and each later chunk armed as it lands, with
    /// the CRC-32C it landed with. `Invalid` for a child that has an open edge.
    pub fn open_edge(&self, child: &str) -> Result<Grant, Error> {
        let s = &self.shared;
        let mut st = s.lock();
        if st.state == RelayState::Closed {
            return Err(Error::Invalid(
                "an edge is opened of a relay that is closed".into(),
            ));
        }
        if st.edges.contains_key(child) {
            return Err(Error::Invalid(format!("the relay has an edge to {child}")));
        }
        let sizes: Vec<_> = s.chunks().lens.iter().map(|&len| (len, None)).collect();
        let grant = s
            .agent
            .expose_pending(&sizes, ExposeOpts::read(s.remaining()))?;
        let armed = vec![false; sizes.len()];
        let edge = Edge {
            grant: grant.clone(),
            armed,
        };
        st.edges.insert(child.to_string(), edge);
        s.arm(&mut st, 0..sizes.len());
        s.changed.send_modify(|v| *v += 1);
        Ok(grant)
    }

    /// Withdraws and revokes `child`'s grant, ending only that edge. A child with no open edge
    /// is not an error.
    pub fn close_edge(&self, child: &str) {
        let s = &self.shared;
        let mut st = s.lock();
        if let Some(edge) = st.edges.remove(child) {
            s.track(s.end_grants(vec![edge.grant]));
            s.changed.send_modify(|v| *v += 1);
        }
    }

    /// Of a `Pending` root: chunk `chunk`'s bytes are in the destination, with `sum` if the
    /// caller has taken it (a CRC-32C is armed as given; a device checksum, or none, is
    /// replaced by the chunk's CRC-32C, taken once). Arms the chunk on every open edge, except
    /// the last chunk of the grid: that one is landed like the others, and held back until
    /// [`Self::commit`] arms it. `Invalid` for another role, a chunk landed twice, or a chunk
    /// that is not in the grid.
    pub fn land(&self, chunk: usize, sum: Option<Sum>) -> Result<(), Error> {
        let s = &self.shared;
        let n = s.chunks().count();
        {
            let st = s.lock();
            if !s.pending_root() || st.state != RelayState::Staging {
                return Err(Error::Invalid("only a staging root lands chunks".into()));
            }
            if chunk >= n || st.held[chunk] {
                return Err(Error::Invalid(format!(
                    "chunk {chunk} of {n} is not a chunk to land"
                )));
            }
        }
        let crc = match sum {
            Some(Sum::Crc32c(crc)) => crc,
            _ => s.agent.crc_of(&s.dest.0[chunk])?,
        };
        let mut st = s.lock();
        if st.state != RelayState::Staging || st.held[chunk] {
            return Err(Error::Invalid(format!(
                "chunk {chunk} landed twice, or the relay ended"
            )));
        }
        s.sum_taken(&mut st, chunk, crc);
        let bytes = s.chunks().lens[chunk];
        st.bytes += bytes;
        st.first_chunk_s
            .get_or_insert(s.started.elapsed().as_secs_f64());
        s.push(&mut st, RelayEvent::Landed { chunks: 1, bytes });
        Ok(())
    }

    /// Of a `Pending` root: arms the held-back last chunk on every open edge, and on every edge
    /// opened after, and the root is `Complete`. Called once every chunk of the grid, the last
    /// included, has landed ([`Self::land`]); with any chunk not landed it is `Invalid` at once,
    /// naming the first such chunk, and arms nothing.
    pub fn commit(&self) -> Result<(), Error> {
        let s = &self.shared;
        let mut st = s.lock();
        if !s.pending_root() || st.state != RelayState::Staging {
            return Err(Error::Invalid("only a staging root commits".into()));
        }
        if let Some(i) = st.held.iter().position(|&h| !h) {
            return Err(Error::Invalid(format!("chunk {i} has not landed")));
        }
        // A chunk held from the start that the relay has not summed yet.
        for i in 0..st.crcs.len() {
            if st.crcs[i].is_none() {
                st.crcs[i] = Some(s.agent.crc_of(&s.dest.0[i])?);
            }
        }
        st.committed = true;
        let last = s.chunks().count() - 1;
        s.arm(&mut st, [last]);
        s.complete(&mut st);
        Ok(())
    }

    /// Ends the relay as failed, of whatever role. Every edge is revoked, so no child completes
    /// from it, and the relay is `Closed`.
    pub fn fail(&self, why: &str) {
        let s = &self.shared;
        let mut st = s.lock();
        s.shut(&mut st, why, Error::PeerFailed(why.to_string()));
    }

    /// The relay's events as they happen: all of them from its start.
    pub fn watch(&self) -> RelayWatch {
        RelayWatch {
            shared: self.shared.clone(),
            next: 0,
            changed: self.shared.changed.subscribe(),
        }
    }

    /// Resolves once every chunk is held and checked, or with the error that ended the relay
    /// first: `Cancelled` for [`Self::close`] or the deadline.
    pub async fn done(&self) -> Result<RelayReport, Error> {
        let s = &self.shared;
        let mut changed = s.changed.subscribe();
        loop {
            {
                let st = s.lock();
                if st.complete_s.is_some() {
                    return Ok(s.report(&st));
                }
                if let Some(e) = &st.ended {
                    return Err(e.clone());
                }
            }
            changed.changed().await.expect("a relay holds its sender");
        }
    }

    /// Cancels the read, withdraws and revokes every edge grant the relay made, and joins its
    /// tasks. The caller's memory is not freed or written afterwards. Idempotent.
    pub async fn close(&self) {
        let s = &self.shared;
        {
            let mut st = s.lock();
            s.shut(&mut st, "closed", Error::Cancelled);
        }
        if let Some(timer) = s.timer.lock().unwrap().take() {
            timer.abort();
        }
        loop {
            let tasks = std::mem::take(&mut *s.tasks.lock().unwrap());
            if tasks.is_empty() {
                return;
            }
            for task in tasks {
                // A task that panicked has told its panic to the test or process that ran it.
                let _ = task.await;
            }
        }
    }
}

/// A relay's events as they happen, pushed and coalesced as [`crate::CopiesWatch`] is.
pub struct RelayWatch {
    shared: Arc<Shared>,
    next: usize,
    changed: watch::Receiver<u64>,
}

impl RelayWatch {
    /// The events since the last call, in order.
    pub fn events(&mut self) -> Vec<RelayEvent> {
        let st = self.shared.lock();
        let mut events: Vec<RelayEvent> = Vec::new();
        for ev in &st.log[self.next..] {
            match (events.last_mut(), ev) {
                (
                    Some(RelayEvent::Landed { chunks, bytes }),
                    RelayEvent::Landed {
                        chunks: more,
                        bytes: more_bytes,
                    },
                ) => {
                    *chunks += more;
                    *bytes += more_bytes;
                }
                _ => events.push(ev.clone()),
            }
        }
        self.next = st.log.len();
        events
    }

    /// Resolves once there are events not yet read: true; false once the relay is `Closed` and
    /// every event has been read.
    pub async fn changed(&mut self) -> bool {
        loop {
            self.changed.borrow_and_update();
            {
                let st = self.shared.lock();
                if self.next < st.log.len() {
                    return true;
                }
                if st.state == RelayState::Closed {
                    return false;
                }
            }
            self.changed
                .changed()
                .await
                .expect("a relay holds its sender");
        }
    }
}
