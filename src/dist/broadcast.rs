//! The coordinator's side of a broadcast: [`Broadcast`] is a state machine with no I/O, threads
//! or sockets. The caller sends each [`Order`] to its peer's process, feeds back each
//! [`RelayEvent`] and each answer to an `OpenEdge`, and stores [`Broadcast::snapshot`] with its
//! own state. Events of different peers may arrive in any interleaving.
//!
//! Policy stays with the caller: which peers, when a peer is gone ([`Broadcast::mark_suspect`]),
//! whether a failed root is replaced, and a fallback to the original source, which is
//! [`Broadcast::add_peer`] of that source.

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::relay::{
    FailKind, RelayEvent, RelayInfo, RelayParams, RelayReport, RelayState, Role, RootKind,
};
use super::{opt_secs, secs, Chunks, Layout, PeerSpec, Tree};
use crate::Error;

/// How a broadcast repairs and times itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BroadcastOpts {
    /// The readers a peer serves at most ([`super::Layout::fan_out`]): the `k` of the tree builders.
    pub fan_out: usize,
    /// The repairs a holder serves at once, over its edges to the peers it repairs.
    pub repairs_per_holder: usize,
    /// The most sources a peer reads from at once.
    pub max_sources: usize,
    /// A source that lands nothing for this long while others are live fails
    /// ([`RelayParams::stall`]).
    #[serde(with = "opt_secs", default)]
    pub stall: Option<Duration>,
    /// The nodes close themselves this long after they start ([`RelayParams::deadline`]).
    #[serde(with = "secs")]
    pub deadline: Duration,
}

impl Default for BroadcastOpts {
    /// `fan_out` 2, `repairs_per_holder` 2, `max_sources` 4, no stall bound, a `deadline` of an
    /// hour.
    fn default() -> Self {
        Self {
            fan_out: 2,
            repairs_per_holder: 2,
            max_sources: 4,
            stall: None,
            deadline: Duration::from_secs(3600),
        }
    }
}

/// A step the caller carries out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Order {
    /// `peer`'s process starts a relay ([`crate::Agent::relay`]) over memory of its own.
    Spawn { peer: String, params: RelayParams },
    /// `holder`'s relay opens an edge to `child` ([`crate::dist::relay::Relay::open_edge`]); the
    /// grant it returns goes back as [`Broadcast::on_grant`].
    OpenEdge { holder: String, child: String },
    /// `peer`'s relay adds `from` as a source ([`crate::dist::relay::Relay::add_source`]): `meta`
    /// is `from`'s [`crate::Agent::local_meta`], `grant` the edge `from` opened for `peer`,
    /// both as the order carries them (a serialized [`crate::Grant`]).
    AddSource {
        peer: String,
        from: String,
        #[serde(with = "super::hex_bytes")]
        meta: Vec<u8>,
        #[serde(with = "super::hex_bytes")]
        grant: Vec<u8>,
    },
    /// `peer`'s relay drops the source `from` ([`crate::dist::relay::Relay::drop_source`]).
    DropSource {
        peer: String,
        from: String,
        why: String,
    },
    /// `holder`'s relay closes its edge to `child` ([`crate::dist::relay::Relay::close_edge`]).
    CloseEdge { holder: String, child: String },
    /// `peer`'s relay closes ([`crate::dist::relay::Relay::close`]).
    Close { peer: String },
}

/// Where a peer stands in its broadcast.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerStatus {
    /// Has no relay yet or reads nothing yet.
    Waiting,
    Reading,
    /// Every source failed and the plan is finding it another.
    Starved,
    /// Every chunk is held and checked.
    Complete,
    /// No eligible holder is left for it: the caller decides.
    Stuck,
    Closed,
}

/// What a broadcast did at one peer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeerReport {
    pub id: String,
    /// The parent of the initial tree, or of a late joiner's placement.
    pub parent: Option<String>,
    /// Its depth in that tree.
    pub depth: usize,
    pub status: PeerStatus,
    /// The chunks it holds.
    pub held: Vec<usize>,
    pub bytes: u64,
    pub seconds: f64,
    /// The sources it actually read from.
    pub sources: Vec<String>,
    pub repairs: usize,
}

/// Why a broadcast ended without every peer complete.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Failure {
    /// A `Pending` root failed or closed without committing, so no holder has the missing
    /// chunks. The caller supplies another copy with [`Broadcast::add_peer`].
    RootFailed,
    /// [`Broadcast::cancel`] of the whole broadcast.
    Cancelled,
}

/// How a broadcast is going.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BroadcastStatus {
    Running,
    /// Every peer is `Complete`.
    Complete,
    Failed {
        failure: Failure,
    },
}

/// The broadcast's report: its status and each peer's, in peer order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BroadcastReport {
    pub status: BroadcastStatus,
    pub peers: Vec<PeerReport>,
}

/// What the plan knows of one peer.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Node {
    status: PeerStatus,
    /// Reads from none of the broadcast's peers: its bytes are in its own memory.
    root: bool,
    /// The parent of the initial tree, or of the joiner's placement.
    parent: Option<String>,
    depth: usize,
    /// The chunks known held: those the peer started with, every chunk once it is complete, and
    /// what a survey reports. A lower bound in between, since events count chunks.
    held: Vec<usize>,
    /// The chunks its relay has reported landed.
    landed: usize,
    bytes: u64,
    seconds: f64,
    /// The sources a complete peer read from, as its relay reports them.
    used: Vec<String>,
    /// The sources added after the first.
    repairs: usize,
    /// Never given a reader: its relay closed, or the caller or two readers distrust it.
    suspect: bool,
    /// The holders that failed this peer, which are not offered to it again.
    failed_by: BTreeSet<usize>,
    /// The readers that named this peer as a failed source.
    named_by: BTreeSet<usize>,
}

/// A grant of `holder` for `child`, asked for or answered.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Edge {
    holder: usize,
    child: usize,
    /// Opened to repair `child`, so it counts against the holder's `repairs_per_holder`; an edge
    /// of the tree or of a join does not.
    repair: bool,
    /// The holder has answered the `OpenEdge` and the child has the grant.
    granted: bool,
}

/// The plan of one broadcast.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Broadcast {
    id: String,
    root: RootKind,
    opts: BroadcastOpts,
    layout: Layout,
    /// One for each peer of the layout, in its order. A peer is never removed, so an index
    /// stands for the same peer for the life of the plan.
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    cancelled: bool,
}

/// The version of [`Broadcast::snapshot`].
const SNAPSHOT_VERSION: u32 = 1;

#[derive(Serialize)]
struct SnapshotRef<'a> {
    v: u32,
    plan: &'a Broadcast,
}

#[derive(Deserialize)]
struct Snapshot {
    v: u32,
    plan: Broadcast,
}

fn shared_prefix(a: &[String], b: &[String]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl Broadcast {
    /// A plan for `peers` over `tree`, from a root of `root` kind. `Invalid` unless the arguments
    /// make a [`super::Layout`], peer 0, the root, is a root and not `leaf_only`, and
    /// `max_sources` is at least 1.
    pub fn new(
        id: &str,
        chunks: Chunks,
        mut peers: Vec<PeerSpec>,
        tree: Tree,
        root: RootKind,
        opts: BroadcastOpts,
    ) -> Result<Broadcast, Error> {
        if opts.max_sources == 0 {
            return Err(Error::Invalid("max_sources of 0".into()));
        }
        match peers.first_mut() {
            None => return Err(Error::Invalid("a broadcast without a root".into())),
            Some(p) if p.leaf_only => return Err(Error::Invalid("the root is a standby".into())),
            Some(p) if root == RootKind::Held => p.have = (0..chunks.lens.len()).collect(),
            Some(_) => {}
        }
        let layout = Layout::new(chunks, peers, tree, opts.fan_out)?;
        if layout.tree.parent[0].is_some() {
            return Err(Error::Invalid("the root reads from a peer".into()));
        }
        let nodes = (0..layout.peers.len())
            .map(|i| {
                let parent = layout.tree.parent[i].map(|p| layout.peers[p].id.clone());
                let root = layout.tree.parent[i].is_none()
                    && (i == 0 || layout.chunks.missing(&layout.peers[i].have).is_empty());
                Node::new(&layout.peers[i], root, parent, layout.tree.depth(i))
            })
            .collect();
        Ok(Broadcast {
            id: id.to_string(),
            root,
            opts,
            layout,
            nodes,
            edges: vec![],
            cancelled: false,
        })
    }

    /// The first orders: a `Spawn` for each peer, root first, and the `OpenEdge` of each edge of
    /// the tree.
    pub fn start(&mut self) -> Vec<Order> {
        let mut out: Vec<Order> = (0..self.nodes.len()).map(|i| self.spawn(i)).collect();
        for read in self.layout.reads() {
            self.open(read.source, read.reader, false, &mut out);
        }
        self.rebalance(&mut out);
        out
    }

    /// `peer`'s relay reported `ev`. A failed source, or a `Starved` peer, is answered with
    /// `OpenEdge` at up to `max_sources` eligible holders: any holder that is `Complete`, or
    /// `Reading` with chunks armed, not suspect for the reader, serving fewer than
    /// `repairs_per_holder` repairs, sharing the longest `place` prefix first, then the least
    /// loaded; never one that reads from the reader, directly or not. With no eligible holder the
    /// peer is `Stuck`, and the plan tries again when a holder appears or an edge frees. An event
    /// of a peer the plan does not know, or one that is closed, changes nothing.
    pub fn on_event(&mut self, peer: &str, ev: RelayEvent) -> Vec<Order> {
        let mut out = vec![];
        let Some(i) = self.index(peer) else {
            return out;
        };
        if self.cancelled || self.nodes[i].status == PeerStatus::Closed {
            return out;
        }
        let done = self.nodes[i].status == PeerStatus::Complete;
        match ev {
            RelayEvent::Closed { .. } => self.lose(i, &mut out),
            _ if done => {}
            RelayEvent::Landed { chunks, bytes } => {
                let n = &mut self.nodes[i];
                n.landed += chunks;
                n.bytes += bytes;
                if n.status == PeerStatus::Waiting {
                    n.status = PeerStatus::Reading;
                }
            }
            RelayEvent::SourceFailed { from, fail, .. } => {
                self.source_failed(i, &from, fail, &mut out)
            }
            RelayEvent::Starved { .. } => self.starved(i, &mut out),
            RelayEvent::Reattached { .. } => self.nodes[i].status = PeerStatus::Reading,
            RelayEvent::Complete { report } => self.complete(i, report, &mut out),
        }
        self.rebalance(&mut out);
        out
    }

    /// `holder`'s answer to an `OpenEdge` for `child`: the serialized grant, which goes to
    /// `child` as an `AddSource`. An answer to an edge the plan no longer wants is dropped.
    pub fn on_grant(&mut self, holder: &str, child: &str, grant: Vec<u8>) -> Vec<Order> {
        let (Some(h), Some(c)) = (self.index(holder), self.index(child)) else {
            return vec![];
        };
        let Some(edge) = self
            .edges
            .iter_mut()
            .find(|e| e.holder == h && e.child == c && !e.granted)
        else {
            return vec![];
        };
        edge.granted = true;
        let repair = edge.repair;
        let n = &mut self.nodes[c];
        n.repairs += usize::from(repair);
        if matches!(
            n.status,
            PeerStatus::Waiting | PeerStatus::Starved | PeerStatus::Stuck
        ) {
            n.status = PeerStatus::Reading;
        }
        vec![Order::AddSource {
            peer: child.to_string(),
            from: holder.to_string(),
            meta: self.layout.peers[h].meta.clone(),
            grant,
        }]
    }

    /// The one call that brings a peer into the broadcast: a late joiner, a replacement for a
    /// failed holder, or a replacement root (`p.have` every chunk), through which the peers a
    /// failed root starved read again with their landed chunks kept. The placement is
    /// [`super::Layout::add_peer`]; the orders are a `Spawn` for `p`, and an `OpenEdge` for each read
    /// that placement made. `p.have` is honored: those chunks are not read again. A peer the
    /// layout leaves without a source reads from a repair edge as soon as a holder can serve it.
    /// `Invalid` for a cancelled broadcast, or what [`super::Layout::add_peer`] refuses.
    pub fn add_peer(&mut self, p: PeerSpec) -> Result<Vec<Order>, Error> {
        if self.cancelled {
            return Err(Error::Invalid("the broadcast is cancelled".into()));
        }
        let starved: Vec<usize> = (0..self.nodes.len())
            .filter(|&i| self.needs_source(i))
            .collect();
        for &s in &starved {
            self.layout.tree.parent[s] = None;
        }
        let reads = self.layout.add_peer(p, &starved)?;
        let new = self.nodes.len();
        let spec = &self.layout.peers[new];
        let source = reads.iter().find(|r| r.reader == new).map(|r| r.source);
        let is_root = source.is_none() && self.layout.chunks.missing(&spec.have).is_empty();
        let depth = source.map_or(0, |s| self.nodes[s].depth + 1);
        let parent = source.map(|s| self.layout.peers[s].id.clone());
        self.nodes.push(Node::new(spec, is_root, parent, depth));
        let mut out = vec![self.spawn(new)];
        for read in reads {
            if read.reader == new || self.eligible(read.reader, read.source) {
                self.open(read.source, read.reader, false, &mut out);
            } else {
                self.layout.tree.parent[read.reader] = None;
            }
        }
        self.rebalance(&mut out);
        Ok(out)
    }

    /// The caller knows `peer` is gone (its process died, its host was cordoned): it is suspect
    /// for every reader, never chosen as a holder, and the peers that read from it are told to
    /// drop it and repaired. Nobody tells `peer`.
    pub fn mark_suspect(&mut self, peer: &str) -> Vec<Order> {
        let mut out = vec![];
        if let Some(i) = self.index(peer) {
            self.lose(i, &mut out);
            self.rebalance(&mut out);
        }
        out
    }

    /// Closes `peer`'s relay and its edges, and repairs its readers, or with `None` closes every
    /// relay of the broadcast, which then `Failed` with `Cancelled`.
    pub fn cancel(&mut self, peer: Option<&str>) -> Vec<Order> {
        let mut out = vec![];
        match peer {
            Some(peer) => {
                let Some(i) = self.index(peer) else {
                    return out;
                };
                if self.nodes[i].status == PeerStatus::Closed {
                    return out;
                }
                out.push(Order::Close {
                    peer: peer.to_string(),
                });
                self.lose(i, &mut out);
                self.nodes[i].status = PeerStatus::Closed;
                self.rebalance(&mut out);
            }
            None => {
                for (i, n) in self.nodes.iter_mut().enumerate() {
                    if n.status != PeerStatus::Closed {
                        out.push(Order::Close {
                            peer: self.layout.peers[i].id.clone(),
                        });
                        n.status = PeerStatus::Closed;
                    }
                }
                self.edges.clear();
                self.cancelled = true;
            }
        }
        out
    }

    pub fn report(&self) -> BroadcastReport {
        let peers = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| PeerReport {
                id: self.layout.peers[i].id.clone(),
                parent: n.parent.clone(),
                depth: n.depth,
                status: n.status,
                held: n.held.clone(),
                bytes: n.bytes,
                seconds: n.seconds,
                sources: if n.status == PeerStatus::Complete {
                    n.used.clone()
                } else {
                    self.edges
                        .iter()
                        .filter(|e| e.child == i && e.granted)
                        .map(|e| self.layout.peers[e.holder].id.clone())
                        .collect()
                },
                repairs: n.repairs,
            })
            .collect();
        BroadcastReport {
            status: self.status(),
            peers,
        }
    }

    /// The plan's state, which [`Self::resume`] rebuilds the plan from, with the root kind
    /// and the options. JSON, with a `v` field.
    pub fn snapshot(&self) -> Vec<u8> {
        let snapshot = SnapshotRef {
            v: SNAPSHOT_VERSION,
            plan: self,
        };
        serde_json::to_vec(&snapshot).expect("a plan encodes")
    }

    /// Rebuilds the plan from a snapshot and the survey of every node ([`crate::Agent::relays`]),
    /// which wins for chunk state, sources and open edges; a node missing from the survey is
    /// `Closed`. Returns the orders that continue the broadcast: the close of each edge whose
    /// grant the old coordinator did not pass on, and the repair of each peer left without a
    /// source. `Invalid` for a snapshot of another `v` or one that is not a snapshot.
    pub fn resume(
        snapshot: &[u8],
        survey: Vec<RelayInfo>,
    ) -> Result<(Broadcast, Vec<Order>), Error> {
        let saved: Snapshot = serde_json::from_slice(snapshot)
            .map_err(|e| Error::Invalid(format!("not a broadcast snapshot: {e}")))?;
        if saved.v != SNAPSHOT_VERSION {
            return Err(Error::Invalid(format!(
                "a snapshot of version {}, not {SNAPSHOT_VERSION}",
                saved.v
            )));
        }
        let mut plan = saved.plan;
        plan.layout.check()?;
        let n = plan.layout.peers.len();
        if plan.nodes.len() != n || plan.edges.iter().any(|e| e.holder >= n || e.child >= n) {
            return Err(Error::Invalid("a snapshot of an inconsistent plan".into()));
        }
        let mut out = vec![];
        if plan.cancelled {
            return Ok((plan, out));
        }
        let infos: Vec<Option<&RelayInfo>> = (0..n)
            .map(|i| {
                let peer = &plan.layout.peers[i].id;
                survey.iter().find(|r| r.id == plan.id && r.peer == *peer)
            })
            .collect();
        for (node, info) in plan.nodes.iter_mut().zip(&infos) {
            let Some(info) = info.filter(|_| node.status != PeerStatus::Closed) else {
                continue;
            };
            node.held = info.held.clone();
            node.landed = node.landed.max(info.held.len());
            node.status = match info.state {
                RelayState::Complete => PeerStatus::Complete,
                RelayState::Starved => PeerStatus::Starved,
                RelayState::Idle => PeerStatus::Waiting,
                RelayState::Reading | RelayState::Staging => PeerStatus::Reading,
                RelayState::Closed => node.status,
            };
        }
        let old = std::mem::take(&mut plan.edges);
        for (child, info) in infos.iter().enumerate() {
            let status = plan.nodes[child].status;
            let Some(info) =
                info.filter(|_| !matches!(status, PeerStatus::Complete | PeerStatus::Closed))
            else {
                continue;
            };
            for source in &info.sources {
                let Some(holder) = plan.index(source) else {
                    continue;
                };
                let repair = old
                    .iter()
                    .any(|e| e.holder == holder && e.child == child && e.repair);
                plan.edges.push(Edge {
                    holder,
                    child,
                    repair,
                    granted: true,
                });
            }
        }
        // An edge the holder has open that no reader holds the grant of is closed, since the
        // grant went with the old coordinator.
        for (holder, info) in infos.iter().enumerate() {
            let Some(info) = info.filter(|_| plan.nodes[holder].status != PeerStatus::Closed)
            else {
                continue;
            };
            for child in &info.edges {
                let held = plan.index(child).is_some_and(|c| {
                    plan.edges
                        .iter()
                        .any(|e| e.holder == holder && e.child == c)
                });
                if !held {
                    out.push(Order::CloseEdge {
                        holder: plan.layout.peers[holder].id.clone(),
                        child: child.clone(),
                    });
                }
            }
        }
        for (i, info) in infos.iter().enumerate() {
            let gone = info.is_none_or(|r| r.state == RelayState::Closed);
            if gone && plan.nodes[i].status != PeerStatus::Closed {
                plan.lose(i, &mut out);
            }
        }
        plan.rebalance(&mut out);
        Ok((plan, out))
    }

    fn index(&self, id: &str) -> Option<usize> {
        self.layout.peers.iter().position(|p| p.id == id)
    }

    fn name(&self, i: usize) -> String {
        self.layout.peers[i].id.clone()
    }

    fn status(&self) -> BroadcastStatus {
        if self.cancelled {
            return BroadcastStatus::Failed {
                failure: Failure::Cancelled,
            };
        }
        let open: Vec<&Node> = (self.nodes.iter())
            .filter(|n| n.status != PeerStatus::Closed)
            .collect();
        if !open.is_empty() && open.iter().all(|n| n.status == PeerStatus::Complete) {
            BroadcastStatus::Complete
        } else if open
            .iter()
            .any(|n| !n.suspect && (n.root || n.status == PeerStatus::Complete))
        {
            BroadcastStatus::Running
        } else {
            BroadcastStatus::Failed {
                failure: Failure::RootFailed,
            }
        }
    }

    fn spawn(&self, i: usize) -> Order {
        let spec = &self.layout.peers[i];
        let role = match (self.nodes[i].root, i) {
            (false, _) => Role::Node,
            (true, 0) => Role::Root { root: self.root },
            (true, _) => Role::Root {
                root: RootKind::Held,
            },
        };
        Order::Spawn {
            peer: spec.id.clone(),
            params: RelayParams {
                id: self.id.clone(),
                peer: spec.id.clone(),
                role,
                chunks: self.layout.chunks.clone(),
                have: spec.have.clone(),
                deadline: self.opts.deadline,
                stall: self.opts.stall,
            },
        }
    }

    fn open(&mut self, holder: usize, child: usize, repair: bool, out: &mut Vec<Order>) {
        self.edges.push(Edge {
            holder,
            child,
            repair,
            granted: false,
        });
        out.push(Order::OpenEdge {
            holder: self.name(holder),
            child: self.name(child),
        });
    }

    /// Drops the edge of `holder` for `child` from the plan, and has `holder` close it unless
    /// `holder` is a peer nobody is told anything. Whether there was one.
    fn close(&mut self, holder: usize, child: usize, out: &mut Vec<Order>) -> bool {
        let Some(at) = (self.edges.iter()).position(|e| e.holder == holder && e.child == child)
        else {
            return false;
        };
        self.edges.remove(at);
        let h = &self.nodes[holder];
        if !h.suspect && h.status != PeerStatus::Closed {
            out.push(Order::CloseEdge {
                holder: self.name(holder),
                child: self.name(child),
            });
        }
        true
    }

    /// Closes every edge that feeds `child`.
    fn close_feeders(&mut self, child: usize, out: &mut Vec<Order>) {
        let holders: Vec<usize> = (self.edges.iter())
            .filter(|e| e.child == child)
            .map(|e| e.holder)
            .collect();
        for holder in holders {
            self.close(holder, child, out);
        }
    }

    /// Whether `holder` waits for chunks that `reader` has to give, through the edges asked for.
    fn waits_on(&self, holder: usize, reader: usize) -> bool {
        let mut seen = vec![false; self.nodes.len()];
        let mut stack = vec![holder];
        while let Some(x) = stack.pop() {
            if x == reader {
                return true;
            }
            if !std::mem::replace(&mut seen[x], true) {
                stack.extend(
                    (self.edges.iter())
                        .filter(|e| e.child == x)
                        .map(|e| e.holder),
                );
            }
        }
        false
    }

    /// Whether `holder` has chunks to arm for readers: it is complete, or has landed one, or
    /// started with some.
    fn armed(&self, holder: usize) -> bool {
        let n = &self.nodes[holder];
        !n.suspect
            && matches!(
                n.status,
                PeerStatus::Waiting | PeerStatus::Reading | PeerStatus::Complete
            )
            && (n.status == PeerStatus::Complete || n.landed > 0 || !n.held.is_empty())
    }

    fn eligible(&self, reader: usize, holder: usize) -> bool {
        holder != reader
            && self.armed(holder)
            && !self.layout.peers[holder].leaf_only
            && !self.nodes[reader].failed_by.contains(&holder)
            && !(self.edges.iter()).any(|e| e.holder == holder && e.child == reader)
            && !self.waits_on(holder, reader)
    }

    fn load(&self, holder: usize) -> usize {
        (self.edges.iter())
            .filter(|e| e.holder == holder && e.repair)
            .count()
    }

    /// Whether `peer` reads from nobody and has none asked for, though chunks are missing.
    fn needs_source(&self, peer: usize) -> bool {
        let n = &self.nodes[peer];
        !self.cancelled
            && !n.root
            && !matches!(n.status, PeerStatus::Complete | PeerStatus::Closed)
            && !self.layout.chunks.missing(&n.held).is_empty()
            && !(self.edges.iter()).any(|e| e.child == peer)
    }

    /// Opens up to `want` edges to `reader`, at the eligible holders with a free repair slot that
    /// share the longest `place` prefix, then serve the fewest repairs, within `max_sources`
    /// sources in all; a reader left with none is `Stuck`.
    fn repair(&mut self, reader: usize, want: usize, out: &mut Vec<Order>) {
        let sources = (self.edges.iter()).filter(|e| e.child == reader).count();
        let room = self.opts.max_sources.saturating_sub(sources);
        let place = &self.layout.peers[reader].place;
        let mut holders: Vec<usize> = (0..self.nodes.len())
            .filter(|&h| self.eligible(reader, h) && self.load(h) < self.opts.repairs_per_holder)
            .collect();
        holders.sort_by_key(|&h| {
            let shared = shared_prefix(place, &self.layout.peers[h].place);
            (Reverse(shared), self.load(h), h)
        });
        for holder in holders.into_iter().take(want.min(room)) {
            self.open(holder, reader, true, out);
        }
        if (self.edges.iter()).all(|e| e.child != reader) {
            self.nodes[reader].status = PeerStatus::Stuck;
        } else if self.nodes[reader].status == PeerStatus::Stuck {
            self.nodes[reader].status = PeerStatus::Starved;
        }
    }

    /// Finds sources for `reader` after it lost one: a replacement for the lost one, or as many
    /// as `max_sources` if it has none left.
    fn replace(&mut self, reader: usize, out: &mut Vec<Order>) {
        let status = self.nodes[reader].status;
        if matches!(status, PeerStatus::Complete | PeerStatus::Closed) {
            return;
        }
        let has_source = (self.edges.iter()).any(|e| e.child == reader);
        let want = if has_source { 1 } else { self.opts.max_sources };
        self.repair(reader, want, out);
    }

    /// Gives a source to each peer that has none and could use one, which a new holder, a freed
    /// repair slot or a landed chunk makes possible.
    fn rebalance(&mut self, out: &mut Vec<Order>) {
        for reader in 0..self.nodes.len() {
            if self.needs_source(reader) {
                self.repair(reader, self.opts.max_sources, out);
            }
        }
    }

    fn source_failed(&mut self, reader: usize, from: &str, fail: FailKind, out: &mut Vec<Order>) {
        let Some(holder) = self.index(from) else {
            return;
        };
        let had = self
            .edges
            .iter()
            .any(|e| e.holder == holder && e.child == reader);
        let place = self.layout.peers[holder].place.clone();
        let host: Vec<usize> = match fail {
            FailKind::Error | FailKind::Stall if !place.is_empty() => (0..self.nodes.len())
                .filter(|&q| self.layout.peers[q].place == place)
                .collect(),
            _ => vec![holder],
        };
        self.nodes[reader].failed_by.extend(host);
        self.nodes[holder].named_by.insert(reader);
        if had {
            // The suspect holder, if it becomes one, is not told to close.
            self.edges
                .retain(|e| !(e.holder == holder && e.child == reader));
        }
        if self.nodes[holder].named_by.len() >= 2 && !self.nodes[holder].suspect {
            self.distrust(holder, out);
        }
        if had {
            let h = &self.nodes[holder];
            if !h.suspect && h.status != PeerStatus::Closed {
                out.push(Order::CloseEdge {
                    holder: self.name(holder),
                    child: self.name(reader),
                });
            }
        }
        if had || (self.edges.iter()).all(|e| e.child != reader) {
            self.replace(reader, out);
        }
    }

    fn starved(&mut self, peer: usize, out: &mut Vec<Order>) {
        // A source granted since the relay lost its last one is already serving it.
        if (self.edges.iter()).any(|e| e.child == peer && e.granted) {
            return;
        }
        self.nodes[peer].status = PeerStatus::Starved;
        if (self.edges.iter()).all(|e| e.child != peer) {
            self.repair(peer, self.opts.max_sources, out);
        }
    }

    fn complete(&mut self, peer: usize, report: RelayReport, out: &mut Vec<Order>) {
        let n = &mut self.nodes[peer];
        n.status = PeerStatus::Complete;
        n.held = (0..self.layout.chunks.lens.len()).collect();
        n.bytes = report.bytes;
        n.seconds = report.seconds;
        n.used = report.sources.into_iter().map(|s| s.peer).collect();
        self.close_feeders(peer, out);
    }

    /// `holder` is no longer trusted to serve: its readers drop it and are repaired.
    fn distrust(&mut self, holder: usize, out: &mut Vec<Order>) {
        self.nodes[holder].suspect = true;
        self.layout.peers[holder].leaf_only = true;
        let readers: Vec<(usize, bool)> = (self.edges.iter())
            .filter(|e| e.holder == holder)
            .map(|e| (e.child, e.granted))
            .collect();
        self.edges.retain(|e| e.holder != holder);
        for (reader, granted) in readers {
            if granted {
                out.push(Order::DropSource {
                    peer: self.name(reader),
                    from: self.name(holder),
                    why: "suspect".to_string(),
                });
            }
            self.replace(reader, out);
        }
    }

    /// `peer` is gone: its relay closed, or the caller says its process died. It is distrusted,
    /// and the edges that fed it are closed. A peer that had completed stays `Complete`.
    fn lose(&mut self, peer: usize, out: &mut Vec<Order>) {
        self.distrust(peer, out);
        if self.nodes[peer].status != PeerStatus::Complete {
            self.nodes[peer].status = PeerStatus::Closed;
        }
        self.close_feeders(peer, out);
    }
}

impl Node {
    fn new(spec: &PeerSpec, root: bool, parent: Option<String>, depth: usize) -> Node {
        Node {
            status: PeerStatus::Waiting,
            root,
            parent,
            depth,
            held: spec.have.clone(),
            landed: 0,
            bytes: 0,
            seconds: 0.0,
            used: vec![],
            repairs: 0,
            suspect: false,
            failed_by: BTreeSet::new(),
            named_by: BTreeSet::new(),
        }
    }
}

/// The bindings of `tpu_xfer.dist.Broadcast`: the plan behind a lock, taking and giving JSON.
#[cfg(feature = "python")]
pub(crate) mod python {
    use std::sync::Mutex;

    use pyo3::prelude::*;
    use pyo3::types::PyBytes;

    use super::{Broadcast, BroadcastOpts};
    use crate::dist::python::{decode, encode};
    use crate::dist::relay::{RelayEvent, RelayInfo, RootKind};
    use crate::dist::{Chunks, PeerSpec, Tree};
    use crate::python::py_err;
    use crate::Error;

    /// The coordinator's plan of one broadcast, which `tpu_xfer.dist.Broadcast` wraps: values go
    /// in and orders come out as JSON bytes.
    #[pyclass(module = "tpu_xfer._native", name = "DistBroadcast", frozen)]
    pub(crate) struct PyBroadcast {
        plan: Mutex<Broadcast>,
    }

    #[pymethods]
    impl PyBroadcast {
        #[new]
        fn new(
            id: &str,
            chunks: &[u8],
            peers: &[u8],
            tree: &[u8],
            root: &str,
            opts: &[u8],
        ) -> PyResult<Self> {
            let root = match root {
                "held" => RootKind::Held,
                "pending" => RootKind::Pending,
                _ => return Err(py_err(Error::Invalid(format!("no root kind {root:?}")))),
            };
            let plan = Broadcast::new(
                id,
                decode::<Chunks>("chunks", chunks).map_err(py_err)?,
                decode::<Vec<PeerSpec>>("list of peers", peers).map_err(py_err)?,
                decode::<Tree>("tree", tree).map_err(py_err)?,
                root,
                decode::<BroadcastOpts>("options", opts).map_err(py_err)?,
            )
            .map_err(py_err)?;
            Ok(Self {
                plan: Mutex::new(plan),
            })
        }

        fn start<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
            encode(py, &self.plan.lock().unwrap().start())
        }

        fn on_event<'py>(
            &self,
            py: Python<'py>,
            peer: &str,
            event: &[u8],
        ) -> PyResult<Bound<'py, PyBytes>> {
            let event: RelayEvent = decode("event", event).map_err(py_err)?;
            Ok(encode(py, &self.plan.lock().unwrap().on_event(peer, event)))
        }

        fn on_grant<'py>(
            &self,
            py: Python<'py>,
            holder: &str,
            child: &str,
            grant: Vec<u8>,
        ) -> Bound<'py, PyBytes> {
            encode(
                py,
                &self.plan.lock().unwrap().on_grant(holder, child, grant),
            )
        }

        fn add_peer<'py>(&self, py: Python<'py>, peer: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
            let peer: PeerSpec = decode("peer", peer).map_err(py_err)?;
            let orders = self.plan.lock().unwrap().add_peer(peer).map_err(py_err)?;
            Ok(encode(py, &orders))
        }

        fn mark_suspect<'py>(&self, py: Python<'py>, peer: &str) -> Bound<'py, PyBytes> {
            encode(py, &self.plan.lock().unwrap().mark_suspect(peer))
        }

        #[pyo3(signature = (peer=None))]
        fn cancel<'py>(&self, py: Python<'py>, peer: Option<&str>) -> Bound<'py, PyBytes> {
            encode(py, &self.plan.lock().unwrap().cancel(peer))
        }

        fn report<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
            encode(py, &self.plan.lock().unwrap().report())
        }

        fn snapshot<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
            PyBytes::new(py, &self.plan.lock().unwrap().snapshot())
        }

        /// The plan rebuilt from `snapshot` and the survey, a JSON list of relay infos, and the
        /// orders that continue it.
        #[staticmethod]
        fn resume<'py>(
            py: Python<'py>,
            snapshot: &[u8],
            survey: &[u8],
        ) -> PyResult<(Self, Bound<'py, PyBytes>)> {
            let survey: Vec<RelayInfo> = decode("survey", survey).map_err(py_err)?;
            let (plan, orders) = Broadcast::resume(snapshot, survey).map_err(py_err)?;
            let plan = Self {
                plan: Mutex::new(plan),
            };
            Ok((plan, encode(py, &orders)))
        }
    }
}
