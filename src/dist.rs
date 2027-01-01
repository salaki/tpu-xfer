//! Distributed transfer primitives: moving one payload to many hosts, and parts of payloads
//! between many hosts, without a runtime of their own. Every node uses its agent's data server;
//! the caller carries the plan's orders and the nodes' events between processes over its own
//! channel, and owns every policy (which peers, when a peer is gone, whether to retry).
//!
//! Three layers:
//! - values and builders, pure and serde: [`Chunks`], [`PeerSpec`], [`Tree`], [`Layout`];
//! - one peer's side of one broadcast, on the agent's runtime: [`relay::Relay`];
//! - the coordinator's plan, a state machine that does no I/O: [`broadcast::Broadcast`].
//!
//! [`exchange`] holds scatter and many-to-many, which build grants and requests and have no node
//! of their own.
//!
//! A value that travels on the caller's channel serializes as JSON: its fields by name, an enum
//! as an object whose `kind` names the variant, a duration as seconds, bytes as hex.

use std::cmp::Reverse;
use std::collections::{HashSet, VecDeque};
use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::Error;

pub mod broadcast;
pub mod exchange;
pub mod relay;

#[cfg(feature = "python")]
pub(crate) mod python;

/// The chunk size of [`Chunks::even`] when the caller has no reason for another: 128 MiB, at which
/// the cost per descriptor is flat and a hop of a pipeline adds about 10 ms.
pub const DEFAULT_CHUNK_BYTES: u64 = 128 << 20;

/// The payload's chunk grid: the unit in which a broadcast is pipelined, armed, checked and
/// repaired. The same on every node of a broadcast.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunks {
    /// Each chunk's bytes, in payload order. Never empty, no chunk of zero bytes.
    pub lens: Vec<u64>,
    /// The caller's fingerprint of the payload's content (a version, a hash). Opaque to the
    /// library; two nodes whose grids differ in it do not belong to one broadcast.
    pub content: String,
}

impl Chunks {
    /// A grid of chunks of `chunk_bytes` bytes covering `total`, the last one the remainder.
    /// `Invalid` for `total` or `chunk_bytes` of 0.
    pub fn even(total: u64, chunk_bytes: u64, content: &str) -> Result<Chunks, Error> {
        if total == 0 || chunk_bytes == 0 {
            return Err(Error::Invalid(format!(
                "a grid of {total} bytes in chunks of {chunk_bytes}"
            )));
        }
        let mut lens = vec![chunk_bytes; (total / chunk_bytes) as usize];
        let rest = total % chunk_bytes;
        if rest > 0 {
            lens.push(rest);
        }
        Ok(Chunks {
            lens,
            content: content.to_string(),
        })
    }

    /// The number of chunks.
    pub fn count(&self) -> usize {
        self.lens.len()
    }

    /// The payload's bytes.
    pub fn total(&self) -> u64 {
        self.lens.iter().sum()
    }

    /// Chunk `i`'s byte range in the payload. Panics if `i` is not a chunk.
    pub fn window(&self, i: usize) -> Range<u64> {
        let start: u64 = self.lens[..i].iter().sum();
        start..start + self.lens[i]
    }

    /// The chunks of the grid that `have` does not hold, in order. `have` is a chunk set as
    /// [`Self::check_have`] defines it.
    pub fn missing(&self, have: &[usize]) -> Vec<usize> {
        (0..self.count())
            .filter(|i| have.binary_search(i).is_err())
            .collect()
    }

    /// `Invalid` unless the grid has a chunk and none of zero bytes.
    pub fn check(&self) -> Result<(), Error> {
        if self.lens.is_empty() || self.lens.contains(&0) {
            return Err(Error::Invalid(
                "a chunk grid has a chunk, and none of zero bytes".into(),
            ));
        }
        Ok(())
    }

    /// `Invalid` unless `have` is a chunk set of this grid: strictly increasing, each a chunk.
    pub fn check_have(&self, have: &[usize]) -> Result<(), Error> {
        if !have.windows(2).all(|w| w[0] < w[1]) {
            return Err(Error::Invalid("a chunk set is strictly increasing".into()));
        }
        if let Some(&last) = have.last() {
            if last >= self.count() {
                return Err(Error::Invalid(format!(
                    "chunk {last} of a grid of {}",
                    self.count()
                )));
            }
        }
        Ok(())
    }
}

/// A peer of a broadcast, as the plan knows it before the broadcast starts or when the peer joins.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerSpec {
    /// Stable across retries and resumes of the broadcast; unique within it.
    pub id: String,
    /// The peer's [`crate::Agent::local_meta`], which other peers load to read from it.
    #[serde(with = "hex_bytes")]
    pub meta: Vec<u8>,
    /// Where the peer is, coarse to fine (`["zone", "rack", "host"]`); empty is unknown. Trees
    /// and repairs keep an edge inside the longest key prefix two peers share, so a group, a
    /// board or a host is a level of the key. A wrong key costs rate, never correctness.
    #[serde(default)]
    pub place: Vec<String>,
    /// The chunks the peer already holds, a chunk set ([`Chunks::check_have`]): not read again,
    /// and served to others.
    #[serde(default)]
    pub have: Vec<usize>,
    /// Never given children: a standby that reads and serves nobody.
    #[serde(default)]
    pub leaf_only: bool,
}

/// Who each peer of a broadcast reads from, by index into the peers slice: the initial parents
/// only. After a repair a peer has several sources, and the broadcast's report shows the ones
/// actually used. A tree is data: a caller can build `Tree { parent }` itself, and
/// [`Self::check`] refuses one that is not a forest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tree {
    /// `parent[i]` is the peer that peer `i` reads from; `None` reads from outside the tree: a
    /// root, whose bytes come from a held copy or a stage.
    pub parent: Vec<Option<usize>>,
}

impl Tree {
    /// Peer `i` reads from peer `i - 1`; peer 0 is the root.
    pub fn chain(n: usize) -> Tree {
        Tree {
            parent: (0..n).map(|i| i.checked_sub(1)).collect(),
        }
    }

    /// Every peer reads from peer 0.
    pub fn star(n: usize) -> Tree {
        Tree {
            parent: (0..n).map(|i| (i > 0).then_some(0)).collect(),
        }
    }

    /// Heap order: the children of peer `j` are `k*j+1 ..= k*(j+1)`. `Invalid` for `k` of 0.
    pub fn fan_out(n: usize, k: usize) -> Result<Tree, Error> {
        if k == 0 {
            return Err(Error::Invalid("a fan-out of 0".into()));
        }
        Ok(Tree {
            parent: (0..n).map(|i| (i > 0).then(|| (i - 1) / k)).collect(),
        })
    }

    /// Breadth first from peer 0, each peer taking up to `k` children, preferring unplaced peers
    /// that share the longest [`PeerSpec::place`] prefix with it, then input order; `leaf_only`
    /// peers are placed after every other peer and take none. With every `place` distinct it is
    /// [`Self::fan_out`]'s heap order. `Invalid` for `k` of 0, a `leaf_only` peer 0, or `leaf_only`
    /// peers the others' `k` children each cannot hold.
    pub fn host_first(peers: &[PeerSpec], k: usize) -> Result<Tree, Error> {
        if k == 0 {
            return Err(Error::Invalid("a fan-out of 0".into()));
        }
        if peers.is_empty() {
            return Ok(Tree { parent: vec![] });
        }
        if peers[0].leaf_only {
            return Err(Error::Invalid("the root is a standby".into()));
        }
        let mut parent = vec![None; peers.len()];
        let mut unplaced: Vec<usize> = (1..peers.len()).collect();
        let mut queue = VecDeque::from([0]);
        while let Some(j) = queue.pop_front() {
            unplaced.sort_by_key(|&c| {
                let shared = shared_prefix(&peers[j].place, &peers[c].place);
                (peers[c].leaf_only, Reverse(shared), c)
            });
            for c in unplaced.drain(..k.min(unplaced.len())) {
                parent[c] = Some(j);
                if !peers[c].leaf_only {
                    queue.push_back(c);
                }
            }
        }
        if !unplaced.is_empty() {
            return Err(Error::Invalid(format!(
                "{} standbys more than the other peers' {k} readers each can serve",
                unplaced.len()
            )));
        }
        Ok(Tree { parent })
    }

    /// Breadth first from peer 0, each peer taking up to `k` children, so that each group of
    /// every level of [`PeerSpec::place`] is entered by one edge: with places `["zone", "engine",
    /// "host"]`, one host of each engine reads from another engine and the engine's other hosts
    /// read inside it. A peer prefers the unplaced peers that share the longest `place` prefix
    /// with it, then input order, and takes a peer of a group it is outside of only as the first
    /// peer of that group. `leaf_only` peers are placed after every other peer, take none, and
    /// may read across a group. With places that share no prefix it is [`Self::fan_out`]'s heap
    /// order. `Invalid` as [`Self::host_first`] is.
    pub fn grouped(peers: &[PeerSpec], k: usize) -> Result<Tree, Error> {
        if k == 0 {
            return Err(Error::Invalid("a fan-out of 0".into()));
        }
        if peers.is_empty() {
            return Ok(Tree { parent: vec![] });
        }
        if peers[0].leaf_only {
            return Err(Error::Invalid("the root is a standby".into()));
        }
        let groups = |p: &PeerSpec| -> Vec<Vec<String>> {
            (1..=p.place.len()).map(|l| p.place[..l].to_vec()).collect()
        };
        // The groups some placed serving peer is in.
        let mut entered: HashSet<Vec<String>> = groups(&peers[0]).into_iter().collect();
        let mut parent = vec![None; peers.len()];
        let mut unplaced: Vec<usize> = (1..peers.len()).collect();
        let mut queue = VecDeque::from([0]);
        while let Some(j) = queue.pop_front() {
            for _ in 0..k {
                let shared = |c: usize| shared_prefix(&peers[j].place, &peers[c].place);
                let fits = |c: usize| {
                    let (place, s) = (&peers[c].place, shared(c));
                    peers[c].leaf_only || s == place.len() || !entered.contains(&place[..=s])
                };
                let Some(at) = (0..unplaced.len())
                    .filter(|&i| fits(unplaced[i]))
                    .min_by_key(|&i| (peers[unplaced[i]].leaf_only, Reverse(shared(unplaced[i]))))
                else {
                    break;
                };
                let c = unplaced.remove(at);
                parent[c] = Some(j);
                if !peers[c].leaf_only {
                    entered.extend(groups(&peers[c]));
                    queue.push_back(c);
                }
            }
        }
        // A group's placed peers fill their slots inside it while it holds a serving peer they
        // may take, so every serving peer is placed.
        assert!(
            unplaced.iter().all(|&c| peers[c].leaf_only),
            "serving peers {unplaced:?} left out"
        );
        if !unplaced.is_empty() {
            return Err(Error::Invalid(format!(
                "{} standbys more than the other peers' {k} readers each can serve",
                unplaced.len()
            )));
        }
        Ok(Tree { parent })
    }

    /// The peers that read from peer `i`, in index order.
    pub fn children(&self, i: usize) -> Vec<usize> {
        (0..self.parent.len())
            .filter(|&j| self.parent[j] == Some(i))
            .collect()
    }

    /// Edges between peer `i` and its root: 0 for a root.
    pub fn depth(&self, i: usize) -> usize {
        let mut depth = 0;
        let mut at = i;
        while let Some(parent) = self.parent[at] {
            depth += 1;
            assert!(depth <= self.parent.len(), "a tree with a cycle");
            at = parent;
        }
        depth
    }

    /// The largest [`Self::depth`], 0 of an empty tree.
    pub fn height(&self) -> usize {
        (0..self.parent.len())
            .map(|i| self.depth(i))
            .max()
            .unwrap_or(0)
    }

    /// `Invalid` unless each parent is a peer other than its child and no peer is its own
    /// ancestor.
    pub fn check(&self) -> Result<(), Error> {
        let n = self.parent.len();
        for (i, parent) in self.parent.iter().enumerate() {
            match *parent {
                Some(p) if p >= n => {
                    return Err(Error::Invalid(format!(
                        "peer {i} reads from peer {p} of {n}"
                    )))
                }
                Some(p) if p == i => {
                    return Err(Error::Invalid(format!("peer {i} reads from itself")))
                }
                _ => {}
            }
        }
        for i in 0..n {
            let mut at = i;
            for _ in 0..n {
                match self.parent[at] {
                    Some(p) => at = p,
                    None => break,
                }
            }
            if self.parent[at].is_some() {
                return Err(Error::Invalid(format!("peer {i} is its own ancestor")));
            }
        }
        Ok(())
    }
}

/// One read the layout implies: peer `reader` reads `chunks` from peer `source`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Read {
    pub reader: usize,
    pub source: usize,
    /// The chunks the reader does not hold, in order.
    pub chunks: Vec<usize>,
}

/// The pure state of a broadcast's topology: the grid, the peers, who reads from whom, and how
/// many readers a peer serves. [`broadcast::Broadcast`] holds one and moves peers through it.
///
/// Peers are in the order they were given and joined; a peer's index is stable until
/// [`Self::remove`] drops a peer before it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layout {
    pub chunks: Chunks,
    pub peers: Vec<PeerSpec>,
    pub tree: Tree,
    /// The readers a peer serves at most ("edge slots"): a joiner, a re-attached peer and a
    /// repair are placed under peers with a free slot. A tree given in [`Self::new`] may exceed
    /// it; its peers just have no free slot.
    pub fan_out: usize,
}

impl Layout {
    /// A layout of `peers` over `tree`. `Invalid` unless `fan_out` is at least 1, the tree is a
    /// forest ([`Tree::check`]) with one parent for each peer, the peers' ids are distinct, and
    /// each peer's `have` is a chunk set of `chunks`.
    pub fn new(
        chunks: Chunks,
        peers: Vec<PeerSpec>,
        tree: Tree,
        fan_out: usize,
    ) -> Result<Layout, Error> {
        let layout = Layout {
            chunks,
            peers,
            tree,
            fan_out,
        };
        layout.check()?;
        Ok(layout)
    }

    /// `Invalid` unless the layout is what [`Self::new`] accepts.
    pub fn check(&self) -> Result<(), Error> {
        if self.fan_out == 0 {
            return Err(Error::Invalid("a fan-out of 0".into()));
        }
        self.chunks.check()?;
        if self.tree.parent.len() != self.peers.len() {
            return Err(Error::Invalid(format!(
                "a tree of {} peers over {} peers",
                self.tree.parent.len(),
                self.peers.len()
            )));
        }
        self.tree.check()?;
        let mut ids = HashSet::new();
        for p in &self.peers {
            if !ids.insert(p.id.as_str()) {
                return Err(Error::Invalid(format!("two peers are named {:?}", p.id)));
            }
            self.chunks.check_have(&p.have)?;
        }
        Ok(())
    }

    /// The reads the tree implies, in reader order: each peer with a parent reads from it every
    /// chunk it does not hold. A peer that holds every chunk, or a root, reads none.
    pub fn reads(&self) -> Vec<Read> {
        let reads = self.tree.parent.iter().enumerate();
        reads
            .filter_map(|(reader, parent)| {
                let chunks = self.chunks.missing(&self.peers[reader].have);
                let source = (*parent)?;
                (!chunks.is_empty()).then_some(Read {
                    reader,
                    source,
                    chunks,
                })
            })
            .collect()
    }

    /// The one call that brings a peer into a running broadcast, whether it is a late joiner
    /// (`p.have` empty or partial), a replacement for a failed holder, or a replacement root
    /// (`p.have` every chunk): `p` becomes the last peer.
    ///
    /// `p` reads under the peer with a free slot that shares the longest `place` prefix with it,
    /// then holds every chunk `p` lacks, then has the fewest readers, then the lowest index,
    /// unless `p` holds every chunk, when it is a root. Then each peer of `starved`, peers with no
    /// source left, in index order, is re-attached by the same rule, so a replacement root serves
    /// the peers its predecessor starved. A peer is never placed under itself, under one that
    /// depends on it, under a starved one or under a `leaf_only` one; a peer left with no such
    /// peer has no source.
    ///
    /// Returns the reads that are new: `p`'s, and each re-attached peer's. `Invalid` for an id
    /// `p` shares with a peer, a `have` that is not a chunk set, or an index of `starved` that
    /// is not a peer or has a source.
    pub fn add_peer(&mut self, p: PeerSpec, starved: &[usize]) -> Result<Vec<Read>, Error> {
        if self.peers.iter().any(|q| q.id == p.id) {
            return Err(Error::Invalid(format!("a peer {:?} is already here", p.id)));
        }
        self.chunks.check_have(&p.have)?;
        for &s in starved {
            match self.tree.parent.get(s) {
                None => return Err(Error::Invalid(format!("starved peer {s} is not a peer"))),
                Some(Some(from)) => {
                    return Err(Error::Invalid(format!(
                        "starved peer {s} reads from peer {from}"
                    )))
                }
                Some(None) => {}
            }
        }
        let mut pending = starved.to_vec();
        pending.sort_unstable();
        pending.dedup();
        let new = self.peers.len();
        let mut readers = pending.clone();
        if !self.chunks.missing(&p.have).is_empty() {
            readers.insert(0, new);
        }
        self.peers.push(p);
        self.tree.parent.push(None);
        let mut reads = Vec::new();
        for reader in readers {
            let chunks = self.chunks.missing(&self.peers[reader].have);
            if !chunks.is_empty() {
                let Some(source) = self.choose_source(reader, &chunks, &pending) else {
                    continue;
                };
                self.tree.parent[reader] = Some(source);
                reads.push(Read {
                    reader,
                    source,
                    chunks,
                });
            }
            pending.retain(|&s| s != reader);
        }
        Ok(reads)
    }

    /// The peer `reader` reads `lacks` from: of the peers with a free edge slot that are not
    /// `leaf_only`, not `reader`, and not one of `pending` or beneath one (which has no bytes
    /// to give), the one sharing the longest `place` prefix, then holding every chunk of `lacks`,
    /// then with the fewest readers, then the first.
    fn choose_source(&self, reader: usize, lacks: &[usize], pending: &[usize]) -> Option<usize> {
        let n = self.peers.len();
        let readers: Vec<usize> = (0..n).map(|i| self.tree.children(i).len()).collect();
        let sourceless = |i: usize| {
            let mut at = Some(i);
            while let Some(a) = at {
                if pending.contains(&a) {
                    return true;
                }
                at = self.tree.parent[a];
            }
            false
        };
        let place = &self.peers[reader].place;
        (0..n)
            .filter(|&c| c != reader && !self.peers[c].leaf_only && readers[c] < self.fan_out)
            .filter(|&c| !sourceless(c))
            .min_by_key(|&c| {
                let q = &self.peers[c];
                let serves = lacks.iter().all(|i| q.have.binary_search(i).is_ok());
                (
                    Reverse(shared_prefix(place, &q.place)),
                    !serves,
                    readers[c],
                    c,
                )
            })
    }

    /// Drops the peer `id` and returns the peers that read from it, who are left without a
    /// source (the `starved` of [`Self::add_peer`]), as indices after the drop. `Invalid` for an
    /// id that is not a peer.
    pub fn remove(&mut self, id: &str) -> Result<Vec<usize>, Error> {
        let at = (self.peers.iter().position(|p| p.id == id))
            .ok_or_else(|| Error::Invalid(format!("no peer {id:?}")))?;
        let readers = self.tree.children(at);
        self.peers.remove(at);
        self.tree.parent.remove(at);
        let moved = |i: usize| if i > at { i - 1 } else { i };
        for parent in &mut self.tree.parent {
            *parent = match *parent {
                Some(p) if p == at => None,
                other => other.map(moved),
            };
        }
        Ok(readers.into_iter().map(moved).collect())
    }
}

/// How many leading keys of `a` and `b` are equal.
fn shared_prefix(a: &[String], b: &[String]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// `Vec<u8>` as a hex string in JSON.
pub(crate) mod hex_bytes {
    use std::fmt::Write;

    use serde::de::Error as _;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
        let mut hex = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            write!(hex, "{b:02x}").expect("a string takes text");
        }
        s.serialize_str(&hex)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        let hex = String::deserialize(d)?;
        if !hex.len().is_multiple_of(2) || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(D::Error::custom("bytes as an even number of hex digits"));
        }
        Ok((0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex digits"))
            .collect())
    }
}

/// A `Duration` as seconds, a number, in JSON.
pub(crate) mod secs {
    use std::time::Duration;

    use serde::de::Error as _;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(d: &Duration, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(d.as_secs_f64())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
        Duration::try_from_secs_f64(f64::deserialize(d)?).map_err(D::Error::custom)
    }
}

/// An optional `Duration` as seconds, a number or null, in JSON.
pub(crate) mod opt_secs {
    use std::time::Duration;

    use serde::de::Error as _;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(d: &Option<Duration>, s: S) -> Result<S::Ok, S::Error> {
        d.map(|d| d.as_secs_f64()).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Duration>, D::Error> {
        Option::<f64>::deserialize(d)?
            .map(Duration::try_from_secs_f64)
            .transpose()
            .map_err(D::Error::custom)
    }
}
