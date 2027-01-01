//! Scatter and many-to-many, built from grants and requests the library already has.
//!
//! [`Agent::scatter`] exposes one region as a different descriptor list for each peer, all or
//! none. [`Agent::exchange`] makes one node's side of an all-to-all in which every node sends a
//! part to every other, under a bound on the reads in flight. A part has one holder and there
//! is no failover: a failed pair is reported, and the caller offers it again and runs it again.

use std::collections::HashSet;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use futures::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};

use crate::{Agent, DescList, Error, ExposeOpts, Grant, Peer, ReqOpts, Side};

/// How long each pull of an exchange may take from its post, whatever the life of its grant.
const PULL_TIMEOUT: Duration = Duration::from_secs(600);

/// The grants of one scatter, one for each peer.
pub struct ScatterOffer {
    agent: Agent,
    grants: Vec<(String, Grant)>,
    /// The descriptors of each grant, when the grants are pending.
    pending: Option<Vec<usize>>,
}

impl std::fmt::Debug for ScatterOffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScatterOffer").finish_non_exhaustive()
    }
}

impl ScatterOffer {
    /// Each peer's grant, in the order of the parts given to [`Agent::scatter`].
    pub fn grants(&self) -> &[(String, Grant)] {
        &self.grants
    }

    /// Revokes every grant of the offer.
    pub fn revoke(&self) {
        for (_, grant) in &self.grants {
            self.agent.revoke(grant);
        }
    }

    /// Withdraws every pending grant of the offer, so no peer reads what the caller has not
    /// landed.
    pub async fn withdraw(&self) {
        let Some(counts) = &self.pending else { return };
        for ((_, grant), &count) in self.grants.iter().zip(counts) {
            let descs: Vec<usize> = (0..count).collect();
            // A grant that has ended holds nothing to withdraw.
            let got = self.agent.withdraw(grant, &descs).await;
            assert!(matches!(got, Ok(()) | Err(Error::Revoked)), "{got:?}");
        }
    }
}

/// One node's side of a many-to-many exchange among `n` nodes, numbered `0..n`.
pub struct Exchange {
    agent: Agent,
    id: String,
    me: usize,
    n: usize,
    concurrency: usize,
    pulls: Mutex<Vec<Pull>>,
}

/// A registered pull of node `from`'s part.
struct Pull {
    from: usize,
    peer: Peer,
    grant: Grant,
    into: DescList,
}

impl std::fmt::Debug for Exchange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Exchange").finish_non_exhaustive()
    }
}

/// What an exchange moved with one other node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairReport {
    /// The other node.
    pub peer: usize,
    /// Bytes this node pulled from it.
    pub bytes: u64,
    pub seconds: f64,
    /// Why the pull failed, if it did; the other pulls are not affected.
    pub error: Option<String>,
}

/// What [`Exchange::run`] did, one report for each pull, in the order they were made.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExchangeReport {
    pub pairs: Vec<PairReport>,
}

impl Agent {
    /// Offers each of `parts`, a peer's name and the descriptors that peer reads, as one grant
    /// made with `opts`: all or none, so a failing exposure revokes the earlier ones and no
    /// half-made offer leaves a grant. `Invalid` for descriptors that overlap across parts.
    pub fn scatter(
        &self,
        id: &str,
        parts: &[(&str, DescList)],
        opts: ExposeOpts,
    ) -> Result<ScatterOffer, Error> {
        let names: HashSet<&str> = parts.iter().map(|(name, _)| *name).collect();
        if parts.is_empty() || names.len() != parts.len() {
            return Err(Error::Invalid(format!(
                "scatter {id}: {} parts under {} names",
                parts.len(),
                names.len()
            )));
        }
        check_disjoint(id, parts)?;
        let mut grants = Vec::with_capacity(parts.len());
        for (name, descs) in parts {
            match self.expose(descs, opts.clone()) {
                Ok(grant) => grants.push((name.to_string(), grant)),
                Err(e) => {
                    for (_, grant) in &grants {
                        self.revoke(grant);
                    }
                    return Err(e);
                }
            }
        }
        let pending = opts
            .pending
            .then(|| parts.iter().map(|(_, descs)| descs.0.len()).collect());
        Ok(ScatterOffer {
            agent: self.clone(),
            grants,
            pending,
        })
    }

    /// Node `me`'s side of the exchange `id` among `n` nodes, with at most `concurrency` pulls
    /// in flight. `Invalid` unless `me < n`, `n >= 2` and `concurrency >= 1`.
    pub fn exchange(
        &self,
        id: &str,
        me: usize,
        n: usize,
        concurrency: usize,
    ) -> Result<Exchange, Error> {
        if me >= n || n < 2 || concurrency < 1 {
            return Err(Error::Invalid(format!(
                "exchange {id}: node {me} of {n} with {concurrency} pulls at a time"
            )));
        }
        Ok(Exchange {
            agent: self.clone(),
            id: id.to_string(),
            me,
            n,
            concurrency,
            pulls: Mutex::default(),
        })
    }
}

impl Exchange {
    /// Offers `descs`, this node's part for node `to`, as a grant made with `opts`, for the
    /// caller to send to `to`. `Invalid` for `to` of this node or not a node.
    pub fn offer(&self, to: usize, descs: &DescList, opts: ExposeOpts) -> Result<Grant, Error> {
        self.check_other(to)?;
        self.agent.expose(descs, opts)
    }

    /// Registers a pull of node `from`'s part into `into`: `grant` is its grant, and `peer` is
    /// the agent that gave it, loaded from that agent's [`crate::Agent::local_meta`], since a
    /// grant names its agent but does not say where its data server is. `Invalid` for `from`
    /// of this node or not a node, or one already registered.
    pub fn pull(&self, from: usize, peer: Peer, grant: Grant, into: DescList) -> Result<(), Error> {
        self.check_other(from)?;
        let mut pulls = self.pulls.lock().unwrap();
        if pulls.iter().any(|p| p.from == from) {
            return Err(Error::Invalid(format!(
                "exchange {}: a pull from node {from} is registered already",
                self.id
            )));
        }
        pulls.push(Pull {
            from,
            peer,
            grant,
            into,
        });
        Ok(())
    }

    /// Runs the registered pulls, each its own request so that one failure stops no other, at
    /// most `concurrency` at once, in the order of [`Self::schedule`]. Resolves once every pull
    /// has ended; a failed pull is in the report, not an error. Each pull has a deadline of
    /// 600 s from its post, whatever the life of its grant: no deployment has needed
    /// another bound, so it is a constant.
    pub async fn run(&self) -> Result<ExchangeReport, Error> {
        let pulls = std::mem::take(&mut *self.pulls.lock().unwrap());
        let order = Self::schedule(self.n, self.me);
        let mut queue: Vec<(usize, Pull)> = pulls.into_iter().enumerate().collect();
        queue.sort_by_key(|(_, pull)| order.iter().position(|&k| k == pull.from));
        let mut pairs: Vec<Option<PairReport>> = vec![None; queue.len()];
        let mut ended = stream::iter(queue)
            .map(|(i, pull)| async move { (i, self.pull_one(pull).await) })
            .buffer_unordered(self.concurrency);
        while let Some((i, pair)) = ended.next().await {
            pairs[i] = Some(pair);
        }
        let pairs = pairs.into_iter().map(|p| p.expect("every pull ends"));
        Ok(ExchangeReport {
            pairs: pairs.collect(),
        })
    }

    /// The nodes node `me` of `n` pulls from, in order: `me+1`, `me+2`, ... modulo `n`, so that
    /// with equal parts each node serves about `concurrency` readers at a time.
    pub fn schedule(n: usize, me: usize) -> Vec<usize> {
        assert!(me < n, "node {me} of {n}");
        (1..n).map(|k| (me + k) % n).collect()
    }

    /// `Invalid` unless `node` is a node other than this one.
    fn check_other(&self, node: usize) -> Result<(), Error> {
        if node >= self.n || node == self.me {
            return Err(Error::Invalid(format!(
                "exchange {}: node {node} is not another node of {} (this is {})",
                self.id, self.n, self.me
            )));
        }
        Ok(())
    }

    /// One request that reads `pull`'s grant into its descriptors; its failure, whenever it
    /// comes, is the pair's.
    async fn pull_one(&self, pull: Pull) -> PairReport {
        let (started, from) = (Instant::now(), pull.from);
        let read = async {
            let side = Side::Remote(pull.peer, pull.grant);
            let req =
                self.agent
                    .request(side, Side::Local(pull.into), ReqOpts::new(PULL_TIMEOUT))?;
            req.post()?.done().await
        };
        let read = read.await;
        PairReport {
            peer: from,
            bytes: read.as_ref().map_or(0, |report| report.bytes),
            seconds: started.elapsed().as_secs_f64(),
            error: read.err().map(|e| e.to_string()),
        }
    }
}

/// `Invalid` if two parts of a scatter hold a byte in common: one's blocks overlap another's.
fn check_disjoint(id: &str, parts: &[(&str, DescList)]) -> Result<(), Error> {
    // Each block as (region, start, end, part), by position.
    let mut blocks = Vec::new();
    for (part, (_, descs)) in parts.iter().enumerate() {
        for desc in &descs.0 {
            let count = desc.count.max(1);
            for k in 0..count {
                let start = desc.offset.saturating_add(k.saturating_mul(desc.stride));
                if desc.len > 0 {
                    blocks.push((desc.region.0, start, start.saturating_add(desc.len), part));
                }
            }
        }
    }
    blocks.sort_unstable();
    // The block that reaches furthest so far in the region being swept.
    let mut reach: Option<(u64, u64, usize)> = None;
    for &(region, start, end, part) in &blocks {
        if let Some((r, furthest, held)) = reach {
            if r == region && start < furthest && held != part {
                return Err(Error::Invalid(format!(
                    "scatter {id}: parts {} and {} overlap in region {region} at byte {start}",
                    parts[held].0, parts[part].0
                )));
            }
        }
        if !matches!(reach, Some((r, furthest, _)) if r == region && furthest >= end) {
            reach = Some((region, end, part));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::{Desc, RegionId};

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_scatter_that_fails_part_way_leaves_no_grant_and_one_that_ends_leaves_none() {
        let agent = Agent::new("source", crate::AgentConfig::default()).unwrap();
        let region = agent.register_vec(vec![0u8; 4096]);
        let unknown = Desc {
            region: RegionId(u64::MAX),
            ..region.desc(0, 16)
        };
        let parts = [
            ("a", DescList(vec![region.desc(0, 1024)])),
            ("b", DescList(vec![unknown])),
        ];
        let opts = ExposeOpts::read(Duration::from_secs(30));
        let failed = agent.scatter("s", &parts, opts.clone());
        assert!(matches!(failed, Err(Error::Invalid(_))));
        assert_eq!(agent.grant_count(), 0);

        let parts = [
            ("a", DescList(vec![region.desc(0, 1024)])),
            ("b", DescList(vec![region.desc(1024, 1024)])),
        ];
        let offer = agent.scatter("s", &parts, opts).unwrap();
        assert_eq!(agent.grant_count(), 2);
        offer.revoke();
        assert_eq!(agent.grant_count(), 0);
    }
}
