//! Routes and their cost model: `est = fixed_s + chunks * per_chunk_s + bytes / used_bps`,
//! plus `cold_s` while the engine pair is cold. `used_bps` is a route's static bandwidth until
//! [`WARM_PULLS_USED`] warm pulls give an observed rate, an EWMA that leaves out each pair's
//! first pull, which runs slower while the pair has moved little: that pull's seconds beyond the
//! warm rate give the pair's cold cost per GB, which later pulls pay at the share of
//! [`COLD_FADE`]. An observed rate, of whole pulls, counts their chunks' costs already, so that
//! an estimate at it has no chunk term.
//!
//! The routes are the caller's: a [`Route`] names one and gives its static [`Figures`].

use std::collections::BTreeMap;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

/// A route: the caller's id for a path bytes take, by which a [`RouteTable`] keeps its records,
/// with the caller's static figures for it.
pub trait Route: Copy + Ord {
    fn figures(self) -> Figures;
}

/// A route's static figures, which its estimates use until it has an observed rate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Figures {
    /// Bandwidth per host, bytes/s.
    pub static_bps: f64,
    /// Fixed latency of a pull, s.
    pub fixed_s: f64,
    /// A cold pair's cost per GB over the route, for a pair whose own the table cannot learn yet.
    pub cold_s_per_gb: f64,
    /// The fixed cost of each chunk a pull moves at the route's usual chunking, s, which its
    /// stats report; an estimate takes its pull's own.
    pub per_chunk_s: f64,
}

/// A route's cost for `bytes`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteEstimate<R> {
    pub route: R,
    /// Relay hops from the source; 1 for a direct pull.
    pub hops: u32,
    pub bytes: u64,
    /// The chunks the pull moves.
    #[serde(default)]
    pub chunks: u64,
    pub fixed_s: f64,
    /// The fixed cost of each chunk of the pull's chunking.
    #[serde(default)]
    pub per_chunk_s: f64,
    pub static_bps: f64,
    /// The EWMA of warm pulls on this route from this peer, or from any peer for one not pulled
    /// from yet; `None` before the first.
    pub observed_bps: Option<f64>,
    /// `observed_bps` once it is of [`WARM_PULLS_USED`] warm pulls, else `static_bps`.
    pub used_bps: f64,
    /// What the pull pays beyond `used_bps` while the engine pair is cold: the pair's cold cost
    /// per GB (`RouteStats::cold_s_per_gb`; else its mean over the pairs that have one; else
    /// the route's [`Figures::cold_s_per_gb`]) × the pull's GB × [`cold_weight`] of the GB the
    /// pair has moved.
    #[serde(default)]
    pub cold_s: f64,
    /// `fixed_s + chunks * per_chunk_s + bytes / used_bps + cold_s`, without the chunk term when
    /// `used_bps` is the observed rate.
    pub est_s: f64,
}

/// A route's counters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteStats<R> {
    pub route: R,
    /// The source engine, for consumer-side stats; `None` for the route's total.
    pub peer: Option<String>,
    pub fixed_s: f64,
    /// The route's [`Figures::per_chunk_s`].
    #[serde(default)]
    pub per_chunk_s: f64,
    pub static_bps: f64,
    /// The EWMA of warm pulls: each peer's first pull is left out.
    pub observed_bps: Option<f64>,
    pub used_bps: f64,
    /// The engine pair's cold cost per GB: its first pull's seconds beyond its bytes at the warm
    /// rate, over its GB, for a first pull of [`COLD_LEARN_MIN_GB`] or more; for the route's
    /// total, the mean over its peers.
    #[serde(default)]
    pub cold_s_per_gb: Option<f64>,
    pub pulls: u64,
    pub bytes: u64,
    pub failures: u64,
}

/// The EWMA weight of each completed pull.
pub const EWMA_ALPHA: f64 = 0.2;

/// The warm pulls an observed rate is of before an estimate uses it.
pub const WARM_PULLS_USED: u32 = 2;

/// The observed rate, of `warm` pulls, once that is [`WARM_PULLS_USED`], else `static_bps`.
pub fn used_bps(static_bps: f64, observed: Option<f64>, warm: u32) -> f64 {
    match observed {
        Some(o) if warm >= WARM_PULLS_USED => o,
        _ => static_bps,
    }
}

/// The share of an engine pair's cold cost per GB that a pull still pays, by the GB the pair had
/// moved before it, any content: (GB moved, share), shares between two points interpolated
/// geometrically, and to the last, 0, linearly. Measured on v5p-16 pairs: a
/// 512-block move of 3.25 GB pays 3.8 s more than warm on a cold pair, 0.64 s after a 21 MB move,
/// 0.20 s after a 1.06 GB weights pull. A pull pays at the share of its start, which is why a
/// small first pull costs little and still warms the pair.
pub const COLD_FADE: [(f64, f64); 4] = [(0.0, 1.0), (0.021, 0.17), (1.06, 0.05), (3.25, 0.0)];

/// A first pull smaller than this teaches nothing of its pair's cold cost per GB: its fixed costs
/// (a 21 MB move: 0.126 s) outweigh its bytes'.
pub const COLD_LEARN_MIN_GB: f64 = 1.0;

/// [`COLD_FADE`]'s share after `moved_gb` GB.
pub fn cold_weight(moved_gb: f64) -> f64 {
    for pair in COLD_FADE.windows(2) {
        let ((x0, w0), (x1, w1)) = (pair[0], pair[1]);
        if moved_gb < x1 {
            let t = ((moved_gb - x0) / (x1 - x0)).max(0.0);
            return if w1 > 0.0 {
                w0 * (w1 / w0).powf(t)
            } else {
                w0 * (1.0 - t)
            };
        }
    }
    0.0
}

#[derive(Debug, Clone, Default)]
struct Rec {
    /// The EWMA of the warm pulls, `warm` of them.
    observed: Option<f64>,
    warm: u32,
    /// The engine pair's first pull, if it was over this route: its bytes and seconds.
    cold: Option<(u64, f64)>,
    pulls: u64,
    bytes: u64,
    failures: u64,
}

impl Rec {
    /// Counts a pull of `bytes` in `seconds`, and takes its rate into the EWMA unless it is the
    /// engine pair's first, `cold`.
    fn sample(&mut self, bytes: u64, seconds: f64, cold: bool) {
        self.pulls += 1;
        self.bytes += bytes;
        // A pull that took no measurable time gives no rate.
        if cold || seconds <= 0.0 || bytes == 0 {
            return;
        }
        let rate = bytes as f64 / seconds;
        self.observed = Some(match self.observed {
            Some(o) => EWMA_ALPHA * rate + (1.0 - EWMA_ALPHA) * o,
            None => rate,
        });
        self.warm += 1;
    }

    fn used_bps(&self, static_bps: f64) -> f64 {
        used_bps(static_bps, self.observed, self.warm)
    }
}

type Recs<R> = BTreeMap<(R, Option<String>), Rec>;

/// The GB `peer` has served this engine, over every route.
fn moved_gb<R>(recs: &Recs<R>, peer: &str) -> f64 {
    let mine = recs.iter().filter(|((_, p), _)| p.as_deref() == Some(peer));
    mine.map(|(_, r)| r.bytes).sum::<u64>() as f64 / 1e9
}

/// The engine pair's cold cost per GB, learned from its first pull of [`COLD_LEARN_MIN_GB`] or
/// more once that pull's route has a warm rate (the pair's own there, else the route's): the
/// pull's seconds beyond its bytes at that rate, over its GB.
fn cold_s_per_gb<R: Route>(recs: &Recs<R>, peer: &str) -> Option<f64> {
    let ((route, _), rec) = recs
        .iter()
        .find(|((_, p), r)| p.as_deref() == Some(peer) && r.cold.is_some())?;
    let (bytes, seconds) = rec.cold?;
    let gb = bytes as f64 / 1e9;
    if gb < COLD_LEARN_MIN_GB {
        return None;
    }
    let rate = rec.observed.or(recs.get(&(*route, None))?.observed)?;
    Some((seconds - bytes as f64 / rate).max(0.0) / gb)
}

/// The mean of [`cold_s_per_gb`] over the peers that have one.
fn mean_cold_s_per_gb<R: Route>(recs: &Recs<R>) -> Option<f64> {
    let peers: std::collections::BTreeSet<&str> =
        recs.keys().filter_map(|(_, p)| p.as_deref()).collect();
    let each: Vec<f64> = peers
        .iter()
        .filter_map(|p| cold_s_per_gb(recs, p))
        .collect();
    (!each.is_empty()).then(|| each.iter().sum::<f64>() / each.len() as f64)
}

/// The routes an engine pulled over, per route and per (route, source engine).
pub struct RouteTable<R> {
    floor_fraction: f64,
    recs: Mutex<Recs<R>>,
}

impl<R: Route> RouteTable<R> {
    pub fn new(floor_fraction: f64) -> Self {
        Self {
            floor_fraction,
            recs: Mutex::default(),
        }
    }

    /// `route`'s static, observed (0 before its first warm pull) and used rates, bytes/s.
    pub fn rates(&self, route: R) -> [f64; 3] {
        let total = self.rec(route, None).unwrap_or_default();
        let bw = route.figures().static_bps;
        [bw, total.observed.unwrap_or(0.0), total.used_bps(bw)]
    }

    /// Records a completed pull of `bytes` from `peer` that took `seconds`.
    pub fn record(&self, route: R, peer: &str, bytes: u64, seconds: f64) {
        let mut recs = self.recs.lock().unwrap();
        let cold = moved_gb(&recs, peer) == 0.0;
        let rec = recs.entry((route, Some(peer.to_string()))).or_default();
        if cold {
            rec.cold = Some((bytes, seconds));
        }
        rec.sample(bytes, seconds, cold);
        recs.entry((route, None))
            .or_default()
            .sample(bytes, seconds, cold);
    }

    pub fn record_failure(&self, route: R, peer: &str) {
        let mut recs = self.recs.lock().unwrap();
        recs.entry((route, Some(peer.to_string())))
            .or_default()
            .failures += 1;
        recs.entry((route, None)).or_default().failures += 1;
    }

    fn rec(&self, route: R, peer: Option<&str>) -> Option<Rec> {
        let recs = self.recs.lock().unwrap();
        recs.get(&(route, peer.map(str::to_string))).cloned()
    }

    /// The rate the lease cap and stall detection assume over `route` of static bandwidth
    /// `static_bps`: `floor_fraction × used_bps`.
    pub fn floor_bps(&self, route: R, static_bps: f64, peer: Option<&str>) -> f64 {
        let used = (self.rec(route, peer)).map_or(static_bps, |r| r.used_bps(static_bps));
        self.floor_fraction * used
    }

    /// `route`'s estimate for a pull from `peer` of `chunks` chunks of `bytes` in all, each
    /// chunk costing `per_chunk_s`: at the peer's warm rate over the route, or the route's for a
    /// peer not pulled from over it, plus the pair's cold cost ([`RouteEstimate::cold_s`]).
    pub fn estimate(
        &self,
        route: R,
        peer: Option<&str>,
        bytes: u64,
        chunks: u64,
        per_chunk_s: f64,
    ) -> RouteEstimate<R> {
        let recs = self.recs.lock().unwrap();
        let key = |p: Option<&str>| (route, p.map(str::to_string));
        let mine = recs.get(&key(peer)).filter(|r| r.pulls > 0);
        let rec = mine.or(recs.get(&key(None))).cloned().unwrap_or_default();
        let s = peer.and_then(|p| cold_s_per_gb(&recs, p));
        let s = s.or_else(|| mean_cold_s_per_gb(&recs));
        let s = s.unwrap_or(route.figures().cold_s_per_gb);
        let moved = peer.map_or(0.0, |p| moved_gb(&recs, p));
        let cold_s = s * bytes as f64 / 1e9 * cold_weight(moved);
        let mut e = estimate(route, rec.observed, rec.warm, bytes, chunks, per_chunk_s);
        e.cold_s = cold_s;
        e.est_s += cold_s;
        e
    }

    pub fn stats(&self) -> Vec<RouteStats<R>> {
        let recs = self.recs.lock().unwrap();
        recs.iter()
            .map(|((route, peer), r)| {
                let f = route.figures();
                let cold_s_per_gb = match peer {
                    Some(p) => cold_s_per_gb(&recs, p),
                    None => mean_cold_s_per_gb(&recs),
                };
                RouteStats {
                    route: *route,
                    peer: peer.clone(),
                    fixed_s: f.fixed_s,
                    per_chunk_s: f.per_chunk_s,
                    static_bps: f.static_bps,
                    observed_bps: r.observed,
                    used_bps: r.used_bps(f.static_bps),
                    cold_s_per_gb,
                    pulls: r.pulls,
                    bytes: r.bytes,
                    failures: r.failures,
                }
            })
            .collect()
    }
}

/// `route`'s estimate for `chunks` chunks of `bytes` in all, each costing `per_chunk_s`, given
/// its observed rate, of `warm` pulls.
pub fn estimate<R: Route>(
    route: R,
    observed_bps: Option<f64>,
    warm: u32,
    bytes: u64,
    chunks: u64,
    per_chunk_s: f64,
) -> RouteEstimate<R> {
    let Figures {
        static_bps,
        fixed_s,
        ..
    } = route.figures();
    let used = used_bps(static_bps, observed_bps, warm);
    // An observed rate is bytes over whole pulls' seconds, which their chunks' costs are in.
    let chunks_s = if observed_bps == Some(used) {
        0.0
    } else {
        chunks as f64 * per_chunk_s
    };
    RouteEstimate {
        route,
        hops: 1,
        bytes,
        chunks,
        fixed_s,
        per_chunk_s,
        static_bps,
        observed_bps,
        used_bps: used,
        cold_s: 0.0,
        est_s: fixed_s + chunks_s + bytes as f64 / used,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Routes with the figures of a KV route and a weights route between two v5p-16 engines over
    /// DCN, and of a fake one with no cold cost.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum R {
        Kv,
        Weights,
        Fake,
    }

    const COLD_S_PER_GB: f64 = 1.18;

    impl Route for R {
        fn figures(self) -> Figures {
            let (static_bps, fixed_s, cold_s_per_gb) = match self {
                R::Kv => (10.75e9, 0.02, COLD_S_PER_GB),
                R::Weights => (17.2e9, 0.05, COLD_S_PER_GB),
                R::Fake => (1e9, 0.001, 0.0),
            };
            Figures {
                static_bps,
                fixed_s,
                cold_s_per_gb,
                per_chunk_s: 0.0,
            }
        }
    }

    #[test]
    fn the_observed_rate_is_used_once_it_is_of_two_warm_pulls() {
        assert_eq!(used_bps(10.0, None, 0), 10.0);
        assert_eq!(used_bps(10.0, Some(11.5), 1), 10.0);
        assert_eq!(used_bps(10.0, Some(11.5), WARM_PULLS_USED), 11.5);
        assert_eq!(used_bps(10.0, Some(4.0), 3), 4.0);
    }

    #[test]
    fn the_ewma_weighs_each_warm_pull_by_alpha_and_leaves_out_the_first() {
        let t = RouteTable::new(0.25);
        for bytes in [500, 1000, 2000] {
            t.record(R::Fake, "a", bytes, 1.0);
        }
        let e = t.estimate(R::Fake, Some("a"), 0, 0, 0.0);
        assert!((e.observed_bps.unwrap() - 1200.0).abs() < 1e-9);
        // The route's total leaves out the pair's first pull too.
        let total = t.rec(R::Fake, None).unwrap();
        assert_eq!((total.pulls, total.warm), (3, 2));
        assert!((total.observed.unwrap() - 1200.0).abs() < 1e-9);
    }

    #[test]
    fn the_cold_cost_fades_by_the_table_with_the_gb_a_pair_moved() {
        assert_eq!(cold_weight(0.0), 1.0);
        assert!((cold_weight(0.021) - 0.17).abs() < 1e-12);
        assert!((cold_weight(1.06) - 0.05).abs() < 1e-12);
        assert_eq!(cold_weight(3.25), 0.0);
        assert_eq!(cold_weight(10.0), 0.0);
        // Geometric between two shares, linear to the last.
        assert!((cold_weight(0.0105) - 0.17f64.sqrt()).abs() < 1e-12);
        assert!((cold_weight(2.155) - 0.025).abs() < 1e-12);
    }

    #[test]
    fn an_estimate_counts_each_chunks_fixed_cost_at_the_static_rate() {
        let Figures {
            static_bps,
            fixed_s,
            ..
        } = R::Kv.figures();
        let (bytes, chunks, per) = (2_936_012_800u64, 4224u64, 0.8e-3);
        let e = estimate(R::Kv, None, 0, bytes, chunks, per);
        assert_eq!((e.chunks, e.per_chunk_s), (chunks, per));
        let want = fixed_s + chunks as f64 * per + bytes as f64 / static_bps;
        assert!((e.est_s - want).abs() < 1e-9);
    }

    #[test]
    fn an_estimate_at_an_observed_rate_counts_no_chunk_cost_beside_it() {
        // A 512-block move of an engine's page shards between two v5p-16 engines, the third of
        // its size: 4,224 chunks of 2.94 GB pulled in 4.06 s, at the rate observed over the moves
        // before.
        let (bytes, chunks, observed, pull_s) = (2_936_012_800u64, 4224u64, 679_110_946.7, 4.06);
        let per = 0.8e-3;
        let e = estimate(R::Kv, Some(observed), 2, bytes, chunks, per);
        assert_eq!(e.used_bps, observed);
        let Figures {
            static_bps,
            fixed_s,
            ..
        } = R::Kv.figures();
        assert!((e.est_s - (fixed_s + bytes as f64 / observed)).abs() < 1e-9);
        assert!((e.est_s - pull_s).abs() < 0.2 * pull_s, "{}", e.est_s);
        // Of one warm pull the observed rate is not used yet, and chunks count.
        let one = estimate(R::Kv, Some(observed), 1, bytes, chunks, per);
        let want = fixed_s + chunks as f64 * per + bytes as f64 / static_bps;
        assert!((one.est_s - want).abs() < 1e-9);
    }

    /// A move of 512 blocks in segments between two v5p-16 engines: its bytes, its chunks, its
    /// first, cold pull's seconds and two warm pulls'.
    const MOVE_BYTES: u64 = 3_250_585_600;
    const MOVE_CHUNKS: u64 = 104;
    const COLD_S: f64 = 4.10;
    const WARM_S: [f64; 2] = [0.286, 0.265];

    /// A table that saw peer "a"'s cold move and its two warm ones.
    fn after_cold_and_warm_moves() -> RouteTable<R> {
        let t = RouteTable::new(0.25);
        for s in [COLD_S, WARM_S[0], WARM_S[1]] {
            t.record(R::Kv, "a", MOVE_BYTES, s);
        }
        t
    }

    #[test]
    fn the_observed_rate_leaves_out_the_cold_first_pull_and_is_used_after_two_warm_ones() {
        let t = after_cold_and_warm_moves();
        let e = t.estimate(R::Kv, Some("a"), MOVE_BYTES, MOVE_CHUNKS, 2.4e-3);
        // The warm pulls' rate, 1.14x the static rate: an EWMA of 11.4 and 12.3 GB/s.
        let warm = 0.2 * (MOVE_BYTES as f64 / WARM_S[1]) + 0.8 * (MOVE_BYTES as f64 / WARM_S[0]);
        assert!((e.observed_bps.unwrap() / warm - 1.0).abs() < 1e-9, "{e:?}");
        assert_eq!(e.used_bps, e.observed_bps.unwrap());
        assert!((e.est_s - WARM_S[1]).abs() < 0.2 * WARM_S[1], "{e:?}");
    }

    #[test]
    fn a_source_not_pulled_from_yet_costs_the_first_pull_over_the_routes_warm_rate() {
        let t = after_cold_and_warm_moves();
        // Peer "b" has never served this engine: its first pull costs what "a"'s did.
        let e = t.estimate(R::Kv, Some("b"), MOVE_BYTES, MOVE_CHUNKS, 2.4e-3);
        assert!((e.est_s - COLD_S).abs() < 0.2 * COLD_S, "{e:?}");
        // Peer "a" is warm: no first-pull cost.
        let a = t.estimate(R::Kv, Some("a"), MOVE_BYTES, MOVE_CHUNKS, 2.4e-3);
        assert!(a.est_s < 0.5, "{a:?}");
    }

    #[test]
    fn a_pair_warmed_by_a_small_pull_or_a_weights_pull_pays_the_fades_share_of_its_cold_cost() {
        // Pairs that warmed as the measured v5p-16 pairs did, beside "a", which taught the cold cost.
        let t = after_cold_and_warm_moves();
        // A 1-block move of 21 MB first, in 0.126 s; the 512-block move after it took 0.914 s.
        t.record(R::Kv, "k", 21_000_000, 0.126);
        let k = t.estimate(R::Kv, Some("k"), MOVE_BYTES, MOVE_CHUNKS, 0.0);
        assert!((k.est_s - 0.914).abs() < 0.2 * 0.914, "{k:?}");
        // 1.06 GB of weights first, in 0.56 s; the 512-block move after it took 0.467 s.
        t.record(R::Weights, "m", 1_060_000_000, 0.56);
        let m = t.estimate(R::Kv, Some("m"), MOVE_BYTES, MOVE_CHUNKS, 0.0);
        assert!((m.est_s - 0.467).abs() < 0.2 * 0.467, "{m:?}");
        // A pair that moved a 512-block move pays none.
        let a = t.estimate(R::Kv, Some("a"), MOVE_BYTES, MOVE_CHUNKS, 0.0);
        assert_eq!(a.cold_s, 0.0);
    }

    #[test]
    fn a_pair_no_cold_cost_was_learned_for_pays_its_routes_figure() {
        let t = RouteTable::new(0.25);
        let kv = t.estimate(R::Kv, Some("new"), MOVE_BYTES, MOVE_CHUNKS, 0.0);
        assert!(
            (kv.cold_s - COLD_S_PER_GB * MOVE_BYTES as f64 / 1e9).abs() < 1e-9,
            "{kv:?}"
        );
        let fake = t.estimate(R::Fake, Some("new"), MOVE_BYTES, MOVE_CHUNKS, 0.0);
        assert_eq!(fake.cold_s, 0.0);
    }

    #[test]
    fn the_stats_report_each_routes_figures_and_its_pulls() {
        let t = RouteTable::new(0.25);
        t.record(R::Weights, "a", 1000, 1.0);
        t.record_failure(R::Weights, "a");
        let stats = t.stats();
        assert_eq!(stats.len(), 2);
        let f = R::Weights.figures();
        for s in &stats {
            assert_eq!(s.route, R::Weights);
            assert_eq!(
                (s.fixed_s, s.static_bps, s.per_chunk_s),
                (f.fixed_s, f.static_bps, 0.0)
            );
            assert_eq!((s.pulls, s.bytes, s.failures), (1, 1000, 1));
        }
        assert_eq!(stats[0].peer, None);
        assert_eq!(stats[1].peer.as_deref(), Some("a"));
    }
}
