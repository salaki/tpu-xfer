//! Chunk scheduling on one host: strict classes, deficit round-robin by bytes across
//! consumers within a class, and a cap on each consumer's chunks in flight while others pull.
//! A consumer is [`Joined`] to its class while its session is open; a grant is a [`Permit`],
//! held while its chunk is in flight. Each is given back when dropped.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use tokio::sync::oneshot;

use crate::Priority;

#[derive(Debug, Clone)]
pub struct SchedConfig {
    /// The host's copy slots: chunks in flight at once, over every class.
    pub copies: u32,
    /// While a higher class has chunks waiting or in flight, the chunks each lower class keeps
    /// in flight at most.
    pub low_class_inflight: u32,
    /// Bytes a consumer's deficit grows by per round.
    pub quantum_bytes: u64,
}

impl Default for SchedConfig {
    fn default() -> Self {
        Self {
            copies: 32,
            low_class_inflight: 1,
            quantum_bytes: 64 << 20,
        }
    }
}

impl SchedConfig {
    /// A consumer's chunks in flight at most while another consumer of its class is joined, or
    /// a higher class waits: an equal share of the copy slots among the `joined` consumers of
    /// its class, and no more than a quarter of them while a higher class waits.
    pub fn arm_cap(&self, joined: usize, higher_waiting: bool) -> u32 {
        let sharing = joined.max(if higher_waiting { 4 } else { 1 });
        (self.copies / sharing as u32).max(1)
    }
}

struct Waiter {
    bytes: u64,
    tx: oneshot::Sender<Permit>,
}

#[derive(Default)]
struct Class {
    /// Consumers with chunks waiting, in round-robin order.
    order: VecDeque<String>,
    deficit: HashMap<String, u64>,
    waiting: HashMap<String, VecDeque<Waiter>>,
    inflight: u32,
    /// The open sessions of each joined consumer.
    joined: HashMap<String, u32>,
}

impl Class {
    fn has_waiting(&self) -> bool {
        !self.order.is_empty()
    }
}

struct State {
    classes: [Class; 4],
    inflight: u32,
    per_consumer: HashMap<String, u32>,
}

pub struct HostSched {
    cfg: SchedConfig,
    state: Mutex<State>,
}

/// A granted chunk start.
pub struct Permit {
    sched: Arc<HostSched>,
    class: usize,
    consumer: String,
}

impl Drop for Permit {
    fn drop(&mut self) {
        let grants = {
            let mut st = self.sched.state.lock().unwrap();
            st.inflight -= 1;
            st.classes[self.class].inflight -= 1;
            let n = st
                .per_consumer
                .get_mut(&self.consumer)
                .expect("a counted consumer");
            *n -= 1;
            if *n == 0 {
                st.per_consumer.remove(&self.consumer);
            }
            self.sched.pump(&mut st)
        };
        HostSched::deliver(grants);
    }
}

/// A consumer's place in its class on the host, from its session's start to its end.
pub struct Joined {
    sched: Arc<HostSched>,
    class: usize,
    consumer: String,
}

impl Drop for Joined {
    fn drop(&mut self) {
        let grants = {
            let mut st = self.sched.state.lock().unwrap();
            let joined = &mut st.classes[self.class].joined;
            let n = joined.get_mut(&self.consumer).expect("a joined consumer");
            *n -= 1;
            if *n == 0 {
                joined.remove(&self.consumer);
            }
            // A consumer left alone in its class may take the slots its cap kept free.
            self.sched.pump(&mut st)
        };
        HostSched::deliver(grants);
    }
}

impl HostSched {
    pub fn new(cfg: SchedConfig) -> Self {
        Self {
            cfg,
            state: Mutex::new(State {
                classes: Default::default(),
                inflight: 0,
                per_consumer: HashMap::new(),
            }),
        }
    }

    /// Joins `consumer` to `class` until the returned guard is dropped: while joined, it holds
    /// every other consumer of the class to the arm cap, whether or not it has a chunk waiting
    /// or in flight.
    pub fn join(self: &Arc<Self>, class: Priority, consumer: &str) -> Joined {
        let mut st = self.state.lock().unwrap();
        *st.classes[class as usize]
            .joined
            .entry(consumer.to_string())
            .or_default() += 1;
        Joined {
            sched: self.clone(),
            class: class as usize,
            consumer: consumer.to_string(),
        }
    }

    /// Asks for a start of a chunk of `bytes` for `consumer` in `class`; the receiver gets the
    /// permit once granted. Dropping the receiver withdraws the request. `consumer` is joined to
    /// `class`.
    pub fn request(
        self: &Arc<Self>,
        class: Priority,
        consumer: &str,
        bytes: u64,
    ) -> oneshot::Receiver<Permit> {
        let (tx, rx) = oneshot::channel();
        let grants = {
            let mut st = self.state.lock().unwrap();
            let c = &mut st.classes[class as usize];
            assert!(c.joined.contains_key(consumer), "{consumer} is not joined");
            let q = c.waiting.entry(consumer.to_string()).or_default();
            if q.is_empty() {
                c.order.push_back(consumer.to_string());
            }
            q.push_back(Waiter { bytes, tx });
            self.pump(&mut st)
        };
        Self::deliver(grants);
        rx
    }

    /// Hands out each grant outside the lock; a permit whose requester is gone is dropped,
    /// which gives its slot back.
    fn deliver(grants: Vec<(oneshot::Sender<Permit>, Permit)>) {
        for (tx, permit) in grants {
            let _ = tx.send(permit);
        }
    }

    /// Grants every chunk start the rules allow now.
    fn pump(self: &Arc<Self>, st: &mut State) -> Vec<(oneshot::Sender<Permit>, Permit)> {
        let mut grants = Vec::new();
        'grant: while st.inflight < self.cfg.copies {
            for c in 0..4 {
                let higher_busy = st.classes[..c]
                    .iter()
                    .any(|h| h.has_waiting() || h.inflight > 0);
                if higher_busy && st.classes[c].inflight >= self.cfg.low_class_inflight {
                    continue;
                }
                if let Some((consumer, tx)) = self.pick(st, c) {
                    st.inflight += 1;
                    st.classes[c].inflight += 1;
                    *st.per_consumer.entry(consumer.clone()).or_default() += 1;
                    let permit = Permit {
                        sched: self.clone(),
                        class: c,
                        consumer,
                    };
                    grants.push((tx, permit));
                    continue 'grant;
                }
            }
            break;
        }
        grants
    }

    /// The next waiter of class `c` by deficit round-robin, skipping requests withdrawn and,
    /// while another consumer of the class is joined or a higher class waits, consumers at
    /// their cap. A consumer joined alone takes every free slot; chunks in flight past the cap
    /// when another joins are not preempted, and the consumer is skipped until it is back under
    /// the cap. A joined consumer counts between its grants too, when it has no chunk waiting:
    /// a session asks a host for its next chunk only once its last request to the host is
    /// granted.
    fn pick(&self, st: &mut State, c: usize) -> Option<(String, oneshot::Sender<Permit>)> {
        let quantum = self.cfg.quantum_bytes.max(1);
        let higher_waiting = st.classes[..c].iter().any(Class::has_waiting);
        let cap = self.cfg.arm_cap(st.classes[c].joined.len(), higher_waiting);
        let mut capped = 0;
        loop {
            let class = &mut st.classes[c];
            let k = class.order.front()?.clone();
            let q = class
                .waiting
                .get_mut(&k)
                .expect("a consumer in order waits");
            while q.front().is_some_and(|w| w.tx.is_closed()) {
                q.pop_front();
            }
            if q.is_empty() {
                class.waiting.remove(&k);
                class.deficit.remove(&k);
                class.order.pop_front();
                continue;
            }
            let contended = higher_waiting || class.joined.keys().any(|o| *o != k);
            if contended && st.per_consumer.get(&k).copied().unwrap_or(0) >= cap {
                class.order.rotate_left(1);
                capped += 1;
                if capped >= class.order.len() {
                    return None;
                }
                continue;
            }
            capped = 0;
            let need = q.front().unwrap().bytes;
            let deficit = class.deficit.entry(k.clone()).or_default();
            if *deficit >= need {
                *deficit -= need;
                let w = q.pop_front().unwrap();
                if q.is_empty() {
                    class.waiting.remove(&k);
                    class.deficit.remove(&k);
                    class.order.pop_front();
                }
                return Some((k, w.tx));
            }
            *deficit += quantum;
            class.order.rotate_left(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sched(copies: u32, quantum: u64) -> Arc<HostSched> {
        Arc::new(HostSched::new(SchedConfig {
            copies,
            low_class_inflight: 1,
            quantum_bytes: quantum,
        }))
    }

    fn take(rx: &mut oneshot::Receiver<Permit>) -> Option<Permit> {
        rx.try_recv().ok()
    }

    /// Joins each of `consumers` to `class`, as their sessions would.
    fn join(s: &Arc<HostSched>, class: Priority, consumers: &[&str]) -> Vec<Joined> {
        consumers.iter().map(|c| s.join(class, c)).collect()
    }

    #[test]
    fn a_lower_class_keeps_one_chunk_in_flight_while_a_higher_one_is_busy() {
        let s = sched(8, 1);
        let _bg = join(
            &s,
            Priority::Background,
            &["bg0", "bg1", "bg2", "bg3", "bg8", "bg9"],
        );
        let _fg = join(&s, Priority::Foreground, &["fg0", "fg1", "fg2"]);
        let mut bg: Vec<_> = (0..4)
            .map(|i| s.request(Priority::Background, &format!("bg{i}"), 1))
            .collect();
        let held: Vec<_> = bg.iter_mut().filter_map(take).collect();
        assert_eq!(held.len(), 4, "an idle host grants every class");
        let mut fg: Vec<_> = (0..3)
            .map(|i| s.request(Priority::Foreground, &format!("fg{i}"), 1))
            .collect();
        let fg_held: Vec<_> = fg.iter_mut().filter_map(take).collect();
        assert_eq!(fg_held.len(), 3);
        let mut more = s.request(Priority::Background, "bg9", 1);
        drop(held);
        // Foreground is in flight: Background may keep one chunk, and has none now.
        let one = take(&mut more).expect("one background chunk");
        let mut another = s.request(Priority::Background, "bg8", 1);
        assert!(take(&mut another).is_none());
        drop(fg_held);
        drop(one);
        assert!(take(&mut another).is_some());
    }

    #[test]
    fn deficit_round_robin_shares_bytes_across_consumers() {
        let s = sched(1, 100);
        let _j = join(&s, Priority::Weights, &["big", "small"]);
        // `big` asks for 100-byte chunks, `small` for 25-byte ones.
        let mut rxs = Vec::new();
        for _ in 0..8 {
            rxs.push(("big", 100u64, s.request(Priority::Weights, "big", 100)));
        }
        for _ in 0..32 {
            rxs.push(("small", 25, s.request(Priority::Weights, "small", 25)));
        }
        let mut bytes: HashMap<&str, u64> = HashMap::new();
        // One copy slot: take the grants in order, each released before the next.
        for _ in 0..20 {
            let (who, b, permit) = rxs
                .iter_mut()
                .find_map(|(w, b, rx)| take(rx).map(|p| (*w, *b, p)))
                .expect("a grant");
            *bytes.entry(who).or_default() += b;
            drop(permit);
        }
        // Deficit round-robin bounds the gap by one quantum plus the largest chunk: `big` alone
        // at the start takes a chunk before `small` queues.
        let (big, small) = (bytes["big"], bytes["small"]);
        assert!(big.abs_diff(small) <= 100 + 100, "big {big} small {small}");
    }

    fn granted(rxs: &mut [oneshot::Receiver<Permit>]) -> Vec<Permit> {
        rxs.iter_mut().filter_map(take).collect()
    }

    #[test]
    fn a_lone_consumer_takes_every_copy_slot_and_not_just_its_cap() {
        let s = sched(32, 1);
        let _a = join(&s, Priority::Weights, &["a"]);
        let mut a: Vec<_> = (0..40)
            .map(|_| s.request(Priority::Weights, "a", 1))
            .collect();
        assert_eq!(
            granted(&mut a).len(),
            32,
            "no one else is joined: the cap of 8 is off"
        );
    }

    #[test]
    fn consumers_waiting_together_are_each_held_to_an_equal_share_of_the_copies() {
        let s = sched(32, 1);
        let _a = join(&s, Priority::Weights, &["a"]);
        let mut a: Vec<_> = (0..48)
            .map(|_| s.request(Priority::Weights, "a", 1))
            .collect();
        let held = granted(&mut a);
        assert_eq!(held.len(), 32);
        let _b = join(&s, Priority::Weights, &["b"]);
        let mut b: Vec<_> = (0..40)
            .map(|_| s.request(Priority::Weights, "b", 1))
            .collect();
        assert!(granted(&mut b).is_empty(), "nothing in flight is preempted");
        // As `a`'s chunks land, `b` takes the freed slots up to its cap, half of them, then `a`
        // refills to its own once back under it.
        let (mut a_new, mut b_new) = (Vec::new(), Vec::new());
        for p in held {
            drop(p);
            a_new.extend(granted(&mut a));
            b_new.extend(granted(&mut b));
        }
        assert_eq!((a_new.len(), b_new.len()), (16, 16));
        // A third consumer holds each to a third of them: the slots the first two free go to it.
        let _c = join(&s, Priority::Weights, &["c"]);
        let mut c: Vec<_> = (0..40)
            .map(|_| s.request(Priority::Weights, "c", 1))
            .collect();
        let mut c_new = Vec::new();
        for p in a_new.into_iter().chain(b_new) {
            drop(p);
            c_new.extend(granted(&mut c));
        }
        assert_eq!(c_new.len(), 32 / 3);
    }

    #[test]
    fn a_newcomer_between_its_grants_holds_the_first_consumer_to_its_cap() {
        // As sessions do, each consumer keeps one request waiting and asks again once granted.
        let s = sched(32, 1);
        let _a = join(&s, Priority::Weights, &["a"]);
        let mut held: Vec<_> = (0..32)
            .map(|_| take(&mut s.request(Priority::Weights, "a", 1)).unwrap())
            .collect();
        let mut a_next = s.request(Priority::Weights, "a", 1);
        let _b = join(&s, Priority::Weights, &["b"]);
        let mut b = s.request(Priority::Weights, "b", 1);
        held.pop();
        let mut b_held = vec![take(&mut b).expect("the first freed slot goes to `b`")];
        // Two more of `a`'s chunks land before `b` asks again: `b` has no chunk waiting.
        held.pop();
        held.pop();
        assert!(
            take(&mut a_next).is_none(),
            "`a` is past its cap while `b` pulls"
        );
        for _ in 0..2 {
            let mut b = s.request(Priority::Weights, "b", 1);
            b_held.push(take(&mut b).expect("`b` takes a slot `a` freed"));
        }
    }

    #[test]
    fn a_consumer_left_alone_takes_the_slots_its_cap_kept_free() {
        let s = sched(32, 1);
        let _a = join(&s, Priority::Weights, &["a"]);
        let b = join(&s, Priority::Weights, &["b"]);
        let mut a: Vec<_> = (0..40)
            .map(|_| s.request(Priority::Weights, "a", 1))
            .collect();
        let held = granted(&mut a);
        assert_eq!(held.len(), 16, "`b` is joined: `a` is held to its share");
        drop(b);
        assert_eq!(granted(&mut a).len(), 16, "`b` left: `a` takes the rest");
    }

    #[test]
    fn foreground_takes_the_slots_a_lone_consumer_frees() {
        let s = sched(32, 1);
        let _w = join(&s, Priority::Weights, &["w"]);
        let _fg = join(&s, Priority::Foreground, &["fg"]);
        let mut w: Vec<_> = (0..40)
            .map(|_| s.request(Priority::Weights, "w", 1))
            .collect();
        let mut held = granted(&mut w);
        assert_eq!(held.len(), 32);
        let mut fg: Vec<_> = (0..3)
            .map(|_| s.request(Priority::Foreground, "fg", 1))
            .collect();
        assert!(
            granted(&mut fg).is_empty(),
            "nothing in flight is preempted"
        );
        let mut fg_held = Vec::new();
        for i in 1..=3 {
            held.pop();
            fg_held.extend(granted(&mut fg));
            assert_eq!(fg_held.len(), i, "each freed slot goes to Foreground");
        }
        held.pop();
        assert!(
            granted(&mut w).is_empty(),
            "Weights waits while Foreground is in flight"
        );
    }
}
