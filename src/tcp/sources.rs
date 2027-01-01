//! A bound on the servers a client pulls stripes from at once.

use tokio::sync::oneshot;

use super::*;

/// The servers a client pulls stripes from at once, at most `most`. A pull holds its server from
/// the time its arm is there until its stripes have ended; a pull of a server already held shares
/// the hold. A pull of another server, once `most` are held, waits until a held server's last
/// pull has ended; the servers that wait are admitted in the order they first asked.
///
/// A hold is taken only once the arm is there, so a holder only moves bytes that its server
/// already has, and a wait for an arm never keeps a server's turn from another.
pub(super) struct Sources {
    state: Mutex<State>,
}

struct State {
    most: usize,
    /// The servers held, each with the count of pulls that hold it.
    held: HashMap<String, usize>,
    /// The servers waiting, in the order they asked, each with the senders of its pulls' holds.
    waiting: VecDeque<(String, Vec<oneshot::Sender<Held>>)>,
    /// The most servers held at once.
    peak: usize,
}

/// A pull's hold on its server, given back when dropped.
pub(super) struct Held {
    sources: Arc<Sources>,
    addr: String,
}

impl Sources {
    pub(super) fn new(most: usize) -> Arc<Self> {
        assert!(most > 0, "a client pulls from a server at least");
        Arc::new(Self {
            state: Mutex::new(State {
                most,
                held: HashMap::new(),
                waiting: VecDeque::new(),
                peak: 0,
            }),
        })
    }

    pub(super) fn most(&self) -> usize {
        self.state.lock().unwrap().most
    }

    /// Sets the most servers held at once: the servers waiting that it leaves room for are
    /// admitted now, and a count under those held takes effect as their pulls end.
    #[cfg(any(test, feature = "python"))]
    pub(super) fn set_most(self: &Arc<Self>, most: usize) {
        assert!(most > 0, "a client pulls from a server at least");
        let admitted = {
            let mut s = self.state.lock().unwrap();
            s.most = most;
            s.admit()
        };
        self.grant(admitted);
    }

    /// A hold on server `addr`, once the server is held or there is room for it.
    pub(super) async fn hold(self: &Arc<Self>, addr: &str) -> Held {
        let waiting = {
            let mut s = self.state.lock().unwrap();
            let room = s.waiting.is_empty() && s.held.len() < s.most;
            if let Some(n) = s.held.get_mut(addr) {
                *n += 1;
                None
            } else if room {
                s.held.insert(addr.to_string(), 1);
                s.peak = s.peak.max(s.held.len());
                None
            } else {
                let (tx, rx) = oneshot::channel();
                match s.waiting.iter_mut().find(|(a, _)| a == addr) {
                    Some((_, pulls)) => pulls.push(tx),
                    None => s.waiting.push_back((addr.to_string(), vec![tx])),
                }
                Some(rx)
            }
        };
        match waiting {
            None => Held {
                sources: self.clone(),
                addr: addr.to_string(),
            },
            Some(rx) => (rx.await).expect("a waiting pull's sender is kept until it is sent"),
        }
    }

    /// Sends each admitted pull its hold. A pull that stopped waiting meanwhile drops the hold
    /// unsent, which gives it back.
    fn grant(self: &Arc<Self>, admitted: Vec<(oneshot::Sender<Held>, String)>) {
        for (tx, addr) in admitted {
            let _ = tx.send(Held {
                sources: self.clone(),
                addr,
            });
        }
    }

    /// The most servers held at once.
    #[cfg(test)]
    pub(super) fn peak(&self) -> usize {
        self.state.lock().unwrap().peak
    }

    /// The servers waiting, in the order they will be admitted.
    #[cfg(test)]
    pub(super) fn waiting(&self) -> Vec<String> {
        let s = self.state.lock().unwrap();
        s.waiting.iter().map(|(a, _)| a.clone()).collect()
    }
}

impl State {
    /// Moves the servers that wait first into the held ones while there is room, skipping those
    /// whose pulls have all stopped waiting: the senders of the pulls admitted, with their server.
    fn admit(&mut self) -> Vec<(oneshot::Sender<Held>, String)> {
        let mut admitted = Vec::new();
        while self.held.len() < self.most {
            let Some((addr, pulls)) = self.waiting.pop_front() else {
                break;
            };
            let pulls: Vec<_> = pulls.into_iter().filter(|tx| !tx.is_closed()).collect();
            if pulls.is_empty() {
                continue;
            }
            self.held.insert(addr.clone(), pulls.len());
            admitted.extend(pulls.into_iter().map(|tx| (tx, addr.clone())));
        }
        self.peak = self.peak.max(self.held.len());
        admitted
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let admitted = {
            let mut s = self.sources.state.lock().unwrap();
            let n = s.held.get_mut(&self.addr).expect("a hold's server is held");
            *n -= 1;
            if *n == 0 {
                s.held.remove(&self.addr);
            }
            s.admit()
        };
        self.sources.grant(admitted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether `task` is still waiting after a moment.
    async fn waits<T>(task: &JoinHandle<T>) -> bool {
        tokio::time::sleep(Duration::from_millis(50)).await;
        !task.is_finished()
    }

    /// Spawns a hold on `addr` and returns once it waits.
    async fn waiting_hold(sources: &Arc<Sources>, addr: &str) -> JoinHandle<Held> {
        let asked = sources.waiting().len();
        let task = {
            let (s, addr) = (sources.clone(), addr.to_string());
            tokio::spawn(async move { s.hold(&addr).await })
        };
        while sources.waiting().len() == asked && !task.is_finished() {
            tokio::task::yield_now().await;
        }
        task
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn at_most_the_bound_of_servers_are_held_and_those_waiting_come_in_the_order_they_asked()
    {
        let s = Sources::new(2);
        let (a, b) = (s.hold("a").await, s.hold("b").await);
        let c = waiting_hold(&s, "c").await;
        let d = waiting_hold(&s, "d").await;
        assert!(waits(&c).await && waits(&d).await, "2 servers are held");
        assert_eq!(s.waiting(), ["c", "d"]);
        // A pull of a server held shares its hold, while other servers wait.
        let a2 = s.hold("a").await;
        drop(a);
        assert!(waits(&c).await, "a is still held by its second pull");
        drop(a2);
        let c = c.await.unwrap();
        assert!(waits(&d).await, "c came before d");
        drop(b);
        let d = d.await.unwrap();
        assert_eq!(s.peak(), 2);
        drop((c, d));
        assert!(s.waiting().is_empty());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_pull_that_stops_waiting_takes_no_servers_turn() {
        let s = Sources::new(1);
        let a = s.hold("a").await;
        let b = waiting_hold(&s, "b").await;
        b.abort();
        assert!(matches!(b.await, Err(e) if e.is_cancelled()));
        let c = waiting_hold(&s, "c").await;
        drop(a);
        let c = c.await.unwrap();
        // Its turn is the next: b, whose pull stopped, holds nothing.
        let b = waiting_hold(&s, "b").await;
        assert!(waits(&b).await, "c is held");
        drop(c);
        drop(b.await.unwrap());
        assert_eq!(s.peak(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_raised_bound_admits_the_servers_waiting() {
        let s = Sources::new(1);
        let a = s.hold("a").await;
        let b = waiting_hold(&s, "b").await;
        s.set_most(2);
        let b = b.await.unwrap();
        assert_eq!(s.peak(), 2);
        drop((a, b));
    }
}
