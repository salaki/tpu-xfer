//! Worker threads per NUMA node, each pinned to a physical core of its node's own
//! ([`crate::topology::Node::worker_cpus`]), for the CPU work of moves, each job on the node of
//! the memory it is for: the memory a memcpy part reads, a disk I/O's host memory, a pool's
//! pages. A node's threads start with its first job, and end once the workers are dropped and
//! their jobs done.

use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::topology::Topology;

pub(crate) type Job = Box<dyn FnOnce() + Send>;

struct Pool {
    tx: Mutex<mpsc::Sender<Job>>,
}

/// A node's id (none: the threads pinned to no node), the CPUs each of its threads is pinned to,
/// and its threads once started.
type NodePool = (Option<u32>, Vec<Vec<usize>>, OnceLock<Pool>);

pub(crate) struct Workers {
    threads: usize,
    /// Per node of the topology, in its order; last, the threads pinned to no node.
    nodes: Vec<NodePool>,
}

impl Workers {
    pub(crate) fn new(topology: &Topology, threads: usize) -> Self {
        assert!(threads > 0, "workers need a thread per node");
        let mut nodes: Vec<_> = (topology.nodes().iter())
            .map(|n| (Some(n.id), n.worker_cpus(threads), OnceLock::new()))
            .collect();
        nodes.push((None, vec![Vec::new(); threads], OnceLock::new()));
        Self { threads, nodes }
    }

    pub(crate) fn threads(&self) -> usize {
        self.threads
    }

    /// Runs `job` on a thread of `node`'s, or of no node's for `None` or a node not in the
    /// topology. A node without CPUs this process may use runs its jobs unpinned.
    pub(crate) fn spawn(&self, node: Option<u32>, job: Job) {
        let (n, cpus, pool) = (self.nodes.iter())
            .find(|(n, _, _)| *n == node)
            .unwrap_or_else(|| self.nodes.last().expect("the unpinned pool"));
        let pool = pool.get_or_init(|| self.start(*n, cpus));
        pool.tx
            .lock()
            .unwrap()
            .send(job)
            .expect("workers outlive their senders");
    }

    fn start(&self, node: Option<u32>, cpus: &[Vec<usize>]) -> Pool {
        let (tx, rx) = mpsc::channel::<Job>();
        let rx = Arc::new(Mutex::new(rx));
        for (i, cpus) in cpus.iter().enumerate() {
            let (rx, cpus) = (rx.clone(), cpus.clone());
            let name = match node {
                Some(n) => format!("xfer-n{n}-{i}"),
                None => format!("xfer-any-{i}"),
            };
            std::thread::Builder::new()
                .name(name)
                .spawn(move || {
                    crate::topology::pin_thread(&cpus);
                    loop {
                        let job = rx.lock().unwrap().recv();
                        let Ok(job) = job else { return };
                        job();
                    }
                })
                .expect("a worker thread starts");
        }
        Pool { tx: Mutex::new(tx) }
    }

    /// Runs every job of `jobs` on `node`'s threads and returns once all have run.
    pub(crate) fn run_all(&self, node: Option<u32>, jobs: Vec<Job>) {
        let left = Arc::new((Mutex::new(jobs.len()), Condvar::new()));
        for job in jobs {
            let left = left.clone();
            self.spawn(
                node,
                Box::new(move || {
                    job();
                    let (n, done) = &*left;
                    *n.lock().unwrap() -= 1;
                    done.notify_all();
                }),
            );
        }
        let (n, done) = &*left;
        let _all = done.wait_while(n.lock().unwrap(), |n| *n > 0).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_nodes_workers_are_pinned_to_a_core_each_and_fall_back_to_the_nodes_cpus() {
        // A fake node of this host's first allowed CPUs (ascending), as 2 cores: of 2
        // hyperthreads each where 4 CPUs are allowed, of 1 each where only 2 are, as on a 2-CPU
        // CI runner.
        let mine = crate::topology::allowed_cpus();
        assert!(mine.len() >= 2, "{mine:?}");
        let cpus = &mine[..if mine.len() >= 4 { 4 } else { 2 }];
        let sys = tempfile::tempdir().unwrap();
        // A core's hyperthreads numbered apart, as a host numbers them.
        let a: Vec<usize> = cpus.iter().step_by(2).copied().collect();
        let b: Vec<usize> = cpus.iter().skip(1).step_by(2).copied().collect();
        crate::topology::fake::cores(sys.path(), 0, &[&a, &b]);
        let t = Topology::read_from(sys.path(), &mine);
        // Each of a node's workers runs one of the jobs, which wait for each other, and reports
        // the CPUs it is pinned to.
        let pinned = |threads: usize| {
            let w = Workers::new(&t, threads);
            let met = Arc::new(std::sync::Barrier::new(threads));
            let got = Arc::new(Mutex::new(Vec::new()));
            let jobs = (0..threads)
                .map(|_| {
                    let (met, got) = (met.clone(), got.clone());
                    Box::new(move || {
                        met.wait();
                        got.lock().unwrap().push(crate::topology::allowed_cpus());
                    }) as Job
                })
                .collect();
            w.run_all(Some(0), jobs);
            let mut got = got.lock().unwrap().clone();
            got.sort();
            got
        };
        // The CPUs ascending, each core's and the cores by their first.
        assert_eq!(pinned(2), [a, b]);
        // 3 workers on 2 cores: each on all the node's CPUs.
        assert_eq!(pinned(3), vec![cpus.to_vec(); 3]);
    }

    #[test]
    fn a_nodes_jobs_run_on_its_cpus_and_run_all_waits_for_every_one() {
        let t = Topology::read();
        let w = Workers::new(&t, 2);
        for node in t.nodes() {
            let ran = Arc::new(Mutex::new(Vec::new()));
            let jobs = (0..8)
                .map(|_| {
                    let ran = ran.clone();
                    Box::new(move || {
                        // SAFETY: sched_getcpu has no preconditions.
                        let cpu = unsafe { libc::sched_getcpu() };
                        ran.lock().unwrap().push(cpu as usize);
                    }) as Job
                })
                .collect();
            w.run_all(Some(node.id), jobs);
            let ran = ran.lock().unwrap();
            assert_eq!(ran.len(), 8);
            if !node.cpus.is_empty() {
                assert!(
                    ran.iter().all(|c| node.cpus.contains(c)),
                    "{ran:?} on {node:?}"
                );
            }
        }
        // A node the topology does not have runs on the unpinned threads.
        let ran = Arc::new(Mutex::new(0));
        let r = ran.clone();
        w.run_all(
            Some(u32::MAX),
            vec![Box::new(move || *r.lock().unwrap() += 1)],
        );
        assert_eq!(*ran.lock().unwrap(), 1);
    }
}
