//! Pinned memory that a backend allocates for a device, placed by the agent as its own pools are:
//! preferring the node it is for and advised for transparent huge pages before the node's
//! workers fault it in; and memory the backend has faulted in already, in base pages, as jax's
//! copy into a new pinned_host array faults one in, collapsed into huge pages on the node.

use std::any::Any;
use std::sync::{Arc, Mutex};

use tpu_xfer::backend::{Backend, Batch, BatchId, Completion, MemKind, Pair};
use tpu_xfer::{Agent, AgentConfig, Error};

const PAIRS: [Pair; 2] = [
    Pair::Local(MemKind::Pinned, MemKind::Device),
    Pair::Local(MemKind::Device, MemKind::Pinned),
];
const PAGE: usize = 4096;
const HUGE: usize = 2 << 20;
/// The bytes of each allocation: four huge pages.
const N: usize = 4 * HUGE;
/// `get_mempolicy`'s flag for "the policy of the memory at this address", and the policy of
/// "this node, while it has room".
const MPOL_F_ADDR: libc::c_ulong = 1 << 1;
const MPOL_PREFERRED: libc::c_int = 1;

/// An anonymous mapping, unmapped when dropped.
struct Mapping(usize, usize);

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the mapping made for it, which nothing uses once the region is gone.
        unsafe { libc::munmap(self.0 as *mut libc::c_void, self.1) };
    }
}

/// A backend that allocates each pinned buffer as an anonymous mapping of its own from a huge
/// page, neither advised nor bound to a node, and records each allocation's address, node and
/// device. With `prefaulted`, it faults every page in before handing the buffer out, in base
/// pages.
struct Maps {
    prefaulted: bool,
    allocated: Mutex<Vec<(usize, Option<u32>, u32)>>,
}

impl Backend for Maps {
    fn name(&self) -> &str {
        "maps"
    }

    fn pairs(&self) -> &[Pair] {
        &PAIRS
    }

    fn allocates(&self) -> bool {
        true
    }

    fn alloc_pinned(
        &self,
        bytes: u64,
        node: Option<u32>,
        device: u32,
    ) -> Result<(usize, Box<dyn Any + Send + Sync>), Error> {
        let len = bytes as usize + HUGE;
        // SAFETY: an anonymous private mapping, with no address hint.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(p, libc::MAP_FAILED);
        let at = (p as usize).next_multiple_of(HUGE);
        if self.prefaulted {
            // SAFETY: advice over the mapping just made, then a write of each of its pages,
            // which nothing else uses yet.
            unsafe {
                libc::madvise(
                    at as *mut libc::c_void,
                    bytes as usize,
                    libc::MADV_NOHUGEPAGE,
                );
                for page in (at..at + bytes as usize).step_by(PAGE) {
                    (page as *mut u8).write_volatile(1);
                }
            }
        }
        self.allocated.lock().unwrap().push((at, node, device));
        Ok((at, Box::new(Mapping(p as usize, len))))
    }

    fn post(&self, _batch: Batch, _done: Completion) {
        unreachable!("no request moves through it")
    }

    fn cancel(&self, _batch: BatchId) {}
}

/// Whether the host backs anonymous memory with transparent huge pages.
fn thp() -> bool {
    std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
        .is_ok_and(|mode| !mode.contains("[never]"))
}

/// The `VmFlags` and the bytes in transparent huge pages of the mapping that holds `addr`, from
/// /proc/self/smaps.
fn mapping(addr: usize) -> (Vec<String>, usize) {
    let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
    let (mut holds, mut huge) = (false, 0);
    for line in smaps.lines() {
        let range = line.split_once(' ').and_then(|(r, _)| r.split_once('-'));
        let range = range.and_then(|(a, b)| {
            Some((
                usize::from_str_radix(a, 16).ok()?,
                usize::from_str_radix(b, 16).ok()?,
            ))
        });
        if let Some((a, b)) = range {
            holds = a <= addr && addr < b;
        } else if let (true, Some(kb)) = (holds, line.strip_prefix("AnonHugePages:")) {
            huge = kb.trim().trim_end_matches(" kB").parse::<usize>().unwrap() << 10;
        } else if let (true, Some(flags)) = (holds, line.strip_prefix("VmFlags:")) {
            return (flags.split_whitespace().map(String::from).collect(), huge);
        }
    }
    panic!("no mapping holds {addr:#x}");
}

/// The NUMA policy of the memory at `addr`: its mode and its node mask.
fn policy(addr: usize) -> (libc::c_int, u64) {
    let (mut mode, mut mask): (libc::c_int, u64) = (0, 0);
    // SAFETY: get_mempolicy into a one-word mask, which the kernel writes `maxnode - 1` bits of.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_get_mempolicy,
            &mut mode as *mut libc::c_int,
            &mut mask as *mut u64,
            64usize,
            addr,
            MPOL_F_ADDR,
        )
    };
    assert_eq!(rc, 0, "{}", std::io::Error::last_os_error());
    (mode, mask)
}

#[test]
fn a_backends_pinned_memory_is_placed_on_its_node_in_huge_pages_as_the_agents_own_is() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let _in = rt.enter();
    for prefaulted in [false, true] {
        let cfg = AgentConfig {
            threads_per_node: 2,
            ..AgentConfig::default()
        };
        let agent = Agent::new("a", cfg).unwrap();
        let maps = Arc::new(Maps {
            prefaulted,
            allocated: Mutex::default(),
        });
        agent.add_backend(maps.clone());
        let node = agent.topology().nodes()[0].id;
        let pinned = agent
            .alloc_pinned(N as u64, HUGE as u64, Some(node), Some(0))
            .unwrap();
        let (at, asked, device) = maps.allocated.lock().unwrap()[0];
        assert_eq!((asked, device), (Some(node), 0), "{prefaulted}");
        assert_eq!(policy(at), (MPOL_PREFERRED, 1 << node), "{prefaulted}");
        assert_eq!(pinned.numa_node(), Some(node), "{prefaulted}");
        if thp() {
            // Every page in a huge page: faulted in once advised, or collapsed once faulted in.
            let (flags, huge) = mapping(at);
            let advised = flags.iter().any(|f| f == "hg") && !flags.iter().any(|f| f == "nh");
            assert!(advised, "{prefaulted} {flags:?}");
            assert_eq!(huge, N, "{prefaulted}");
        }
    }
}
