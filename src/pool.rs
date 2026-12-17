//! A pool of page-aligned output slots in one anonymous mapping, optionally on one NUMA node, and
//! advised for transparent huge pages where the host has them. The pool is split into equal
//! pieces and no slot crosses a piece boundary, so that each slot lies within one piece and each
//! piece can be registered for DMA on its own. Slots are allocated first-fit from the start of
//! the pool.

use std::path::Path;
use std::ptr::NonNull;
use std::sync::{Mutex, OnceLock};

use tokio::sync::Notify;

use crate::Error;

type Result<T> = std::result::Result<T, Error>;

pub const PAGE: usize = 4096;

/// `mbind`'s policy for "allocate on this node, falling back to others when it is full".
const MPOL_PREFERRED: libc::c_int = 1;

/// The bytes of a transparent huge page, if the host backs anonymous memory with them; None where
/// its THP mode is `never` or THP is not built in.
fn thp_bytes() -> Option<usize> {
    static BYTES: OnceLock<Option<usize>> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let thp = Path::new("/sys/kernel/mm/transparent_hugepage");
        let mode = std::fs::read_to_string(thp.join("enabled")).ok()?;
        if mode.contains("[never]") {
            return None;
        }
        let bytes = std::fs::read_to_string(thp.join("hpage_pmd_size")).ok()?;
        Some(
            bytes
                .trim()
                .parse()
                .expect("hpage_pmd_size is a number of bytes"),
        )
    })
}

/// The OS error of the call that just failed, after what failed.
fn os_error(what: String) -> Error {
    let e = std::io::Error::last_os_error();
    std::io::Error::new(e.kind(), format!("{what}: {e}")).into()
}

/// Bytes of every pool mapped and not yet unmapped, in this process.
static LIVE_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Bytes of every pool mapped and not yet unmapped, in this process: whether a pool has been
/// released, which its addresses cannot show once the kernel hands them out again.
pub fn live_bytes() -> usize {
    LIVE_BYTES.load(std::sync::atomic::Ordering::SeqCst)
}

/// Each pool's id, unique in this process, and the ids of the pools mapped and not yet unmapped.
static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static LIVE_IDS: Mutex<std::collections::BTreeSet<u64>> =
    Mutex::new(std::collections::BTreeSet::new());

/// Whether the pool of id `id` is still mapped.
pub fn is_live(id: u64) -> bool {
    LIVE_IDS.lock().unwrap().contains(&id)
}

pub struct Pool {
    id: u64,
    base: NonNull<u8>,
    len: usize,
    piece: usize,
    /// Free ranges `[start, end)` as offsets, sorted, disjoint and coalesced.
    free: Mutex<Vec<(usize, usize)>>,
    freed: Notify,
}

// SAFETY: the pool owns its mapping; slots handed out are disjoint, and the free list is behind a
// mutex.
unsafe impl Send for Pool {}
unsafe impl Sync for Pool {}

impl Pool {
    /// `len` bytes in pieces of `piece` bytes, mapped uninitialized; with `numa_node`, its pages
    /// prefer that node. Where the host has transparent huge pages, the mapping starts on one and
    /// is advised for them. `piece` must be a positive multiple of [`PAGE`] that divides `len`.
    pub fn new(len: usize, piece: usize, numa_node: Option<u32>) -> Result<Self> {
        if piece == 0 || !piece.is_multiple_of(PAGE) || len == 0 || !len.is_multiple_of(piece) {
            return Err(Error::Invalid(format!(
                "pool of {len} bytes in pieces of {piece}: the piece must be a positive \
                 multiple of {PAGE} that divides the pool"
            )));
        }
        // Where the host backs memory with transparent huge pages, the mapping starts on a huge
        // page and is advised for them: with THP's defrag mode `madvise`, the kernel's default, only an
        // advised range is compacted for at its faults, so the pages of a pool that is not get
        // whatever huge pages happen to be free. Mapped with a huge page to spare, then trimmed
        // to the aligned `len` bytes.
        let huge = thp_bytes();
        let spare = huge.unwrap_or(0);
        // SAFETY: an anonymous private mapping, with no address hint.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len + spare,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(os_error(format!("mmap of a {len}-byte pool")));
        }
        let p = match huge {
            None => p,
            Some(huge) => {
                let head = (p as usize).next_multiple_of(huge) - p as usize;
                let p = p as *mut u8;
                // SAFETY: the ends of the mapping just made, outside the `len` bytes kept.
                unsafe {
                    if head > 0 {
                        libc::munmap(p as *mut libc::c_void, head);
                    }
                    if spare > head {
                        libc::munmap(p.add(head + len) as *mut libc::c_void, spare - head);
                    }
                }
                // SAFETY: within the mapping just made.
                let p = unsafe { p.add(head) } as *mut libc::c_void;
                // SAFETY: advice over the pool's own mapping.
                let rc = unsafe { libc::madvise(p, len, libc::MADV_HUGEPAGE) };
                let e = std::io::Error::last_os_error();
                assert_eq!(
                    rc, 0,
                    "madvise of a pool for huge pages, which the host has: {e}"
                );
                p
            }
        };
        LIVE_BYTES.fetch_add(len, std::sync::atomic::Ordering::SeqCst);
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        LIVE_IDS.lock().unwrap().insert(id);
        let pool = Self {
            id,
            base: NonNull::new(p as *mut u8).expect("mmap does not return null on success"),
            len,
            piece,
            free: Mutex::new(vec![(0, len)]),
            freed: Notify::new(),
        };
        if let Some(node) = numa_node {
            // Before anything touches the pages, so that every page is placed by the policy.
            pool.prefer_node(node)?;
        }
        Ok(pool)
    }

    fn prefer_node(&self, node: u32) -> Result<()> {
        if node >= 63 {
            return Err(Error::Invalid(format!("NUMA node {node} is not below 63")));
        }
        let mask: u64 = 1 << node;
        // SAFETY: mbind over this pool's own mapping, with a one-word node mask; the kernel reads
        // `maxnode - 1` bits of it.
        let rc = unsafe {
            libc::syscall(
                libc::SYS_mbind,
                self.base.as_ptr(),
                self.len,
                MPOL_PREFERRED,
                &mask as *const u64,
                64usize,
                0u32,
            )
        };
        if rc != 0 {
            return Err(os_error(format!("mbind of the pool to NUMA node {node}")));
        }
        Ok(())
    }

    /// This pool's id, unique in this process: see [`is_live`].
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn addr(&self) -> usize {
        self.base.as_ptr() as usize
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn piece(&self) -> usize {
        self.piece
    }

    /// The bytes a slot for `n` bytes takes: `n` rounded up to a page.
    pub fn slot_len(n: usize) -> usize {
        n.div_ceil(PAGE) * PAGE
    }

    pub fn ptr(&self, offset: usize) -> *mut u8 {
        debug_assert!(offset < self.len);
        // SAFETY: within the mapping.
        unsafe { self.base.as_ptr().add(offset) }
    }

    /// The offset of a free slot for `n` bytes, or None if no free range holds one within a piece.
    pub fn try_alloc(&self, n: usize) -> Option<usize> {
        let slot = Self::slot_len(n);
        assert!(
            slot > 0 && slot <= self.piece,
            "slot of {slot} bytes, piece {}",
            self.piece
        );
        let mut free = self.free.lock().unwrap();
        for i in 0..free.len() {
            let (a, b) = free[i];
            let mut s = a;
            if s / self.piece != (s + slot - 1) / self.piece {
                s = (s / self.piece + 1) * self.piece;
            }
            if s + slot > b {
                continue;
            }
            let mut rest = Vec::with_capacity(2);
            if s > a {
                rest.push((a, s));
            }
            if s + slot < b {
                rest.push((s + slot, b));
            }
            free.splice(i..=i, rest);
            return Some(s);
        }
        None
    }

    /// A free slot for `n` bytes, waiting for slots to be freed if there is none. Only one task
    /// may wait at a time.
    pub async fn alloc(&self, n: usize) -> usize {
        loop {
            if let Some(offset) = self.try_alloc(n) {
                return offset;
            }
            // A free between the attempt above and this wait leaves a permit, so it is not lost.
            self.freed.notified().await;
        }
    }

    /// Returns the slot for `n` bytes at `offset`.
    pub fn free(&self, offset: usize, n: usize) {
        let (s, e) = (offset, offset + Self::slot_len(n));
        let mut free = self.free.lock().unwrap();
        let i = free.partition_point(|&(a, _)| a < s);
        assert!(
            (i == 0 || free[i - 1].1 <= s) && (i == free.len() || e <= free[i].0),
            "slot [{s}, {e}) freed twice or never allocated"
        );
        free.insert(i, (s, e));
        if i + 1 < free.len() && free[i].1 == free[i + 1].0 {
            free[i].1 = free[i + 1].1;
            free.remove(i + 1);
        }
        if i > 0 && free[i - 1].1 == free[i].0 {
            free[i - 1].1 = free[i].1;
            free.remove(i);
        }
        drop(free);
        self.freed.notify_one();
    }

    /// Free bytes, for tests and accounting.
    pub fn free_bytes(&self) -> usize {
        self.free.lock().unwrap().iter().map(|(a, b)| b - a).sum()
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // SAFETY: the mapping made in `new`; no slot outlives the pool, since each holds an `Arc`.
        unsafe { libc::munmap(self.base.as_ptr() as *mut libc::c_void, self.len) };
        LIVE_BYTES.fetch_sub(self.len, std::sync::atomic::Ordering::SeqCst);
        LIVE_IDS.lock().unwrap().remove(&self.id);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use super::*;

    #[test]
    fn slots_are_page_aligned_first_fit_and_never_cross_a_piece() {
        let pool = Pool::new(4 * PAGE, 2 * PAGE, None).unwrap();
        assert_eq!(pool.addr() % PAGE, 0);
        let a = pool.try_alloc(1).unwrap(); // one page
        let b = pool.try_alloc(PAGE + 1).unwrap(); // two pages: not [PAGE, 3 * PAGE)
        assert_eq!((a, b), (0, 2 * PAGE));
        let c = pool.try_alloc(PAGE).unwrap(); // the page left in piece 0
        assert_eq!(c, PAGE);
        assert_eq!(pool.try_alloc(1), None);
        pool.free(a, 1);
        pool.free(c, PAGE);
        // The two freed pages coalesce into piece 0.
        assert_eq!(pool.try_alloc(2 * PAGE), Some(0));
        pool.free(0, 2 * PAGE);
        pool.free(b, PAGE + 1);
        assert_eq!(pool.free_bytes(), 4 * PAGE);
        assert_eq!(*pool.free.lock().unwrap(), vec![(0, 4 * PAGE)]);
    }

    /// The `VmFlags` of the mapping of this process's that holds `addr`.
    fn vm_flags(addr: usize) -> Vec<String> {
        let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        let mut holds = false;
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
            } else if let (true, Some(flags)) = (holds, line.strip_prefix("VmFlags:")) {
                return flags.split_whitespace().map(String::from).collect();
            }
        }
        panic!("no mapping holds {addr:#x}");
    }

    #[test]
    fn a_pool_starts_on_a_huge_page_and_is_advised_for_them_where_the_host_has_them() {
        let pool = Pool::new(8 << 20, 2 << 20, None).unwrap();
        // Every byte of the pool is mapped: the spare huge page trimmed is outside it.
        // SAFETY: the pool's first and last bytes, which nothing else uses.
        unsafe {
            pool.ptr(0).write_volatile(1);
            pool.ptr(pool.len() - 1).write_volatile(1);
        }
        let flags = vm_flags(pool.addr());
        let advised = flags.iter().any(|f| f == "hg");
        match thp_bytes() {
            Some(huge) => {
                assert_eq!(pool.addr() % huge, 0);
                assert!(advised, "{flags:?}");
            }
            None => assert!(!advised, "{flags:?}"),
        }
    }

    #[test]
    #[should_panic(expected = "freed twice")]
    fn a_slot_freed_twice_panics() {
        let pool = Pool::new(2 * PAGE, 2 * PAGE, None).unwrap();
        let a = pool.try_alloc(1).unwrap();
        pool.free(a, 1);
        pool.free(a, 1);
    }

    #[test]
    #[should_panic(expected = "piece")]
    fn a_slot_larger_than_a_piece_panics() {
        let pool = Pool::new(4 * PAGE, 2 * PAGE, None).unwrap();
        pool.try_alloc(2 * PAGE + 1);
    }

    #[test]
    fn bad_sizes_and_nodes_are_errors() {
        for (len, piece) in [
            (0, PAGE),
            (PAGE, 0),
            (3 * PAGE, 2 * PAGE),
            (2 * PAGE, PAGE + 1),
        ] {
            assert!(Pool::new(len, piece, None).is_err(), "{len} {piece}");
        }
        assert!(Pool::new(PAGE, PAGE, Some(0)).is_ok());
        let err = Pool::new(PAGE, PAGE, Some(62)).err().unwrap().to_string();
        assert!(err.contains("mbind"), "{err}");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn alloc_waits_for_a_free() {
        let pool = Arc::new(Pool::new(PAGE, PAGE, None).unwrap());
        let held = pool.alloc(1).await;
        let waiter = tokio::spawn({
            let pool = pool.clone();
            async move { pool.alloc(PAGE).await }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!waiter.is_finished());
        pool.free(held, 1);
        let got = tokio::time::timeout(Duration::from_secs(10), waiter)
            .await
            .expect("woken by the free")
            .unwrap();
        assert_eq!(got, 0);
    }
}
