//! A bound on the bytes a client has pulled but not yet landed from one server.

use std::sync::atomic::AtomicU64;

use super::*;

/// The unit a window counts in: a reservation is rounded up to whole units, so the bytes counted
/// are at least the bytes in flight.
const UNIT: u64 = 1024;

pub(super) struct PullWindow {
    units: Arc<Semaphore>,
    /// The most bytes a reservation holds: the window, in whole units.
    most: u64,
    used: AtomicU64,
    peak: AtomicU64,
}

/// Bytes held in a [`PullWindow`] until dropped.
pub(super) struct Reserved<'a> {
    window: &'a PullWindow,
    bytes: u64,
    _units: OwnedSemaphorePermit,
}

impl PullWindow {
    /// A window of `bytes`, at least one unit and at most `u32::MAX` units.
    pub(super) fn new(bytes: u64) -> Self {
        let units = (bytes / UNIT).min(u64::from(u32::MAX));
        assert!(
            units > 0,
            "a window of {bytes} bytes holds no unit of {UNIT}"
        );
        Self {
            units: Arc::new(Semaphore::new(units as usize)),
            most: units * UNIT,
            used: AtomicU64::new(0),
            peak: AtomicU64::new(0),
        }
    }

    /// The most bytes one reservation holds; a pull longer than this is pulled in parts.
    pub(super) fn most(&self) -> u64 {
        self.most
    }

    /// Reserves `bytes`, at most [`Self::most`], once the window has room, in the order asked.
    pub(super) async fn reserve(&self, bytes: u64) -> Reserved<'_> {
        assert!(
            bytes <= self.most,
            "{bytes} bytes in a window of {}",
            self.most
        );
        let units = bytes.div_ceil(UNIT) as u32;
        let permit = self.units.clone().acquire_many_owned(units).await;
        let units = permit.expect("a window's semaphore is never closed");
        let used = self.used.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak.fetch_max(used, Ordering::Relaxed);
        Reserved {
            window: self,
            bytes,
            _units: units,
        }
    }

    /// The most bytes held at once.
    #[cfg(test)]
    pub(super) fn peak(&self) -> u64 {
        self.peak.load(Ordering::Relaxed)
    }
}

impl Drop for Reserved<'_> {
    fn drop(&mut self) {
        self.window.used.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}
