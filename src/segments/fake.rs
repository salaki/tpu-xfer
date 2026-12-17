//! Segments in memory behind the rates, latencies, limits and faults a test sets: the
//! [`LocalSegments`] contract, at a remote backend's costs and failures.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use bytes::Bytes;
use tokio::time::Instant;

use super::local::LocalSegments;
use super::{
    KvSegmentStore, KvStoreError, Result, SegmentKey, SegmentMeta, SegmentPrefix, StoreCaps,
    Survives,
};

/// What a [`FakeSegments`] costs and refuses.
#[derive(Debug, Clone, PartialEq)]
pub struct FakeKnobs {
    /// What its caps say it survives.
    pub survives: Survives,
    /// Bytes a second a put writes and a get reads: each waits its bytes over the rate, after
    /// its first byte. `None`: no wait.
    pub write_bytes_per_s: Option<f64>,
    pub read_bytes_per_s: Option<f64>,
    /// The wait before each request does anything.
    pub first_byte: Duration,
    /// The largest segment a put takes.
    pub max_segment_bytes: u64,
    /// Requests taken in any one second; past them, a request fails `Busy`.
    pub requests_per_s: Option<u32>,
}

impl Default for FakeKnobs {
    /// Costs nothing and refuses nothing, as [`LocalSegments`].
    fn default() -> Self {
        Self {
            survives: Survives::Process,
            write_bytes_per_s: None,
            read_bytes_per_s: None,
            first_byte: Duration::ZERO,
            max_segment_bytes: u64::MAX,
            requests_per_s: None,
        }
    }
}

/// A call of the store, as its faults see it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Put,
    Get,
    GetRange,
    Head,
    List,
    Delete,
}

/// What a request does in place of its plain outcome.
#[derive(Debug, Clone)]
pub enum Fault {
    /// Fails with the error, having done nothing.
    Fail(KvStoreError),
    /// Takes effect, then fails with the error: a request whose response is lost.
    FailAfter(KvStoreError),
    /// Of a put: stores the segment with one byte changed and its bytes' CRC-32C recorded, as
    /// storage that rots. Of a get: the store's check finds a byte changed in transit
    /// (`Integrity`). Of a ranged get: returns its bytes with one changed. No other op takes it.
    Corrupt,
}

/// The fault of each request, if any, given its op and its number among every request the store
/// has had, from 0 (a request refused for the request rate counts too).
pub type Faults = Box<dyn Fn(Op, usize) -> Option<Fault> + Send + Sync>;

/// Segments in memory, at the costs and with the failures of [`FakeKnobs`] and its [`Faults`]. A
/// request is counted, checked against the request rate, waits out its first byte, and takes its
/// fault, in that order; then a put checks its size, and a put or a get waits its bytes over its
/// rate.
pub struct FakeSegments {
    inner: LocalSegments,
    knobs: FakeKnobs,
    faults: Faults,
    requests: AtomicUsize,
    /// When each request of the last second was taken, for the request rate.
    taken: Mutex<VecDeque<Instant>>,
}

impl std::fmt::Debug for FakeSegments {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let n = self.requests.load(Ordering::Relaxed);
        (f.debug_struct("FakeSegments"))
            .field("knobs", &self.knobs)
            .field("requests", &n)
            .finish_non_exhaustive()
    }
}

/// `bytes` with one byte changed.
fn corrupted(bytes: &Bytes) -> Bytes {
    let mut v = bytes.to_vec();
    assert!(!v.is_empty(), "corrupted bytes have a byte");
    v[0] ^= 1;
    v.into()
}

impl FakeSegments {
    pub fn new(
        knobs: FakeKnobs,
        faults: impl Fn(Op, usize) -> Option<Fault> + Send + Sync + 'static,
    ) -> Self {
        Self {
            inner: LocalSegments::new(),
            knobs,
            faults: Box::new(faults),
            requests: AtomicUsize::new(0),
            taken: Mutex::default(),
        }
    }

    /// The requests the store has had.
    pub fn requests(&self) -> usize {
        self.requests.load(Ordering::SeqCst)
    }

    /// Counts a request of `op`, refuses it past the request rate, waits out its first byte, and
    /// returns its fault; fails it there if the fault is `Fail`.
    async fn start(&self, op: Op) -> Result<Option<Fault>> {
        let n = self.requests.fetch_add(1, Ordering::SeqCst);
        if let Some(limit) = self.knobs.requests_per_s {
            let now = Instant::now();
            let mut taken = self.taken.lock().unwrap();
            while (taken.front()).is_some_and(|&t| now - t >= Duration::from_secs(1)) {
                taken.pop_front();
            }
            if taken.len() >= limit as usize {
                return Err(KvStoreError::Busy(format!(
                    "request {n}: past {limit} requests a second"
                )));
            }
            taken.push_back(now);
        }
        tokio::time::sleep(self.knobs.first_byte).await;
        let fault = (self.faults)(op, n);
        if let Some(Fault::Corrupt) = fault {
            let takes = matches!(op, Op::Put | Op::Get | Op::GetRange);
            assert!(takes, "{op:?} takes no Corrupt fault");
        }
        match fault {
            Some(Fault::Fail(e)) => Err(e),
            f => Ok(f),
        }
    }

    /// Waits for `bytes` at `rate` bytes a second.
    async fn moving(bytes: usize, rate: Option<f64>) {
        if let Some(rate) = rate {
            tokio::time::sleep(Duration::from_secs_f64(bytes as f64 / rate)).await;
        }
    }
}

/// `result`, or the error of a `FailAfter` fault once the request has taken effect.
fn ended<T>(result: Result<T>, fault: &Option<Fault>) -> Result<T> {
    match fault {
        Some(Fault::FailAfter(e)) => result.and(Err(e.clone())),
        _ => result,
    }
}

#[async_trait::async_trait]
impl KvSegmentStore for FakeSegments {
    async fn put(&self, key: &SegmentKey, data: &[Bytes]) -> Result<()> {
        let fault = self.start(Op::Put).await?;
        let len: usize = data.iter().map(Bytes::len).sum();
        if len as u64 > self.knobs.max_segment_bytes {
            return Err(KvStoreError::Invalid(format!(
                "segment {key} of {len} bytes, past {}",
                self.knobs.max_segment_bytes
            )));
        }
        Self::moving(len, self.knobs.write_bytes_per_s).await;
        let put = self.inner.put(key, data).await;
        if let (Ok(()), Some(Fault::Corrupt)) = (&put, &fault) {
            self.inner.corrupt(key);
        }
        ended(put, &fault)
    }

    async fn get(&self, key: &SegmentKey) -> Result<Bytes> {
        let fault = self.start(Op::Get).await?;
        let got = self.inner.get(key).await?;
        Self::moving(got.len(), self.knobs.read_bytes_per_s).await;
        if let Some(Fault::Corrupt) = fault {
            let stored = crc32c::crc32c(&got);
            return Err(KvStoreError::Integrity {
                key: key.to_string(),
                expected: stored,
                got: crc32c::crc32c(&corrupted(&got)),
            });
        }
        ended(Ok(got), &fault)
    }

    async fn get_range(&self, key: &SegmentKey, range: Range<u64>) -> Result<Bytes> {
        let fault = self.start(Op::GetRange).await?;
        let got = self.inner.get_range(key, range).await?;
        Self::moving(got.len(), self.knobs.read_bytes_per_s).await;
        if let Some(Fault::Corrupt) = fault {
            return Ok(corrupted(&got));
        }
        ended(Ok(got), &fault)
    }

    async fn head(&self, key: &SegmentKey) -> Result<Option<SegmentMeta>> {
        let fault = self.start(Op::Head).await?;
        ended(self.inner.head(key).await, &fault)
    }

    async fn list(&self, prefix: &SegmentPrefix) -> Result<Vec<SegmentMeta>> {
        let fault = self.start(Op::List).await?;
        ended(self.inner.list(prefix).await, &fault)
    }

    async fn delete(&self, prefix: &SegmentPrefix) -> Result<u64> {
        let fault = self.start(Op::Delete).await?;
        ended(self.inner.delete(prefix).await, &fault)
    }

    fn caps(&self) -> StoreCaps {
        let k = &self.knobs;
        StoreCaps {
            survives: k.survives,
            max_segment_bytes: k.max_segment_bytes,
            write_bytes_per_s: k.write_bytes_per_s,
            read_bytes_per_s: k.read_bytes_per_s,
            first_byte: Some(k.first_byte),
            requests_per_s: k.requests_per_s,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::contract::{self, key};
    use super::*;

    fn plain() -> FakeSegments {
        FakeSegments::new(FakeKnobs::default(), |_, _| None)
    }

    #[tokio::test]
    async fn fake_segments_without_faults_keep_the_contract() {
        contract::all(plain).await;
    }

    #[tokio::test(start_paused = true)]
    async fn fake_segments_at_a_slow_backends_costs_keep_the_contract() {
        let knobs = FakeKnobs {
            survives: Survives::Region,
            write_bytes_per_s: Some(1e6),
            read_bytes_per_s: Some(1e7),
            first_byte: Duration::from_millis(100),
            ..FakeKnobs::default()
        };
        contract::all(|| FakeSegments::new(knobs.clone(), |_, _| None)).await;
    }

    #[tokio::test]
    async fn caps_are_the_knobs() {
        let knobs = FakeKnobs {
            survives: Survives::Slice,
            write_bytes_per_s: Some(1.05e9),
            read_bytes_per_s: Some(12e9),
            first_byte: Duration::from_millis(100),
            max_segment_bytes: 1 << 30,
            requests_per_s: Some(1000),
        };
        let caps = FakeSegments::new(knobs, |_, _| None).caps();
        let want = StoreCaps {
            survives: Survives::Slice,
            max_segment_bytes: 1 << 30,
            write_bytes_per_s: Some(1.05e9),
            read_bytes_per_s: Some(12e9),
            first_byte: Some(Duration::from_millis(100)),
            requests_per_s: Some(1000),
        };
        assert_eq!(caps, want);
    }

    #[tokio::test(start_paused = true)]
    async fn a_request_waits_its_first_byte_then_its_bytes_over_the_rate() {
        let knobs = FakeKnobs {
            write_bytes_per_s: Some(1000.0),
            read_bytes_per_s: Some(4000.0),
            first_byte: Duration::from_millis(100),
            ..FakeKnobs::default()
        };
        let store = FakeSegments::new(knobs, |_, _| None);
        let t0 = Instant::now();
        store
            .put(&key(0), &[Bytes::from(vec![7; 2000])])
            .await
            .unwrap();
        assert_eq!(t0.elapsed(), Duration::from_millis(2100));
        let t0 = Instant::now();
        store.get(&key(0)).await.unwrap();
        assert_eq!(t0.elapsed(), Duration::from_millis(600));
        let t0 = Instant::now();
        store.get_range(&key(0), 0..400).await.unwrap();
        assert_eq!(t0.elapsed(), Duration::from_millis(200));
        let t0 = Instant::now();
        store.head(&key(0)).await.unwrap();
        assert_eq!(t0.elapsed(), Duration::from_millis(100));
    }

    #[tokio::test(start_paused = true)]
    async fn requests_past_the_rate_are_busy_until_the_second_passes() {
        let knobs = FakeKnobs {
            requests_per_s: Some(3),
            ..FakeKnobs::default()
        };
        let store = FakeSegments::new(knobs, |_, _| None);
        for _ in 0..3 {
            assert_eq!(store.head(&key(0)).await.unwrap(), None);
        }
        let err = store.put(&key(0), &[]).await.unwrap_err();
        assert!(matches!(err, KvStoreError::Busy(_)), "{err}");
        let busy = |r: Result<Option<SegmentMeta>>| matches!(r, Err(KvStoreError::Busy(_)));
        assert!(busy(store.head(&key(0)).await));
        tokio::time::advance(Duration::from_millis(999)).await;
        assert!(busy(store.head(&key(0)).await));
        tokio::time::advance(Duration::from_millis(1)).await;
        store.put(&key(0), &[]).await.unwrap();
        assert_eq!(store.requests(), 7);
    }

    #[tokio::test]
    async fn a_segment_past_the_size_limit_is_refused() {
        let knobs = FakeKnobs {
            max_segment_bytes: 100,
            ..FakeKnobs::default()
        };
        let store = FakeSegments::new(knobs, |_, _| None);
        store
            .put(&key(0), &[Bytes::from(vec![1; 100])])
            .await
            .unwrap();
        let parts = [Bytes::from(vec![1; 60]), Bytes::from(vec![2; 41])];
        let err = store.put(&key(1), &parts).await.unwrap_err();
        assert!(matches!(err, KvStoreError::Invalid(_)), "{err}");
        assert_eq!(store.head(&key(1)).await.unwrap(), None);
    }

    #[tokio::test]
    async fn a_failed_put_stores_nothing_and_its_retry_succeeds() {
        let busy = KvStoreError::Busy("injected".into());
        let store = FakeSegments::new(FakeKnobs::default(), move |op, n| {
            (op == Op::Put && n == 0).then(|| Fault::Fail(busy.clone()))
        });
        let data = [Bytes::from_static(b"segment")];
        let err = store.put(&key(0), &data).await.unwrap_err();
        assert_eq!(err, KvStoreError::Busy("injected".into()));
        assert_eq!(store.head(&key(0)).await.unwrap(), None);
        store.put(&key(0), &data).await.unwrap();
        assert_eq!(store.get(&key(0)).await.unwrap(), data[0]);
    }

    #[tokio::test]
    async fn a_put_whose_response_is_lost_is_retried_as_create_only() {
        let lost = KvStoreError::Unavailable("response lost".into());
        let store = FakeSegments::new(FakeKnobs::default(), move |op, n| {
            (op == Op::Put && n == 0).then(|| Fault::FailAfter(lost.clone()))
        });
        let data = [Bytes::from_static(b"segment")];
        let err = store.put(&key(0), &data).await.unwrap_err();
        assert!(matches!(err, KvStoreError::Unavailable(_)), "{err}");
        // The put took effect: its retry finds the same bytes, and other bytes conflict.
        assert_eq!(store.head(&key(0)).await.unwrap().unwrap().bytes, 7);
        store.put(&key(0), &data).await.unwrap();
        let err = store.put(&key(0), &[Bytes::from_static(b"segmenT")]).await;
        assert!(matches!(err, Err(KvStoreError::Conflict(_))), "{err:?}");
    }

    #[tokio::test]
    async fn a_rotten_segment_fails_its_whole_get_and_corrupts_its_ranges() {
        let store = FakeSegments::new(FakeKnobs::default(), |op, n| {
            (op == Op::Put && n == 0).then_some(Fault::Corrupt)
        });
        let data = Bytes::from_static(b"0123456789");
        store
            .put(&key(0), std::slice::from_ref(&data))
            .await
            .unwrap();
        let err = store.get(&key(0)).await.unwrap_err();
        let KvStoreError::Integrity { expected, got, .. } = err else {
            panic!("{err}");
        };
        assert_eq!(expected, crc32c::crc32c(&data));
        assert_ne!(got, expected);
        let range = store.get_range(&key(0), 0..4).await.unwrap();
        assert_ne!(range, data.slice(0..4));
        assert_eq!(range.slice(1..), data.slice(1..4));
    }

    #[tokio::test]
    async fn bytes_corrupted_in_transit_fail_a_whole_get_and_change_a_range() {
        let store = FakeSegments::new(FakeKnobs::default(), |op, n| {
            (n >= 1 && matches!(op, Op::Get | Op::GetRange)).then_some(Fault::Corrupt)
        });
        let data = Bytes::from_static(b"0123456789");
        store
            .put(&key(0), std::slice::from_ref(&data))
            .await
            .unwrap();
        let err = store.get(&key(0)).await.unwrap_err();
        assert!(matches!(err, KvStoreError::Integrity { .. }), "{err}");
        let range = store.get_range(&key(0), 2..6).await.unwrap();
        assert_ne!(range, data.slice(2..6));
        // The stored segment is whole: its head and a list are untouched.
        let meta = store.head(&key(0)).await.unwrap().unwrap();
        assert_eq!(meta.crc32c, Some(crc32c::crc32c(&data)));
    }

    #[tokio::test]
    async fn faults_of_lists_and_deletes_fail_them_before_or_after_they_act() {
        let unavailable = KvStoreError::Unavailable("injected".into());
        let store = FakeSegments::new(FakeKnobs::default(), move |op, _| match op {
            Op::List => Some(Fault::Fail(unavailable.clone())),
            Op::Delete => Some(Fault::FailAfter(unavailable.clone())),
            _ => None,
        });
        store
            .put(&key(0), &[Bytes::from_static(b"abc")])
            .await
            .unwrap();
        let run = SegmentPrefix::run("run-1");
        assert!(matches!(
            store.list(&run).await,
            Err(KvStoreError::Unavailable(_))
        ));
        assert!(matches!(
            store.delete(&run).await,
            Err(KvStoreError::Unavailable(_))
        ));
        // The delete took effect.
        assert_eq!(store.head(&key(0)).await.unwrap(), None);
    }
}
