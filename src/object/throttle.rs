//! Patient retries of the requests GCS throttles.
//!
//! GCS answers HTTP 429 (SlowDown, "too many requests") or 503 while a bucket's IO capacity ramps
//! up, which it does over tens of minutes, as when a whole fleet reads a freshly written checkpoint
//! at once. object_store's own retries of a request reuse the first attempt's bearer token and give
//! up within about a minute. So the store's GCS client hands a throttled response up as an error of
//! a kind object_store does not retry, carrying a [`ThrottledResponse`] (see `store.rs`), and
//! [`patiently`] and [`resuming`] retry it here: each attempt is a new request, for which
//! object_store fetches its token anew. Every other error keeps object_store's retries.

use std::future::Future;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
use futures::future::BoxFuture;
use futures::stream::{BoxStream, StreamExt};
use tokio::time::Instant;

use super::{ObjectError, Result};

// The waits between the attempts of a throttled request double from `FIRST_WAIT` up to
// `MAX_WAIT`, each drawn from the upper half of its bound, and a request is given up once its next
// wait would end more than `WINDOW` after its first throttled response. They are constants: what
// they wait out is GCS's ramp-up of a bucket's capacity, the same for every deployment.
const FIRST_WAIT: Duration = Duration::from_secs(1);
const MAX_WAIT: Duration = Duration::from_secs(30);
const WINDOW: Duration = Duration::from_secs(15 * 60);

/// The bytes of a throttled response's body kept for the logs and the error.
const BODY_BYTES: usize = 160;

/// A response that GCS throttled a request with: its status, and the start of its body.
#[derive(Debug, thiserror::Error)]
#[error("HTTP {status}: {body}")]
pub struct ThrottledResponse {
    pub status: u16,
    pub body: String,
}

impl ThrottledResponse {
    pub fn new(status: u16, body: &[u8]) -> Self {
        Self {
            status,
            body: String::from_utf8_lossy(&body[..body.len().min(BODY_BYTES)]).into_owned(),
        }
    }
}

/// Whether `status` is one GCS throttles requests with.
pub fn throttles(status: u16) -> bool {
    status == 429 || status == 503
}

/// The [`ThrottledResponse`] that `e` reports, if any.
fn throttled(e: &ObjectError) -> Option<&ThrottledResponse> {
    let ObjectError::Store(e) = e else {
        return None;
    };
    let mut next: Option<&(dyn std::error::Error + 'static)> = Some(e);
    while let Some(err) = next {
        if let Some(t) = err.downcast_ref::<ThrottledResponse>() {
            return Some(t);
        }
        next = err.source();
    }
    None
}

static REQUESTS: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);
static WAIT_NS: AtomicU64 = AtomicU64::new(0);
static GAVE_UP: AtomicU64 = AtomicU64::new(0);

/// This process's throttled requests so far: those throttled at least once, the waits before
/// their next attempts and the seconds waited, and those given up.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Totals {
    pub requests: u64,
    pub waits: u64,
    pub wait_s: f64,
    pub gave_up: u64,
}

impl std::fmt::Display for Totals {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "this process waited {:.0} s in {} waits on {} throttled requests, {} given up",
            self.wait_s, self.waits, self.requests, self.gave_up
        )
    }
}

pub fn totals() -> Totals {
    let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
    Totals {
        requests: n(&REQUESTS),
        waits: n(&WAITS),
        wait_s: n(&WAIT_NS) as f64 / 1e9,
        gave_up: n(&GAVE_UP),
    }
}

/// The bound of the wait after a request's `n`th throttled attempt (from 0).
fn bound(n: u32) -> Duration {
    MAX_WAIT.min(FIRST_WAIT.saturating_mul(1 << n.min(16)))
}

/// One request's throttling so far.
struct Throttle {
    key: String,
    first: Option<Instant>,
    waits: u32,
    waited: Duration,
}

impl Throttle {
    fn new(key: String) -> Self {
        Self {
            key,
            first: None,
            waits: 0,
            waited: Duration::ZERO,
        }
    }

    /// Waits before the next attempt of the request, which failed with `e`, if GCS throttled it
    /// and its window holds the wait; otherwise returns `e`, as [`ObjectError::Throttled`] if GCS
    /// throttled it. Logs a line each time the wait's bound grows.
    async fn wait(&mut self, e: ObjectError) -> Result<()> {
        let Some(response) = throttled(&e) else {
            return Err(e);
        };
        let now = Instant::now();
        let first = *self.first.get_or_insert_with(|| {
            REQUESTS.fetch_add(1, Ordering::Relaxed);
            now
        });
        let wait = bound(self.waits).mul_f64(0.5 + fastrand::f64() / 2.0);
        if now + wait > first + WINDOW {
            GAVE_UP.fetch_add(1, Ordering::Relaxed);
            return Err(ObjectError::Throttled {
                key: std::mem::take(&mut self.key),
                attempts: self.waits + 1,
                waited: self.waited,
                total: totals(),
                source: Box::new(e),
            });
        }
        if self.waits == 0 || bound(self.waits) > bound(self.waits - 1) {
            eprintln!(
                "tpu_xfer: {}: GCS throttled attempt {} ({response}); the next in {:.1} s, \
                 {:.0} s into its throttling",
                self.key,
                self.waits + 1,
                wait.as_secs_f64(),
                (now - first).as_secs_f64(),
            );
        }
        tokio::time::sleep(wait).await;
        self.waits += 1;
        self.waited += wait;
        WAITS.fetch_add(1, Ordering::Relaxed);
        WAIT_NS.fetch_add(wait.as_nanos() as u64, Ordering::Relaxed);
        Ok(())
    }
}

/// The result of `attempt()`, which is attempted again, after a wait, each time GCS throttles it
/// (see the module docs). `key` names the request in the logs and the error.
pub(crate) async fn patiently<T, F, Fut>(key: &str, attempt: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    retried(&mut Throttle::new(key.to_string()), attempt).await
}

/// [`patiently`], with the request's throttling so far in `throttle`.
async fn retried<T, F, Fut>(throttle: &mut Throttle, mut attempt: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    loop {
        match attempt().await {
            Err(e) => throttle.wait(e).await?,
            done => return done,
        }
    }
}

/// A stream of an object's bytes.
pub type Body = BoxStream<'static, Result<Bytes>>;

/// The bytes `range` of an object, where `open(r)` starts a read of its bytes `r`. A read that
/// GCS throttles, whether as it starts or as object_store resumes a body cut short, is started
/// again from the first byte not yet yielded, after a wait (see the module docs). `key` names the
/// object in the logs and the error.
pub(crate) async fn resuming<F>(key: String, range: Range<u64>, open: F) -> Result<Body>
where
    F: Fn(Range<u64>) -> BoxFuture<'static, Result<Body>> + Send + Sync + 'static,
{
    let mut throttle = Throttle::new(key);
    let body = retried(&mut throttle, || open(range.clone())).await?;
    let state = (body, range, throttle, open);
    let stream = futures::stream::try_unfold(
        state,
        |(mut body, mut range, mut throttle, open)| async move {
            loop {
                match body.next().await {
                    None => return Ok::<_, ObjectError>(None),
                    Some(Ok(bytes)) => {
                        range.start += bytes.len() as u64;
                        return Ok(Some((bytes, (body, range, throttle, open))));
                    }
                    Some(Err(e)) => {
                        throttle.wait(e).await?;
                        body = retried(&mut throttle, || open(range.clone())).await?;
                    }
                }
            }
        },
    );
    Ok(stream.boxed())
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use object_store::client::{HttpError, HttpErrorKind};

    use super::*;

    /// An error as object_store reports a request of a store whose HTTP client answered with
    /// `status`: a throttled one as `store.rs`'s client hands it up.
    fn store_error(status: u16) -> ObjectError {
        let source: Box<dyn std::error::Error + Send + Sync> = if throttles(status) {
            let t = ThrottledResponse::new(status, b"<Error><Code>SlowDown</Code></Error>");
            Box::new(HttpError::new(HttpErrorKind::Unknown, t))
        } else {
            format!("HTTP {status}").into()
        };
        ObjectError::Store(object_store::Error::Generic {
            store: "GCS",
            source,
        })
    }

    #[test]
    fn only_429_and_503_are_throttled() {
        assert!(throttled(&store_error(429)).is_some());
        assert!(throttled(&store_error(503)).is_some());
        for status in [400, 403, 404, 500, 502] {
            assert!(throttled(&store_error(status)).is_none(), "{status}");
        }
        assert!(throttled(&ObjectError::Invalid("429".into())).is_none());
    }

    /// Runs `patiently` over attempts that fail with `statuses` in turn, then succeed; returns its
    /// result, and when each attempt was made, from the first.
    async fn attempts(statuses: Vec<u16>) -> (Result<usize>, Vec<Duration>) {
        let t0 = Instant::now();
        let at = Mutex::new(vec![]);
        let result = patiently("k", || {
            let n = {
                let mut at = at.lock().unwrap();
                at.push(t0.elapsed());
                at.len() - 1
            };
            let status = statuses.get(n).copied();
            async move { status.map_or(Ok(n), |s| Err(store_error(s))) }
        })
        .await;
        (result, at.into_inner().unwrap())
    }

    #[tokio::test(start_paused = true)]
    async fn throttled_attempts_wait_jittered_doubling_bounds_up_to_the_cap() {
        let statuses = [429, 503].repeat(10);
        let (got, at) = attempts(statuses.clone()).await;
        assert_eq!(got.unwrap(), statuses.len());
        let waits: Vec<Duration> = at.windows(2).map(|w| w[1] - w[0]).collect();
        for (n, w) in waits.iter().enumerate() {
            let b = bound(n as u32);
            assert!((b / 2..=b).contains(w), "wait {n}: {w:?} over {b:?}");
        }
        assert_eq!(bound(0), Duration::from_secs(1));
        assert_eq!(bound(5), MAX_WAIT);
        assert_eq!(bound(40), MAX_WAIT);
        // Jittered: the waits at the cap are not all alike.
        let capped: Vec<_> = waits[5..].iter().collect();
        assert!(capped.iter().any(|w| w != &capped[0]), "{capped:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_request_throttled_past_its_window_is_given_up_within_it() {
        let before = totals();
        let (got, at) = attempts(vec![429; 1000]).await;
        let err = got.unwrap_err();
        let ObjectError::Throttled {
            attempts, source, ..
        } = &err
        else {
            panic!("{err}");
        };
        assert_eq!(*attempts as usize, at.len());
        assert!(throttled(source).is_some());
        // Within the window, and close to its end: at most a capped wait short of it.
        let last = *at.last().unwrap();
        assert!(last <= WINDOW && last > WINDOW - MAX_WAIT, "{last:?}");
        // Over 15 min at a capped 15-30 s per wait, after the first few.
        assert!((30..=70).contains(&at.len()), "{}", at.len());
        let after = totals();
        assert!(after.gave_up > before.gave_up && after.requests > before.requests);
        assert!(after.wait_s - before.wait_s >= (WINDOW - MAX_WAIT).as_secs_f64());
        assert!(err.to_string().contains("this process waited"), "{err}");
    }

    #[tokio::test(start_paused = true)]
    async fn other_errors_fail_at_once() {
        for status in [403, 404, 500] {
            let (got, at) = attempts(vec![status]).await;
            assert!(matches!(got, Err(ObjectError::Store(_))), "{status}");
            assert_eq!(at.len(), 1, "{status}");
        }
        // A throttled attempt waits, and the error after it fails the request at once.
        let (got, at) = attempts(vec![429, 500]).await;
        assert!(matches!(got, Err(ObjectError::Store(_))));
        assert_eq!(at.len(), 2);
    }

    /// An opener of reads of `data` whose `n`th read (from 0) fails as `plan[n]` says: `Some(0)`
    /// throttled as it starts, `Some(k)` throttled after `k` bytes of its body, `None` not at
    /// all. Records each read's range.
    fn opener(
        data: Bytes,
        plan: Vec<Option<usize>>,
        ranges: Arc<Mutex<Vec<Range<u64>>>>,
    ) -> impl Fn(Range<u64>) -> BoxFuture<'static, Result<Body>> + Send + Sync + 'static {
        move |r: Range<u64>| -> BoxFuture<'static, Result<Body>> {
            let n = {
                let mut ranges = ranges.lock().unwrap();
                ranges.push(r.clone());
                ranges.len() - 1
            };
            let fails = plan.get(n).copied().flatten();
            let bytes = data.slice(r.start as usize..r.end as usize);
            Box::pin(async move {
                let Some(k) = fails else {
                    // In pieces of 3 bytes, as a network body arrives.
                    let pieces: Vec<Result<Bytes>> = (0..bytes.len())
                        .step_by(3)
                        .map(|i| Ok(bytes.slice(i..(i + 3).min(bytes.len()))))
                        .collect();
                    return Ok(futures::stream::iter(pieces).boxed());
                };
                if k == 0 {
                    return Err(store_error(429));
                }
                let pieces = vec![Ok(bytes.slice(..k)), Err(store_error(503))];
                Ok(futures::stream::iter(pieces).boxed())
            })
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_range_read_throttled_mid_body_resumes_from_its_first_byte_not_yielded() {
        let data = Bytes::from((0..100u8).collect::<Vec<_>>());
        let ranges = Arc::default();
        let plan = vec![Some(0), Some(7), Some(0), Some(20), None];
        let open = opener(data.clone(), plan, Arc::clone(&ranges));
        let body = resuming("k".into(), 10..90, open).await.unwrap();
        let got: Vec<Bytes> = body.map(|r| r.unwrap()).collect().await;
        assert_eq!(got.concat(), data[10..90]);
        assert_eq!(
            *ranges.lock().unwrap(),
            [10..90, 10..90, 17..90, 17..90, 37..90]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_range_read_failing_otherwise_mid_body_fails() {
        let open = |_: Range<u64>| -> BoxFuture<'static, Result<Body>> {
            Box::pin(async {
                let pieces = vec![Ok(Bytes::from_static(b"ab")), Err(store_error(500))];
                Ok(futures::stream::iter(pieces).boxed())
            })
        };
        let body = resuming("k".into(), 0..4, open).await.unwrap();
        let got: Vec<Result<Bytes>> = body.collect().await;
        assert_eq!(got.len(), 2);
        assert!(matches!(&got[1], Err(ObjectError::Store(_))));
    }
}
