//! Segments as objects of [`Objects`]: GCS's, or a local directory's. Segment `key` is the object
//! `<shard>/<run>/<weight_version>/<kv_spec>/<engine>/<host>/<stream>/<seq>`, where `shard` is two
//! hex digits of a hash of the engine, host and sequence number, so that a fleet's writes spread
//! over 256 key ranges rather than one. A put is one create-only request of at most
//! [`SEGMENT_BYTES`], [`PUTS_IN_FLIGHT`] at once; a list or delete of a prefix that does not name
//! a key lists the objects under the prefix in each shard.

use std::ops::Range;

use bytes::Bytes;
use futures::{StreamExt, TryStreamExt};
use tokio::sync::Semaphore;

use super::{
    check_range, KvSegmentStore, KvStoreError, Result, SegmentKey, SegmentMeta, SegmentPrefix,
    StoreCaps, Stream, Survives,
};
use crate::object::{ObjectError, Objects};

/// The bytes of a segment, the largest a put takes, and the puts a store sends at once (further
/// puts wait for one to end): together the fastest setting measured on a v5p-8 host, 5.6 GB/s a
/// host against 1.08 for one multipart upload. Fixed: a knob waits for a measurement that needs
/// one.
pub const SEGMENT_BYTES: u64 = 256 << 20;
pub const PUTS_IN_FLIGHT: usize = 32;

/// The list or delete requests a call over a prefix keeps in flight.
const REQUESTS_AT_ONCE: usize = 32;

/// Segments as objects of an [`Objects`] (see the module docs).
pub struct GcsSegments {
    objects: Objects,
    /// A permit a put, of [`PUTS_IN_FLIGHT`].
    puts: Semaphore,
}

impl std::fmt::Debug for GcsSegments {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GcsSegments").finish_non_exhaustive()
    }
}

impl From<ObjectError> for KvStoreError {
    fn from(e: ObjectError) -> Self {
        match e {
            ObjectError::Invalid(m) => Self::Invalid(m),
            ObjectError::Throttled { .. } => Self::Busy(e.to_string()),
            ObjectError::Store(
                object_store::Error::PermissionDenied { .. }
                | object_store::Error::Unauthenticated { .. },
            ) => Self::Denied(e.to_string()),
            ObjectError::Store(object_store::Error::NotFound { path, .. }) => Self::NotFound(path),
            ObjectError::Store(_) => Self::Unavailable(e.to_string()),
        }
    }
}

/// The shard of a segment of `engine`'s `host` numbered `seq`.
fn shard(engine: &str, host: u32, seq: u64) -> u8 {
    crate::sums::crc32c(format!("{engine}/{host}/{seq}").as_bytes()) as u8
}

/// The object of segment `key`.
fn object_of(key: &SegmentKey) -> String {
    format!("{:02x}/{key}", shard(&key.engine, key.host, key.seq))
}

/// The segment of object `name`, if `name` is one's.
fn segment_of(name: &str) -> Option<SegmentKey> {
    let [_, run, version, kv_spec, engine, host, stream, seq] =
        <[&str; 8]>::try_from(name.split('/').collect::<Vec<_>>()).ok()?;
    let key = SegmentKey {
        run: run.into(),
        weight_version: version.parse().ok()?,
        kv_spec: kv_spec.into(),
        engine: engine.into(),
        host: host.parse().ok()?,
        stream: Stream::named(stream)?,
        seq: seq.parse().ok()?,
    };
    // The canonical name of a valid key: its own shard, and numbers without leading zeros.
    (key.check().is_ok() && object_of(&key) == name).then_some(key)
}

/// The leading `/`-separated segments of the objects under `prefix`, less their shard, of a
/// prefix that names no key (and so gives no `seq`).
fn unsharded(prefix: &SegmentPrefix) -> String {
    let p = prefix;
    let fields = [
        p.weight_version.map(|v| v.to_string()),
        p.kv_spec.clone(),
        p.engine.clone(),
        p.host.map(|h| h.to_string()),
        p.stream.map(|s| s.name().to_string()),
    ];
    let given = fields.into_iter().map_while(std::convert::identity);
    std::iter::once(p.run.clone())
        .chain(given)
        .collect::<Vec<_>>()
        .join("/")
}

impl GcsSegments {
    pub fn new(objects: Objects) -> Self {
        Self {
            objects,
            puts: Semaphore::new(PUTS_IN_FLIGHT),
        }
    }

    /// Whether the object of `key`, which exists, holds the bytes of `data`.
    async fn holds(&self, key: &SegmentKey, data: &[Bytes]) -> Result<bool> {
        let name = object_of(key);
        let len: usize = data.iter().map(Bytes::len).sum();
        let gone = || KvStoreError::Conflict(format!("{key}: deleted while put"));
        let info = self.objects.head(&name).await?.ok_or_else(gone)?;
        if info.bytes != len as u64 {
            return Ok(false);
        }
        if let Some(crc) = info.crc32c {
            let ours = data.iter().fold(0, |c, d| crate::sums::crc32c_append(c, d));
            return Ok(crc == ours);
        }
        // A local directory's objects carry no CRC-32C: compare the bytes.
        let theirs = self.objects.get(&name).await?.ok_or_else(gone)?;
        Ok(theirs == data.concat())
    }
}

#[async_trait::async_trait]
impl KvSegmentStore for GcsSegments {
    async fn put(&self, key: &SegmentKey, data: &[Bytes]) -> Result<()> {
        key.check()?;
        let len: u64 = data.iter().map(|d| d.len() as u64).sum();
        if len > SEGMENT_BYTES {
            return Err(KvStoreError::Invalid(format!(
                "segment {key} of {len} bytes, past {SEGMENT_BYTES}"
            )));
        }
        let _permit = self.puts.acquire().await.expect("never closed");
        if self.objects.put_new(&object_of(key), data).await? || self.holds(key, data).await? {
            return Ok(());
        }
        Err(KvStoreError::Conflict(key.to_string()))
    }

    async fn get(&self, key: &SegmentKey) -> Result<Bytes> {
        key.check()?;
        let got = self.objects.get_with_info(&object_of(key)).await?;
        let (bytes, info) = got.ok_or_else(|| KvStoreError::NotFound(key.to_string()))?;
        if let Some(expected) = info.crc32c {
            let got = crate::sums::crc32c(&bytes);
            if got != expected {
                return Err(KvStoreError::Integrity {
                    key: key.to_string(),
                    expected,
                    got,
                });
            }
        }
        Ok(bytes)
    }

    async fn get_range(&self, key: &SegmentKey, range: Range<u64>) -> Result<Bytes> {
        key.check()?;
        let name = object_of(key);
        let len = |info: Option<crate::object::ObjectInfo>| {
            info.map(|i| i.bytes)
                .ok_or_else(|| KvStoreError::NotFound(key.to_string()))
        };
        // An empty range is no request of the store's: the segment's size checks it.
        if range.is_empty() {
            check_range(key, &range, len(self.objects.head(&name).await?)?)?;
            return Ok(Bytes::new());
        }
        let read = async {
            let body = self.objects.get_range(&name, range.clone()).await?;
            body.try_collect::<Vec<Bytes>>().await
        };
        match read.await {
            Ok(pieces) => {
                let got = Bytes::from(pieces.concat());
                // The store cuts a range at the segment's end: a short one ends past it.
                check_range(key, &range, range.start + got.len() as u64)?;
                Ok(got)
            }
            Err(e) => {
                let e = KvStoreError::from(e);
                if matches!(e, KvStoreError::NotFound(_)) {
                    return Err(KvStoreError::NotFound(key.to_string()));
                }
                // A range that starts past the end is refused by the store: say so if it is.
                check_range(key, &range, len(self.objects.head(&name).await?)?)?;
                Err(e)
            }
        }
    }

    async fn head(&self, key: &SegmentKey) -> Result<Option<SegmentMeta>> {
        key.check()?;
        let info = self.objects.head(&object_of(key)).await?;
        Ok(info.map(|i| SegmentMeta {
            key: key.clone(),
            bytes: i.bytes,
            crc32c: i.crc32c,
        }))
    }

    /// The object of the key the prefix names, if it names one; else the objects under the
    /// prefix in every shard. A store lists the objects under a name as a directory's, which
    /// the object of that name is not.
    async fn list(&self, prefix: &SegmentPrefix) -> Result<Vec<SegmentMeta>> {
        prefix.check()?;
        if let Some(key) = prefix.key() {
            return Ok(self.head(&key).await?.into_iter().collect());
        }
        let under = unsharded(prefix);
        let lists = futures::stream::iter(0..=u8::MAX)
            .map(|s| {
                let shard_prefix = format!("{s:02x}/{under}");
                async move { self.objects.list(&shard_prefix).await }
            })
            .buffer_unordered(REQUESTS_AT_ONCE)
            .try_collect::<Vec<_>>()
            .await?;
        let mut metas = Vec::new();
        for (name, bytes) in lists.into_iter().flatten() {
            let key = segment_of(&name).ok_or_else(|| {
                KvStoreError::Invalid(format!(
                    "object {name} under the store's root is no segment"
                ))
            })?;
            metas.push(SegmentMeta {
                key,
                bytes,
                crc32c: None,
            });
        }
        metas.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(metas)
    }

    async fn delete(&self, prefix: &SegmentPrefix) -> Result<u64> {
        let metas = self.list(prefix).await?;
        let freed = futures::stream::iter(metas)
            .map(|m| async move {
                let deleted = self.objects.delete(&object_of(&m.key)).await?;
                Ok::<_, KvStoreError>(if deleted { m.bytes } else { 0 })
            })
            .buffer_unordered(REQUESTS_AT_ONCE)
            .try_fold(0, |sum, b| async move { Ok(sum + b) })
            .await?;
        Ok(freed)
    }

    fn caps(&self) -> StoreCaps {
        StoreCaps {
            survives: Survives::Region,
            max_segment_bytes: SEGMENT_BYTES,
            write_bytes_per_s: None,
            read_bytes_per_s: None,
            first_byte: None,
            requests_per_s: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::time::Duration;

    use super::super::contract::{self, key};
    use super::*;
    use crate::object::fake::{self, FakeGcs};
    use crate::object::HttpOptions;

    fn over_fake() -> (Arc<FakeGcs>, GcsSegments) {
        let fake = FakeGcs::new(HashMap::new(), |_: &str, _: usize, _: Duration| None);
        let store = GcsSegments::new(fake::objects(&fake, "sessions/r1", 0));
        (fake, store)
    }

    #[tokio::test]
    async fn segments_over_a_fake_gcs_keep_the_contract() {
        contract::all(|| over_fake().1).await;
    }

    #[tokio::test]
    async fn segments_over_a_local_directory_keep_the_contract() {
        let dirs: std::sync::Mutex<Vec<tempfile::TempDir>> = Default::default();
        contract::all(|| {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().to_str().unwrap().to_string();
            dirs.lock().unwrap().push(dir);
            let objects = Objects::open(&root, &HttpOptions::default(), Arc::default());
            GcsSegments::new(objects.unwrap())
        })
        .await;
    }

    #[tokio::test]
    async fn a_segment_is_an_object_of_its_shard_and_names_its_fields() {
        let (fake, store) = over_fake();
        store
            .put(&key(3), &[Bytes::from_static(b"abc")])
            .await
            .unwrap();
        let name = format!(
            "{:02x}/run-1/7/a1b2c3/engine-0/1/blocks/3",
            shard("engine-0", 1, 3)
        );
        assert_eq!(fake.keys(), [format!("sessions/r1/{name}")]);
        assert_eq!(segment_of(&name), Some(key(3)));
        // Of another shard, or not of a key's form: no segment.
        let other = format!("{:02x}{}", shard("engine-0", 1, 3) ^ 1, &name[2..]);
        assert_eq!(segment_of(&other), None);
        assert_eq!(segment_of("00/run-1/7"), None);
        // A fleet's segments spread over the shards.
        let shards: std::collections::HashSet<u8> = (0..64)
            .flat_map(|e| (0..4).flat_map(move |h| (0..8).map(move |s| (e, h, s))))
            .map(|(e, h, s)| shard(&format!("engine-{e}"), h, s))
            .collect();
        assert!(shards.len() > 250, "{}", shards.len());
    }

    #[tokio::test]
    async fn a_put_is_one_create_only_request_and_a_conflict_heads_the_object() {
        let (fake, store) = over_fake();
        let data = [Bytes::from_static(b"abc"), Bytes::from_static(b"def")];
        store.put(&key(0), &data).await.unwrap();
        assert_eq!(fake.sent().len(), 1);
        // The same bytes again: refused by the precondition, then found equal by the head's
        // CRC-32C; other bytes of the same size are not.
        store
            .put(&key(0), &[Bytes::from_static(b"abcdef")])
            .await
            .unwrap();
        let err = store.put(&key(0), &[Bytes::from_static(b"abcdeF")]).await;
        assert!(matches!(err, Err(KvStoreError::Conflict(_))), "{err:?}");
        let statuses: Vec<u16> = fake.sent().iter().map(|s| s.status).collect();
        assert_eq!(statuses, [200, 412, 200, 412, 200]);
    }

    #[tokio::test]
    async fn a_segment_past_segment_bytes_is_refused_without_a_request() {
        let (fake, store) = over_fake();
        assert_eq!(store.caps().max_segment_bytes, SEGMENT_BYTES);
        let half = SEGMENT_BYTES as usize / 2;
        let parts = [Bytes::from(vec![0; half]), Bytes::from(vec![0; half + 1])];
        let err = store.put(&key(0), &parts).await.unwrap_err();
        assert!(matches!(err, KvStoreError::Invalid(_)), "{err}");
        assert!(fake.sent().is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn at_most_puts_in_flight_puts_are_sent_at_once_and_the_rest_wait() {
        let (fake, store) = over_fake();
        *fake.latency.lock().unwrap() = Duration::from_millis(100);
        let n = 2 * PUTS_IN_FLIGHT + 1;
        let keys: Vec<SegmentKey> = (0..n as u64).map(key).collect();
        let puts = keys.iter().map(|k| store.put(k, &[]));
        for put in futures::future::join_all(puts).await {
            put.unwrap();
        }
        assert_eq!(fake.max_in_flight(), PUTS_IN_FLIGHT);
        assert_eq!(fake.keys().len(), n);
    }

    #[tokio::test]
    async fn a_whole_get_is_checked_against_the_crc_gcs_reports() {
        let (fake, store) = over_fake();
        store
            .put(&key(0), &[Bytes::from_static(b"abc")])
            .await
            .unwrap();
        let name = format!("sessions/r1/{}", object_of(&key(0)));
        fake.crc32cs.lock().unwrap().insert(name, 7);
        let err = store.get(&key(0)).await.unwrap_err();
        let want = KvStoreError::Integrity {
            key: key(0).to_string(),
            expected: 7,
            got: crc32c::crc32c(b"abc"),
        };
        assert_eq!(err, want);
        // A range is not checked.
        assert_eq!(store.get_range(&key(0), 1..3).await.unwrap(), "bc");
    }

    #[tokio::test(start_paused = true)]
    async fn throttled_puts_are_attempted_again_and_refusals_map_to_their_kinds() {
        let fault = |key: &str, n: usize, _: Duration| match key {
            k if k.ends_with("/blocks/0") && n < 2 => Some(429),
            k if k.ends_with("/blocks/1") => Some(403),
            k if k.ends_with("/blocks/2") => Some(500),
            _ => None,
        };
        let fake = FakeGcs::new(HashMap::new(), fault);
        let store = GcsSegments::new(fake::objects(&fake, "sessions/r1", 0));
        store
            .put(&key(0), &[Bytes::from_static(b"abc")])
            .await
            .unwrap();
        let statuses: Vec<u16> = fake.sent().iter().map(|s| s.status).collect();
        assert_eq!(statuses, [429, 429, 200]);
        let err = store.put(&key(1), &[]).await.unwrap_err();
        assert!(matches!(err, KvStoreError::Denied(_)), "{err}");
        let err = store.get(&key(2)).await.unwrap_err();
        assert!(matches!(err, KvStoreError::Unavailable(_)), "{err}");
    }
}
