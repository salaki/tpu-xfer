//! Segments of KV kept outside the engine that computed them, so that a session outlives its
//! engine: a [`KvSegmentStore`] holds segments, each an engine host's bytes of one stream (its KV
//! blocks, or its sessions' per-session state), under a [`SegmentKey`]. A key names the weight
//! version and the `kv_spec` the KV was computed under, so a segment is only ever imported by an
//! engine of the same model, layout and weights, and a version's segments are deleted together.
//!
//! Backends: [`local`], in this process's memory; [`fake`], in memory, with rates, latencies,
//! limits and faults set by a test; and `gcs` (feature `gcs`), objects of
//! [`crate::object::Objects`].

use std::fmt;
use std::ops::Range;
use std::time::Duration;

use bytes::Bytes;

pub mod fake;
#[cfg(feature = "gcs")]
pub mod gcs;
pub mod local;

/// What a call of a [`KvSegmentStore`] refuses or fails with.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KvStoreError {
    /// A key, prefix, range or size refused as given.
    #[error("{0}")]
    Invalid(String),
    #[error("no segment {0}")]
    NotFound(String),
    /// A put found other bytes under its key.
    #[error("segment {0} holds other bytes")]
    Conflict(String),
    /// A segment's bytes differ from the CRC-32C recorded when it was put.
    #[error("segment {key} read with CRC-32C {got:#010x}, recorded {expected:#010x}")]
    Integrity {
        key: String,
        expected: u32,
        got: u32,
    },
    /// The backend refused the request for its request rate; it may succeed later.
    #[error("busy: {0}")]
    Busy(String),
    /// The backend failed the request; it may succeed later.
    #[error("unavailable: {0}")]
    Unavailable(String),
    /// The backend refused the caller's credentials.
    #[error("denied: {0}")]
    Denied(String),
}

pub type Result<T> = std::result::Result<T, KvStoreError>;

/// A segment's stream: the KV blocks of an engine host's sessions, or their per-session state
/// (window pages, a recurrent state), which a session's next turn replaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stream {
    Blocks,
    State,
}

impl Stream {
    pub const ALL: [Self; 2] = [Self::Blocks, Self::State];

    /// The stream's snake_case name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Blocks => "blocks",
            Self::State => "state",
        }
    }

    /// The stream named `name`.
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }
}

/// A segment's name: the run and the weight version it belongs to, the engine's `kv_spec`
/// fingerprint, the engine and its host that wrote it, its stream, and its sequence number in
/// that stream. Keys order by their fields in turn. `run`, `kv_spec` and `engine` are 1 to
/// [`MAX_NAME_BYTES`] of ASCII letters, digits, `.`, `_` and `-`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SegmentKey {
    pub run: String,
    pub weight_version: u64,
    pub kv_spec: String,
    pub engine: String,
    pub host: u32,
    pub stream: Stream,
    pub seq: u64,
}

/// The longest `run`, `kv_spec` or `engine` of a key.
pub const MAX_NAME_BYTES: usize = 128;

fn check_name(what: &str, name: &str) -> Result<()> {
    let ok = (1..=MAX_NAME_BYTES).contains(&name.len())
        && (name.bytes()).all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
    if ok {
        return Ok(());
    }
    Err(KvStoreError::Invalid(format!(
        "{what} {name:?} is not 1 to {MAX_NAME_BYTES} of ASCII letters, digits, '.', '_' and '-'"
    )))
}

impl SegmentKey {
    /// Refuses a key whose names are not of the characters and lengths a key takes.
    pub fn check(&self) -> Result<()> {
        check_name("run", &self.run)?;
        check_name("kv_spec", &self.kv_spec)?;
        check_name("engine", &self.engine)
    }
}

impl fmt::Display for SegmentKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let k = self;
        write!(
            f,
            "{}/{}/{}/{}/{}/{}/{}",
            k.run,
            k.weight_version,
            k.kv_spec,
            k.engine,
            k.host,
            k.stream.name(),
            k.seq
        )
    }
}

/// The segments of a run whose leading fields, in [`SegmentKey`]'s order, are those given: a
/// field is given only if every field before it is. `SegmentPrefix::from(&key)` is the key alone.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SegmentPrefix {
    pub run: String,
    pub weight_version: Option<u64>,
    pub kv_spec: Option<String>,
    pub engine: Option<String>,
    pub host: Option<u32>,
    pub stream: Option<Stream>,
    pub seq: Option<u64>,
}

impl SegmentPrefix {
    /// Every segment of `run`.
    pub fn run(run: impl Into<String>) -> Self {
        Self {
            run: run.into(),
            ..Self::default()
        }
    }

    /// Refuses a prefix that gives a field after one it does not give, or names a key cannot
    /// hold.
    pub fn check(&self) -> Result<()> {
        let given = [
            self.weight_version.is_some(),
            self.kv_spec.is_some(),
            self.engine.is_some(),
            self.host.is_some(),
            self.stream.is_some(),
            self.seq.is_some(),
        ];
        if given.windows(2).any(|w| !w[0] && w[1]) {
            return Err(KvStoreError::Invalid(format!(
                "{self:?} gives a field after one it does not"
            )));
        }
        check_name("run", &self.run)?;
        if let Some(kv_spec) = &self.kv_spec {
            check_name("kv_spec", kv_spec)?;
        }
        if let Some(engine) = &self.engine {
            check_name("engine", engine)?;
        }
        Ok(())
    }

    /// The key the prefix names, if it gives every field.
    pub fn key(&self) -> Option<SegmentKey> {
        Some(SegmentKey {
            run: self.run.clone(),
            weight_version: self.weight_version?,
            kv_spec: self.kv_spec.clone()?,
            engine: self.engine.clone()?,
            host: self.host?,
            stream: self.stream?,
            seq: self.seq?,
        })
    }

    /// Whether `key` is under the prefix.
    pub fn matches(&self, key: &SegmentKey) -> bool {
        fn eq<T: PartialEq>(given: &Option<T>, field: &T) -> bool {
            given.as_ref().is_none_or(|g| g == field)
        }
        self.run == key.run
            && eq(&self.weight_version, &key.weight_version)
            && eq(&self.kv_spec, &key.kv_spec)
            && eq(&self.engine, &key.engine)
            && eq(&self.host, &key.host)
            && eq(&self.stream, &key.stream)
            && eq(&self.seq, &key.seq)
    }
}

impl From<&SegmentKey> for SegmentPrefix {
    fn from(k: &SegmentKey) -> Self {
        Self {
            run: k.run.clone(),
            weight_version: Some(k.weight_version),
            kv_spec: Some(k.kv_spec.clone()),
            engine: Some(k.engine.clone()),
            host: Some(k.host),
            stream: Some(k.stream),
            seq: Some(k.seq),
        }
    }
}

/// A stored segment: its key, its size, and its CRC-32C where the backend reports one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentMeta {
    pub key: SegmentKey,
    pub bytes: u64,
    pub crc32c: Option<u32>,
}

/// The widest failure a backend's segments outlive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Survives {
    /// The writing process's exit.
    Process,
    /// The loss of the writing host.
    Host,
    /// The loss of the writing slice.
    Slice,
    /// The loss of any slice of the region.
    Region,
}

impl Survives {
    pub const ALL: [Self; 4] = [Self::Process, Self::Host, Self::Slice, Self::Region];

    /// The failure's snake_case name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Process => "process",
            Self::Host => "host",
            Self::Slice => "slice",
            Self::Region => "region",
        }
    }

    /// The failure named `name`.
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }
}

/// What a backend supports and what it costs: for routing a restore, and for tests. A rate or a
/// limit the backend does not know is `None`: a measured one is its benchmarks'.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreCaps {
    pub survives: Survives,
    /// The largest segment a put takes.
    pub max_segment_bytes: u64,
    /// Bytes a second a put writes, after its first byte.
    pub write_bytes_per_s: Option<f64>,
    /// Bytes a second a get reads, after its first byte.
    pub read_bytes_per_s: Option<f64>,
    /// The wait before each request's first byte.
    pub first_byte: Option<Duration>,
    /// Requests a second the backend takes; past it, a request fails [`KvStoreError::Busy`].
    pub requests_per_s: Option<u32>,
}

/// A store of segments. Every call refuses a key or prefix that does not [`SegmentKey::check`]
/// (or [`SegmentPrefix::check`]) as [`KvStoreError::Invalid`].
#[async_trait::async_trait]
pub trait KvSegmentStore: Send + Sync + fmt::Debug {
    /// Writes `data`, its parts in order, as segment `key`, create-only: if a segment is there
    /// already, the put is Ok if it holds the same bytes (a retried put) and
    /// [`KvStoreError::Conflict`] if not. The segment is visible only once complete. A segment
    /// larger than [`StoreCaps::max_segment_bytes`] is refused.
    async fn put(&self, key: &SegmentKey, data: &[Bytes]) -> Result<()>;

    /// The segment's bytes, checked against the CRC-32C recorded when it was put where the
    /// backend records one ([`KvStoreError::Integrity`] if they differ).
    async fn get(&self, key: &SegmentKey) -> Result<Bytes>;

    /// Bytes `range` of the segment, unchecked: a range's sum is its caller's to check. A range
    /// that ends past the segment's end is refused.
    async fn get_range(&self, key: &SegmentKey, range: Range<u64>) -> Result<Bytes>;

    /// The segment's size and CRC-32C, or `None` if there is no segment `key`.
    async fn head(&self, key: &SegmentKey) -> Result<Option<SegmentMeta>>;

    /// Every segment under `prefix`, in key order.
    async fn list(&self, prefix: &SegmentPrefix) -> Result<Vec<SegmentMeta>>;

    /// Deletes every segment under `prefix`; returns the bytes freed.
    async fn delete(&self, prefix: &SegmentPrefix) -> Result<u64>;

    fn caps(&self) -> StoreCaps;
}

/// Refuses `range` of a segment of `len` bytes unless it lies within it.
pub(crate) fn check_range(key: &SegmentKey, range: &Range<u64>, len: u64) -> Result<()> {
    if range.start <= range.end && range.end <= len {
        return Ok(());
    }
    Err(KvStoreError::Invalid(format!(
        "range {range:?} of segment {key} of {len} bytes"
    )))
}

/// The contract every backend keeps, run against each by its tests.
#[cfg(test)]
pub(crate) mod contract {
    use super::*;

    pub(crate) fn key(seq: u64) -> SegmentKey {
        SegmentKey {
            run: "run-1".into(),
            weight_version: 7,
            kv_spec: "a1b2c3".into(),
            engine: "engine-0".into(),
            host: 1,
            stream: Stream::Blocks,
            seq,
        }
    }

    fn bytes(n: usize, seed: u8) -> Bytes {
        Bytes::from(
            (0..n)
                .map(|i| (i as u8).wrapping_mul(31) ^ seed)
                .collect::<Vec<_>>(),
        )
    }

    /// A create-only put refuses other bytes under an existing key and takes the same bytes
    /// again; the segment read back whole is its parts in order.
    pub(crate) async fn create_only_put(store: &dyn KvSegmentStore) {
        let (a, b) = (bytes(1000, 1), bytes(24, 2));
        store.put(&key(0), &[a.clone(), b.clone()]).await.unwrap();
        let whole = Bytes::from([a.as_ref(), b.as_ref()].concat());
        assert_eq!(store.get(&key(0)).await.unwrap(), whole);
        // The same bytes again, cut into other parts: a retried put.
        store
            .put(&key(0), std::slice::from_ref(&whole))
            .await
            .unwrap();
        let other = bytes(1024, 3);
        let err = store
            .put(&key(0), std::slice::from_ref(&other))
            .await
            .unwrap_err();
        assert!(matches!(err, KvStoreError::Conflict(_)), "{err}");
        // A longer segment is other bytes too.
        let longer = Bytes::from([whole.as_ref(), b"x"].concat());
        let err = store.put(&key(0), &[longer]).await.unwrap_err();
        assert!(matches!(err, KvStoreError::Conflict(_)), "{err}");
        assert_eq!(store.get(&key(0)).await.unwrap(), whole);
        let meta = store.head(&key(0)).await.unwrap().unwrap();
        assert_eq!((meta.key, meta.bytes), (key(0), 1024));
        if let Some(crc) = meta.crc32c {
            assert_eq!(crc, crc32c::crc32c(&whole));
        }
        // An empty segment is a segment.
        store.put(&key(1), &[]).await.unwrap();
        assert_eq!(store.get(&key(1)).await.unwrap(), Bytes::new());
        assert_eq!(store.head(&key(1)).await.unwrap().unwrap().bytes, 0);
    }

    /// Ranged gets return exactly their bytes; a range past the end, or of no segment, fails.
    pub(crate) async fn ranged_get(store: &dyn KvSegmentStore) {
        let data = bytes(5000, 4);
        store
            .put(&key(0), std::slice::from_ref(&data))
            .await
            .unwrap();
        for r in [0..5000, 0..1, 17..4099, 4999..5000, 2500..2500, 5000..5000] {
            let got = store.get_range(&key(0), r.clone()).await.unwrap();
            assert_eq!(got, data.slice(r.start as usize..r.end as usize), "{r:?}");
        }
        for r in [4000..5001, 5001..5002, 6000..7000] {
            let err = store.get_range(&key(0), r.clone()).await.unwrap_err();
            assert!(matches!(err, KvStoreError::Invalid(_)), "{r:?}: {err}");
        }
        let err = store.get_range(&key(9), 0..1).await.unwrap_err();
        assert!(matches!(err, KvStoreError::NotFound(_)), "{err}");
        let err = store.get(&key(9)).await.unwrap_err();
        assert!(matches!(err, KvStoreError::NotFound(_)), "{err}");
        assert_eq!(store.head(&key(9)).await.unwrap(), None);
    }

    /// The keys written under each field's prefixes, of other runs, versions, engines, hosts and
    /// streams beside them.
    fn spread() -> Vec<SegmentKey> {
        let mut keys = vec![];
        for (run, version, engine, host, stream, seq) in [
            ("run-1", 7, "engine-0", 0, Stream::Blocks, 0),
            ("run-1", 7, "engine-0", 0, Stream::Blocks, 1),
            ("run-1", 7, "engine-0", 0, Stream::State, 0),
            ("run-1", 7, "engine-0", 1, Stream::Blocks, 0),
            ("run-1", 7, "engine-1", 0, Stream::Blocks, 0),
            ("run-1", 8, "engine-0", 0, Stream::Blocks, 0),
            ("run-2", 7, "engine-0", 0, Stream::Blocks, 0),
        ] {
            keys.push(SegmentKey {
                run: run.into(),
                weight_version: version,
                kv_spec: "a1b2c3".into(),
                engine: engine.into(),
                host,
                stream,
                seq,
            });
        }
        keys
    }

    /// A list gives the segments under a prefix, in key order, with their sizes.
    pub(crate) async fn list(store: &dyn KvSegmentStore) {
        let keys = spread();
        for (i, k) in keys.iter().enumerate() {
            store.put(k, &[bytes(10 + i, 5)]).await.unwrap();
        }
        let ks = &keys;
        let listed = |prefix: SegmentPrefix| async move {
            let metas = store.list(&prefix).await.unwrap();
            for m in &metas {
                let i = ks.iter().position(|k| *k == m.key).unwrap();
                assert_eq!(m.bytes, 10 + i as u64, "{m:?}");
            }
            metas.into_iter().map(|m| m.key).collect::<Vec<_>>()
        };
        let under = |prefix: &SegmentPrefix| {
            let mut ks: Vec<_> = keys.iter().filter(|k| prefix.matches(k)).cloned().collect();
            ks.sort();
            ks
        };
        let run = SegmentPrefix::run("run-1");
        let version = SegmentPrefix {
            weight_version: Some(7),
            ..run.clone()
        };
        let engine = SegmentPrefix {
            kv_spec: Some("a1b2c3".into()),
            engine: Some("engine-0".into()),
            ..version.clone()
        };
        let host = SegmentPrefix {
            host: Some(0),
            ..engine.clone()
        };
        let stream = SegmentPrefix {
            stream: Some(Stream::Blocks),
            ..host.clone()
        };
        for (prefix, n) in [(run, 6), (version, 5), (engine, 4), (host, 3), (stream, 2)] {
            let got = listed(prefix.clone()).await;
            assert_eq!(got.len(), n, "{prefix:?}");
            assert_eq!(got, under(&prefix), "{prefix:?}");
        }
        let one = SegmentPrefix::from(&keys[1]);
        assert_eq!(listed(one).await, [keys[1].clone()]);
        assert!(listed(SegmentPrefix::run("run-3")).await.is_empty());
        // A prefix that skips a field is refused.
        let gap = SegmentPrefix {
            engine: Some("engine-0".into()),
            ..SegmentPrefix::run("run-1")
        };
        let err = store.list(&gap).await.unwrap_err();
        assert!(matches!(err, KvStoreError::Invalid(_)), "{err}");
    }

    /// A delete removes every segment under its prefix and nothing else, returning their bytes.
    pub(crate) async fn delete(store: &dyn KvSegmentStore) {
        let keys = spread();
        for (i, k) in keys.iter().enumerate() {
            store.put(k, &[bytes(10 + i, 6)]).await.unwrap();
        }
        // One segment: keys[1], of 11 bytes.
        assert_eq!(store.delete(&(&keys[1]).into()).await.unwrap(), 11);
        assert_eq!(store.head(&keys[1]).await.unwrap(), None);
        // Again: nothing left to free.
        assert_eq!(store.delete(&(&keys[1]).into()).await.unwrap(), 0);
        // A version: keys 0, 2, 3 and 4 remain of run-1 version 7.
        let version = SegmentPrefix {
            weight_version: Some(7),
            ..SegmentPrefix::run("run-1")
        };
        assert_eq!(store.delete(&version).await.unwrap(), 10 + 12 + 13 + 14);
        assert!(store.list(&version).await.unwrap().is_empty());
        let left: Vec<_> = (store.list(&SegmentPrefix::run("run-1")).await.unwrap())
            .into_iter()
            .map(|m| m.key)
            .collect();
        assert_eq!(left, [keys[5].clone()]);
        assert!(store.head(&keys[6]).await.unwrap().is_some());
        // A deleted key takes a put of other bytes.
        store.put(&keys[1], &[bytes(3, 7)]).await.unwrap();
        assert_eq!(store.get(&keys[1]).await.unwrap(), bytes(3, 7));
    }

    /// Keys and prefixes whose names a key cannot hold are refused by every call.
    pub(crate) async fn invalid_keys(store: &dyn KvSegmentStore) {
        let long = "x".repeat(MAX_NAME_BYTES + 1);
        for bad in ["", "a/b", "a b", "ünï", long.as_str()] {
            let k = SegmentKey {
                engine: bad.into(),
                ..key(0)
            };
            let invalid = |r: Result<()>| matches!(r, Err(KvStoreError::Invalid(_)));
            assert!(invalid(store.put(&k, &[]).await), "{bad:?}");
            assert!(invalid(store.get(&k).await.map(drop)), "{bad:?}");
            assert!(
                invalid(store.get_range(&k, 0..0).await.map(drop)),
                "{bad:?}"
            );
            assert!(invalid(store.head(&k).await.map(drop)), "{bad:?}");
            assert!(invalid(store.list(&(&k).into()).await.map(drop)), "{bad:?}");
            assert!(
                invalid(store.delete(&(&k).into()).await.map(drop)),
                "{bad:?}"
            );
        }
    }

    /// Runs every contract check, each on a store of its own from `store()`.
    pub(crate) async fn all<S: KvSegmentStore>(store: impl Fn() -> S) {
        create_only_put(&store()).await;
        ranged_get(&store()).await;
        list(&store()).await;
        delete(&store()).await;
        invalid_keys(&store()).await;
    }
}
