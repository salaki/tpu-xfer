//! Segments in this process's memory.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Mutex;

use bytes::Bytes;

use super::{
    check_range, KvSegmentStore, KvStoreError, Result, SegmentKey, SegmentMeta, SegmentPrefix,
    StoreCaps, Survives,
};

/// A stored segment: its bytes, and their CRC-32C when it was put.
#[derive(Debug, Clone)]
struct Stored {
    bytes: Bytes,
    crc32c: u32,
}

/// Segments in this process's memory, each a copy of the bytes put: a put's parts may be lent
/// memory ([`crate::Region::lend`]) that its owner writes again once the put returns.
#[derive(Debug, Default)]
pub struct LocalSegments {
    segments: Mutex<BTreeMap<SegmentKey, Stored>>,
}

impl LocalSegments {
    pub fn new() -> Self {
        Self::default()
    }

    /// Changes one byte of the stored segment `key`, not its recorded CRC-32C, as memory that
    /// rots. The segment exists and is not empty.
    pub(crate) fn corrupt(&self, key: &SegmentKey) {
        let mut segments = self.segments.lock().unwrap();
        let stored = segments.get_mut(key).expect("a corrupted segment exists");
        let mut bytes = stored.bytes.to_vec();
        assert!(!bytes.is_empty(), "a corrupted segment has a byte");
        bytes[0] ^= 1;
        stored.bytes = bytes.into();
    }

    fn stored(&self, key: &SegmentKey) -> Result<Stored> {
        key.check()?;
        let segments = self.segments.lock().unwrap();
        let stored = segments.get(key).cloned();
        stored.ok_or_else(|| KvStoreError::NotFound(key.to_string()))
    }
}

#[async_trait::async_trait]
impl KvSegmentStore for LocalSegments {
    async fn put(&self, key: &SegmentKey, data: &[Bytes]) -> Result<()> {
        key.check()?;
        let bytes: Bytes = data.concat().into();
        let crc32c = crate::sums::crc32c(&bytes);
        let mut segments = self.segments.lock().unwrap();
        match segments.get(key) {
            Some(s) if s.bytes == bytes => Ok(()),
            Some(_) => Err(KvStoreError::Conflict(key.to_string())),
            None => {
                segments.insert(key.clone(), Stored { bytes, crc32c });
                Ok(())
            }
        }
    }

    async fn get(&self, key: &SegmentKey) -> Result<Bytes> {
        let stored = self.stored(key)?;
        let got = crate::sums::crc32c(&stored.bytes);
        if got != stored.crc32c {
            return Err(KvStoreError::Integrity {
                key: key.to_string(),
                expected: stored.crc32c,
                got,
            });
        }
        Ok(stored.bytes)
    }

    async fn get_range(&self, key: &SegmentKey, range: Range<u64>) -> Result<Bytes> {
        let stored = self.stored(key)?;
        check_range(key, &range, stored.bytes.len() as u64)?;
        Ok(stored.bytes.slice(range.start as usize..range.end as usize))
    }

    async fn head(&self, key: &SegmentKey) -> Result<Option<SegmentMeta>> {
        match self.stored(key) {
            Ok(s) => Ok(Some(SegmentMeta {
                key: key.clone(),
                bytes: s.bytes.len() as u64,
                crc32c: Some(s.crc32c),
            })),
            Err(KvStoreError::NotFound(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    async fn list(&self, prefix: &SegmentPrefix) -> Result<Vec<SegmentMeta>> {
        prefix.check()?;
        let segments = self.segments.lock().unwrap();
        let under = segments.iter().filter(|(k, _)| prefix.matches(k));
        Ok(under
            .map(|(k, s)| SegmentMeta {
                key: k.clone(),
                bytes: s.bytes.len() as u64,
                crc32c: Some(s.crc32c),
            })
            .collect())
    }

    async fn delete(&self, prefix: &SegmentPrefix) -> Result<u64> {
        prefix.check()?;
        let mut segments = self.segments.lock().unwrap();
        let mut freed = 0;
        segments.retain(|k, s| {
            let under = prefix.matches(k);
            if under {
                freed += s.bytes.len() as u64;
            }
            !under
        });
        Ok(freed)
    }

    fn caps(&self) -> StoreCaps {
        StoreCaps {
            survives: Survives::Process,
            max_segment_bytes: u64::MAX,
            write_bytes_per_s: None,
            read_bytes_per_s: None,
            first_byte: None,
            requests_per_s: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::contract;
    use super::*;

    #[tokio::test]
    async fn local_segments_keep_the_contract() {
        contract::all(LocalSegments::new).await;
    }

    #[tokio::test]
    async fn local_segments_survive_only_the_process_and_take_any_size() {
        let caps = LocalSegments::new().caps();
        assert_eq!(caps.survives, Survives::Process);
        assert_eq!(caps.max_segment_bytes, u64::MAX);
        assert_eq!(caps.requests_per_s, None);
    }
}
