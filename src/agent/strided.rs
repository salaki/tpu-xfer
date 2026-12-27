//! Descriptors of blocks at a fixed stride: what a [`Desc`] of more than one block is, and the
//! sizes of a list of them.

use super::{Desc, DescList, Result};
use crate::Error;

impl Desc {
    /// The bytes of the descriptor's blocks.
    pub fn nbytes(&self) -> u64 {
        self.count.saturating_mul(self.len)
    }

    /// The plain descriptor of each block, in order. The blocks of an entry that no request takes
    /// (one `check_shape` refuses) are meaningless: their offsets wrap rather than panic.
    pub fn blocks(&self) -> impl Iterator<Item = Desc> + '_ {
        (0..self.count).map(move |i| Desc {
            offset: self.offset.wrapping_add(i.wrapping_mul(self.stride)),
            count: 1,
            stride: 0,
            ..*self
        })
    }

    /// `Invalid` unless the descriptor names blocks inside a region of `region_bytes`, in constant
    /// time: at least one block; of a strided entry (several blocks), blocks of bytes that do not
    /// overlap and have no sum of their own; and the last block ends within the region.
    pub(crate) fn check_shape(&self, region_bytes: u64) -> Result<()> {
        let Desc {
            region,
            offset,
            len,
            sum,
            count,
            stride,
        } = *self;
        if count == 0 {
            return Err(Error::Invalid(format!(
                "a descriptor of no blocks, in region {}",
                region.0
            )));
        }
        if count > 1 {
            if sum.is_some() {
                return Err(Error::Invalid(format!(
                    "a strided descriptor of region {} has no sum: its blocks' sums go on plain \
                     descriptors",
                    region.0
                )));
            }
            if len == 0 {
                return Err(Error::Invalid(format!(
                    "{count} blocks of no bytes, in region {}",
                    region.0
                )));
            }
            if stride < len {
                return Err(Error::Invalid(format!(
                    "{count} blocks of {len} bytes at a stride of {stride} overlap, in region {}",
                    region.0
                )));
            }
        }
        // A plain descriptor's stride is not read.
        let last = if count > 1 {
            (count - 1).checked_mul(stride)
        } else {
            Some(0)
        };
        let end = last.and_then(|l| offset.checked_add(l)?.checked_add(len));
        if end.is_none_or(|end| end > region_bytes) {
            let strided = if count > 1 {
                format!(" ({count} blocks at a stride of {stride})")
            } else {
                String::new()
            };
            return Err(Error::Invalid(format!(
                "{offset}+{len} is outside region {} of {region_bytes} bytes{strided}",
                region.0
            )));
        }
        Ok(())
    }
}

impl DescList {
    /// The bytes of every block of the list.
    pub fn nbytes(&self) -> u64 {
        self.0.iter().map(Desc::nbytes).sum()
    }

    /// The blocks of the list: its entries' counts, summed. A descriptor of a grant made from the
    /// list, and one in a report or a refusal, is named by its place among them.
    pub fn nblocks(&self) -> usize {
        self.0.iter().map(|d| d.count as usize).sum()
    }
}
