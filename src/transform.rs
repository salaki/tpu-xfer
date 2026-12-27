//! The transform stage of a request: a CPU function applied to each source descriptor's bytes
//! once they have landed, whose output is the destination descriptor's bytes, so that a caller
//! who stores data compressed, or in another type than it uses, needs no copy loop of its own.
//!
//! A request with a transform ([`crate::ReqOpts::transform`]) pairs the descriptors of its source
//! and destination by index: source descriptor `i`, whole, is the input of the transform, and
//! destination descriptor `i`, of the length the caller gives it, is its output. The two differ in
//! length by as much as the transform changes it. The source is an object, a file, a peer's
//! memory or host memory; the destination is host memory, or device memory through a ring of
//! pinned memory ([`crate::Agent`]).
//!
//! Each pair is one chunk. Its source bytes land in a slot of a pinned ring (none, where they are
//! host memory already), a worker thread of the node of the destination applies the transform
//! from the slot to the destination (or, toward device memory, to a slot of the device's ring,
//! which moves on to the device), and the slot goes back. A request's pairs are transformed on as
//! many worker threads as the agent has ([`crate::AgentConfig::threads_per_node`]), at most as
//! many as the ring has slots. A source descriptor with a CRC-32C is checked before the
//! transform, and a destination descriptor with a sum is checked after it.

use std::fmt::Debug;

/// What a transform fails with.
pub type TransformError = Box<dyn std::error::Error + Send + Sync>;

/// A transform of the bytes of a request's source descriptors into its destination descriptors.
pub trait Transform: Debug + Send + Sync {
    /// Writes into `output` what `input` is transformed to, every byte of it: `input` is source
    /// descriptor `index` and `output` is destination descriptor `index`, whose length the
    /// request's caller chose. An error, or a panic, fails the request with an error that names
    /// `index`.
    ///
    /// Called on the agent's worker threads, many at once, for the pairs of a request, which it
    /// has to treat alike or tell apart by `index`; it keeps whatever it counts in its own
    /// atomics. It runs to its end once started, so it should take about as long as a chunk
    /// takes to read.
    fn apply(&self, index: usize, input: &[u8], output: &mut [u8]) -> Result<(), TransformError>;
}

/// Decodes a source descriptor holding one zstd frame into a destination descriptor of exactly
/// the decoded length.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Zstd;

impl Transform for Zstd {
    fn apply(&self, _index: usize, input: &[u8], output: &mut [u8]) -> Result<(), TransformError> {
        let wanted = output.len();
        let decoded = zstd::bulk::decompress_to_buffer(input, output)?;
        if decoded != wanted {
            return Err(format!(
                "the frame decodes to {decoded} bytes, but the destination descriptor holds {wanted}"
            )
            .into());
        }
        Ok(())
    }
}
