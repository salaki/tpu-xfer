//! A data-movement library for TPU hosts: an [`Agent`] per process moves bytes between registered
//! memory regions, its own and its peers', through [`backend`]s picked per pair of memories.
//! Beside it: host to host over TCP ([`tcp`]); objects of GCS, local directories and gRPC
//! key-value servers, with GCS's throttled requests retried (`object`, features `gcs` and `grpc`);
//! the route cost model ([`route`]); the per-host chunk scheduler ([`sched`]); integrity sums
//! ([`sums`]); pools of host memory cut into
//! pieces for DMA ([`pool`]); stores of KV segments ([`segments`]); and the distributed primitives,
//! broadcast, scatter and many-to-many ([`dist`]). With feature `python`, the
//! extension of the `tpu_xfer` Python package.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

mod agent;
pub mod backend;
mod disk;
pub mod dist;
mod memcpy;
#[cfg(feature = "gcs")]
pub mod object;
pub mod pool;
#[cfg(feature = "python")]
mod python;
pub mod route;
pub mod sched;
pub mod segments;
pub mod sums;
pub mod tcp;
pub mod topology;
pub mod transform;
mod workers;

pub use memcpy::PartTimes;

pub use agent::{
    copies_armed, copies_in_flight, Agent, AgentConfig, CopiesState, CopiesWatch, Corrupt, Desc,
    DescList, ExposeOpts, FileMode, Grant, HopReport, HostKind, LandedSum, LocalAddr, NicBytes,
    NicStats, Notif, Notifications, Peer, Posted, Region, RegionId, Report, Req, ReqOpts, Side,
    SourceReport, Stats, Status, Sum, Verify, COPIES_IN_FLIGHT, COPIES_IN_FLIGHT_BYTES,
};

/// The version of the wire between agents: of an agent's metadata, its grants, its control
/// connections and its tcp chunk streams. Agents of two versions refuse each other. Of version 2,
/// a chunk server answers each stream's hello with its data address on each NIC, at each of which
/// it accepts streams. Of version 3, a chunk server answers a subscription to the arms of a list
/// of uuids with a frame of rows as they are armed, and serves a warm-up arm, whose token its
/// agent's metadata carries.
pub const WIRE_VERSION: u32 = 3;

/// Refuses `theirs`, the wire version of `peer` (its name or address), unless it is
/// [`WIRE_VERSION`].
pub(crate) fn check_wire(theirs: u32, peer: &str) -> Result<(), Error> {
    if theirs == WIRE_VERSION {
        return Ok(());
    }
    Err(Error::Wire {
        ours: WIRE_VERSION,
        theirs,
        peer: peer.to_string(),
    })
}

/// What a call of the library refuses or fails with.
#[non_exhaustive]
#[derive(Debug, Clone, thiserror::Error)]
pub enum Error {
    /// A call the library refuses as made: a descriptor outside its region, an unknown region,
    /// a size it cannot serve, a pair no backend moves.
    #[error("{0}")]
    Invalid(String),
    /// A post refused: the agent has as many requests posted as it admits, or the request has a
    /// post in flight.
    #[error("{0}")]
    Busy(String),
    /// The peer refused the grant: unknown, consumed, expired, revoked or under another token.
    #[error("the grant was refused: unknown, consumed, expired or revoked")]
    Revoked,
    #[error("the request passed its deadline")]
    Deadline,
    #[error("the request was cancelled")]
    Cancelled,
    /// Descriptor `desc` landed with a sum other than its expected one: its index in the list
    /// that carried that sum, the destination's or else the source's.
    #[error("descriptor {desc} landed with {got:?}, expected {expected:?}")]
    Integrity {
        desc: usize,
        expected: Sum,
        got: Sum,
    },
    /// The transform of a request ([`transform::Transform`]) failed on descriptor `desc`, the
    /// index of the source and destination descriptors it was applied to.
    #[error("descriptor {desc}: the transform failed: {msg}")]
    Transform { desc: usize, msg: String },
    #[error("{0}")]
    Io(Arc<std::io::Error>),
    #[error("the peer failed: {0}")]
    PeerFailed(String),
    #[error("backend {name}: {msg}")]
    Backend { name: String, msg: String },
    /// A peer's metadata, grant, control connection or chunk stream of another wire version
    /// than this library's, [`WIRE_VERSION`]: theirs is 0 of one that carries no version. `peer`
    /// is the peer's name, of metadata or a grant, or else its address.
    #[error("wire version mismatch with {peer}: ours {ours}, theirs {theirs}")]
    Wire {
        ours: u32,
        theirs: u32,
        peer: String,
    },
}

impl Error {
    /// The error's kind as a stable snake_case string.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Invalid(_) => "invalid",
            Self::Busy(_) => "busy",
            Self::Revoked => "revoked",
            Self::Deadline => "deadline",
            Self::Cancelled => "cancelled",
            Self::Integrity { .. } => "integrity",
            Self::Transform { .. } => "transform",
            Self::Io(_) => "io",
            Self::PeerFailed(_) => "peer_failed",
            Self::Backend { .. } => "backend",
            Self::Wire { .. } => "wire",
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(Arc::new(e))
    }
}

/// A transfer's class: a lower value is served first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    Foreground = 0,
    Predicted = 1,
    Weights = 2,
    Background = 3,
}

impl Priority {
    pub const ALL: [Self; 4] = [
        Self::Foreground,
        Self::Predicted,
        Self::Weights,
        Self::Background,
    ];

    /// The class's snake_case name, as serde and `/metrics` spell it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Foreground => "foreground",
            Self::Predicted => "predicted",
            Self::Weights => "weights",
            Self::Background => "background",
        }
    }
}
