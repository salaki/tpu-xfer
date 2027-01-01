//! The public signatures that the lanes of the distributed primitives build against: each line
//! fails to compile if its signature changes.

use tpu_xfer::dist::exchange::Exchange;
use tpu_xfer::{DescList, Error, Grant, Peer};

#[test]
fn a_pull_names_the_peer_that_gave_the_grant() {
    let _: fn(&Exchange, usize, Peer, Grant, DescList) -> Result<(), Error> = Exchange::pull;
}
