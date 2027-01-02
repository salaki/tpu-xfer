//! The idle streams of clients and servers are closed once they have been idle for longer than
//! they have been used again after, and a stream closed so is replaced as one the peer closed.

use super::retry_tests::{arm, bytes, lent, pulled, until};
use super::*;

/// A time long enough past now for every idle stream to have outlived its limit.
fn much_later() -> Instant {
    Instant::now() + IDLE_MAX + Duration::from_secs(1)
}

#[test]
fn a_streams_idle_limit_is_four_times_the_gaps_it_was_used_again_at_between_two_bounds() {
    let gaps = Reuse::default();
    assert_eq!(gaps.limit(), IDLE_MIN);
    gaps.observe(Duration::from_secs(5));
    assert_eq!(gaps.limit(), Duration::from_secs(20));
    for _ in 0..40 {
        gaps.observe(Duration::from_secs(1000));
    }
    assert_eq!(gaps.limit(), IDLE_MAX);
    let quick = Reuse::default();
    quick.observe(Duration::from_millis(1));
    assert_eq!(quick.limit(), IDLE_MIN);
}

#[test]
fn a_host_with_no_accelerator_takes_a_stream_a_queue_of_its_nic_from_two_to_four() {
    let nic = |kind, gbps: u64, queues| Nic {
        kind,
        speed_mbps: Some(gbps * 1000),
        rx_queues: queues,
        tx_queues: queues,
        ..Nic::default()
    };
    use NicKind::{Physical, Veth};
    for (nics, want) in [
        (vec![nic(Veth, 10, 1)], 2),
        (vec![nic(Veth, 10, 3)], 3),
        (vec![nic(Veth, 10, 64)], 4),
        (vec![nic(Physical, 200, 16), nic(Physical, 200, 16)], 4),
        (Vec::new(), 2),
    ] {
        assert_eq!(default_streams(&nics, 0), want, "{nics:?}");
        // A host with a TPU takes the streams that fill a link from one peer.
        assert_eq!(default_streams(&nics, 4), streams_for(&nics), "{nics:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_idle_streams_of_many_clients_are_closed_at_both_ends_and_a_closed_one_is_replaced() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let addr = server.addr.to_string();
    let (clients, streams) = (48u64, 4);
    // One stripe a pull: two stripes of a pull share a stream when the first gives it back before
    // the second takes one, which leaves a stream kept from the round before untaken.
    let n = MIN_STRIPE_BYTES;
    let pull_all = |round: u64| {
        let pulls = (0..clients).map(|k| {
            let uuid = round * clients + k + 1;
            let token = arm(&server, uuid, lent(bytes(n, uuid)));
            (uuid, token)
        });
        pulls.collect::<Vec<_>>()
    };
    let clients: Vec<ChunkClient> = (0..clients).map(|_| ChunkClient::new(streams)).collect();
    for round in 0..2 {
        let arms = pull_all(round);
        let pulls = clients.iter().zip(arms).map(|(client, (uuid, token))| {
            let (client, addr) = (client.clone(), addr.clone());
            tokio::spawn(async move {
                let (got, r) = pulled(&client, &addr, uuid, token, n, after(60.0), true).await;
                assert!(got == bytes(n, uuid));
                r.unwrap();
            })
        });
        for pull in futures::future::join_all(pulls).await {
            pull.unwrap();
        }
        // Each client holds a stream for its wait and one for its stripe, at the server too,
        // however many clients there are.
        let held = 2 * clients.len();
        assert_eq!(server.open_streams(), held, "round {round}");
        if round == 0 {
            // The server closes the streams that have been idle for longer than its clients
            // have used them again after; each client's next pull replaces the ones it kept.
            until("the streams closed", || {
                server.arms.reap(much_later());
                server.open_streams() == 0
            })
            .await;
        }
    }
    assert!(clients.iter().all(|c| c.retries() == 0));
    // The clients close what they hold, and forget the server, once the streams have been idle
    // for as long.
    for client in &clients {
        assert_eq!(reap_peers(&client.peers, much_later()), 2);
        assert!(client.peers.lock().unwrap().is_empty());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stream_waiting_for_an_arm_or_serving_a_stripe_is_not_closed() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let addr = server.addr.to_string();
    let client = ChunkClient::new(1);
    let token: Token = [7; 16];
    let waiting = {
        let (client, addr) = (client.clone(), addr.clone());
        tokio::spawn(async move { client.armed(&addr, 1, token).await })
    };
    until("the wait is made", || server.open_streams() == 1).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(server.arms.reap(much_later()), 0);
    assert_eq!(reap_peers(&client.peers, much_later()), 0);
    server.arm(1, token, lent(vec![1; 10]), after(60.0));
    waiting.await.unwrap().unwrap();
    // Once it has been answered the stream is idle, and is closed.
    assert_eq!(reap_peers(&client.peers, much_later()), 1);
}
