//! Reads over tcp of pending grants armed in an order of the lender's own: the streams such a read
//! holds, that it ends when the lender's ring has fewer slots than the grant has descriptors, and
//! its window on the bytes in flight; and the warm-up of an agent's streams to a peer.

use super::tests::{bytes_of, listening, pattern, peer_of, pending, wait_streams, write_at, T};
use super::*;

/// The streams a read of a pending grant of `n` descriptors holds at once, over tcp, when the
/// lender arms the descriptors one at a time, the last first.
async fn streams_held_by_a_read_armed_in_reverse(n: usize) -> usize {
    const K: usize = 64;
    let (src, dst) = (listening("src"), listening("dst"));
    let want = pattern(n * K, 60);
    let from = src.register_vec(vec![0; n * K]);
    let descs = (0..n).map(|d| from.desc((d * K) as u64, K as u64));
    let grant = src.expose(&DescList(descs.collect()), pending(T)).unwrap();
    let peer = peer_of(&dst, &src, true);
    let into = dst.register_vec(vec![0; n * K]);
    let read = Side::Remote(peer.clone(), grant.clone());
    let posted = dst
        .request(read, Side::Local(into.descs()), ReqOpts::new(T))
        .unwrap()
        .post()
        .unwrap();
    // The read is waiting for every arm before the first is made.
    tokio::time::sleep(Duration::from_millis(300)).await;
    for d in (0..n).rev() {
        write_at(&from, (d * K) as u64, &want[d * K..(d + 1) * K]);
        src.landed(&grant, &[d]).unwrap();
    }
    posted.done().await.unwrap();
    assert!(bytes_of(&into) == want);
    wait_streams(&dst, &peer)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_streams_a_read_holds_do_not_grow_with_its_descriptors() {
    // 8 times the descriptors must not hold more than twice the streams: a stream for each
    // pending descriptor holds 8 times. One stream the read waits on is all it needs.
    let (n, held) = (32, streams_held_by_a_read_armed_in_reverse(32).await);
    let more = streams_held_by_a_read_armed_in_reverse(8 * n).await;
    assert!(
        more <= 2 * held.max(1) && more <= 2,
        "{held} at {n}, {more} at {}",
        8 * n
    );
}

/// A read over tcp, into an agent whose window is `window`, of a pending grant of `n`
/// descriptors of `k` bytes, which the lender arms last first with `slots` arms live at most: a
/// slot of its ring is free once the arm it held is consumed.
async fn read_of_a_grant_armed_in_reverse_by_a_ring(
    window: Option<u64>,
    n: usize,
    k: usize,
    slots: usize,
) {
    let cfg = AgentConfig {
        listen: Some("127.0.0.1:0".into()),
        tcp_window_bytes: window,
        ..AgentConfig::default()
    };
    let (src, dst) = (listening("src"), Agent::new("dst", cfg).unwrap());
    let want = pattern(n * k, 61);
    let from = src.register_vec(vec![0; n * k]);
    let descs = (0..n).map(|d| from.desc((d * k) as u64, k as u64));
    let grant = src.expose(&DescList(descs.collect()), pending(T)).unwrap();
    let peer = peer_of(&dst, &src, true);
    let into = dst.register_vec(vec![0; n * k]);
    let read = Side::Remote(peer.clone(), grant.clone());
    let posted = dst
        .request(read, Side::Local(into.descs()), ReqOpts::new(T))
        .unwrap()
        .post()
        .unwrap();
    let ring = src.0.data.as_ref().unwrap();
    for d in (0..n).rev() {
        let deadline = Instant::now() + T;
        while ring.armed() >= slots {
            let status = posted.status();
            assert!(Instant::now() < deadline, "no arm was consumed: {status:?}");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        write_at(&from, (d * k) as u64, &want[d * k..(d + 1) * k]);
        src.landed(&grant, &[d]).unwrap();
    }
    posted.done().await.unwrap();
    assert!(bytes_of(&into) == want);
    if let Some(window) = window {
        let peak = dst.0.client.window_peak(peer.data.as_deref().unwrap());
        assert!(peak <= window, "{peak} bytes in flight, window {window}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_read_ends_when_the_lender_arms_in_reverse_with_fewer_slots_than_descriptors() {
    read_of_a_grant_armed_in_reverse_by_a_ring(None, 64, 4096, 4).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_windowed_read_ends_when_the_lender_arms_in_reverse_with_a_ring_smaller_than_the_window()
{
    // A window of four descriptors, a ring of two slots.
    read_of_a_grant_armed_in_reverse_by_a_ring(Some((4 * 64) << 10), 32, 64 << 10, 2).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_window_holds_a_reads_bytes_in_flight_and_a_longer_descriptor_is_read_in_parts() {
    const K: usize = 256 << 10;
    let window = 2 * K as u64;
    let cfg = AgentConfig {
        listen: Some("127.0.0.1:0".into()),
        tcp_window_bytes: Some(window),
        ..AgentConfig::default()
    };
    let (src, dst) = (listening("src"), Agent::new("dst", cfg).unwrap());
    // Twelve descriptors of a window's half, then one of one and a half windows.
    let lens: Vec<usize> = [vec![K; 12], vec![3 * K]].concat();
    let want = pattern(lens.iter().sum(), 62);
    let from = src.register_vec(want.clone());
    let mut at = 0;
    let descs = lens.iter().map(|&n| {
        at += n;
        from.desc((at - n) as u64, n as u64)
    });
    let grant = src
        .expose(&DescList(descs.collect()), ExposeOpts::read(T))
        .unwrap();
    let peer = peer_of(&dst, &src, true);
    let into = dst.register_vec(vec![0; want.len()]);
    let read = Side::Remote(peer.clone(), grant);
    let posted = dst.request(read, Side::Local(into.descs()), ReqOpts::new(T));
    posted.unwrap().post().unwrap().done().await.unwrap();
    assert!(bytes_of(&into) == want);
    let peak = dst.0.client.window_peak(peer.data.as_deref().unwrap());
    assert!(peak <= window, "{peak} bytes in flight, window {window}");
    assert!(peak >= K as u64, "{peak}: no descriptor held its bytes");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_agent_refuses_a_window_below_one_kib() {
    let cfg = AgentConfig {
        tcp_window_bytes: Some(1023),
        ..AgentConfig::default()
    };
    let e = Agent::new("dst", cfg).err().expect("refused");
    assert!(matches!(e, Error::Invalid(m) if m.contains("tcp_window_bytes")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_warm_up_carries_traffic_over_the_streams_to_a_peer_of_another_process_and_none_to_this()
{
    let (src, dst) = (listening("src"), listening("dst"));
    let peer = peer_of(&dst, &src, true);
    let each = 1 << 20;
    let warmed = dst.warm_up(&peer, each, 60.0).await.unwrap();
    assert_eq!(warmed.streams, dst.stats().tcp_streams);
    assert_eq!(warmed.bytes, warmed.streams as u64 * each);
    // The bytes are in no count of the stats, nor does a grant of the peer notice them.
    let nics = dst.stats().nics.into_iter().chain(src.stats().nics);
    assert!(nics.map(|n| n.received + n.sent).sum::<u64>() == 0);
    // A peer of this process has no streams to warm.
    let here = peer_of(&dst, &src, false);
    let warmed = dst.warm_up(&here, each, 60.0).await.unwrap();
    assert_eq!(warmed, Warmed::default());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_revoked_pending_grant_ends_a_read_of_copies_waiting_for_its_arms_at_once() {
    let (src, dst) = (listening("src"), listening("dst"));
    let grant = src
        .expose_pending(&[(64, None); 4], ExposeOpts::read(T))
        .unwrap();
    let peer = peer_of(&dst, &src, true);
    let into = dst.register_vec(vec![0; 4 * 64]);
    let to = DescList((0..4).map(|d| into.desc(d * 64, 64)).collect());
    let copies = Side::Copies(vec![vec![(peer, grant.clone())]]);
    let posted = dst
        .request(copies, Side::Local(to), ReqOpts::new(T))
        .unwrap()
        .post()
        .unwrap();
    // The read watches for the first arm, which never comes.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(src.revoke(&grant));
    let ended = tokio::time::timeout(Duration::from_secs(5), posted.done()).await;
    assert!(matches!(ended, Ok(Err(Error::PeerFailed(_)))), "{ended:?}");
}
