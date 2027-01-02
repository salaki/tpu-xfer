//! A client's pulls of arms made in an order of the lender's own, its window on the bytes pulled
//! and not landed, the servers it pulls from at once, and the warm-up of its streams.

use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::sync::oneshot;

use super::*;

fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut rng = fastrand::Rng::with_seed(seed);
    (0..n).map(|_| rng.u8(..)).collect()
}

fn lent(v: Vec<u8>) -> Lent {
    Arc::new(v)
}

fn arm(server: &ChunkServer, uuid: u64, bytes: Lent, deadline: Instant) -> Token {
    let token: Token = std::array::from_fn(|_| fastrand::u8(..));
    server.arm(uuid, token, bytes, deadline);
    token
}

/// What a read of `ready` gives, once it is there.
async fn answered(ready: &mut oneshot::Receiver<push::Ready>) -> Watched {
    let got = tokio::time::timeout(Duration::from_secs(10), ready).await;
    got.expect("answered in time").unwrap().unwrap()
}

/// Whether `ready` has no answer yet, a moment after the arms that were made.
async fn unanswered(ready: &mut oneshot::Receiver<push::Ready>) -> bool {
    let got = tokio::time::timeout(Duration::from_millis(150), ready).await;
    got.is_err()
}

/// Waits until `cond` holds, for at most 10 s.
async fn until(what: &str, cond: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !cond() {
        assert!(Instant::now() < deadline, "{what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subscription_answers_each_uuid_once_as_it_is_armed_refused_or_gone() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let addr = server.addr.to_string();
    let client = ChunkClient::new(2);
    let token = [4u8; 16];
    let (_keep, stop) = watch::channel(false);
    // Uuid 3 twice: each of its places in the list is answered.
    let mut pushed = client.push_arms(&addr, token, &[1, 2, 3, 3, 4]);
    let ready = &mut pushed.ready;
    assert!(unanswered(&mut ready[2]).await);
    let sum = Some(Sum::Device([6, 7]));
    let bytes = lent(vec![1; 10]);
    server.arm_stoppable(3, token, bytes, after(30.0), 1, stop.clone(), sum);
    assert_eq!(answered(&mut ready[2]).await, Watched::Armed(sum));
    assert_eq!(answered(&mut ready[3]).await, Watched::Armed(sum));
    // Those not armed stay unanswered; one armed under another token and one disarmed before it
    // was armed are refused, when they are.
    assert!(unanswered(&mut ready[0]).await && unanswered(&mut ready[1]).await);
    server.arm_uses(2, [5u8; 16], lent(vec![3; 10]), after(30.0), 1);
    assert_eq!(answered(&mut ready[1]).await, Watched::Refused);
    assert!(!server.disarm(1));
    assert_eq!(answered(&mut ready[0]).await, Watched::Refused);
    // The last is armed after the others have been answered.
    server.arm_uses(4, token, lent(vec![2; 10]), after(30.0), 1);
    assert_eq!(answered(&mut ready[4]).await, Watched::Armed(None));
    // Its every uuid answered, the subscription's stream is kept for the next wait, and the
    // server holds nothing of it.
    until("the stream is kept", || client.wait_streams(&addr) == 1).await;
    assert!(server.arms.table.lock().unwrap().subs.is_empty());
    // The arms were not taken.
    assert_eq!(server.armed(), 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subscription_dropped_unanswered_is_forgotten_by_the_server() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let addr = server.addr.to_string();
    let client = ChunkClient::new(2);
    let token = [4u8; 16];
    let mut pushed = client.push_arms(&addr, token, &[10, 11, 12]);
    server.arm_uses(11, token, lent(vec![2; 10]), after(30.0), 1);
    assert_eq!(answered(&mut pushed.ready[1]).await, Watched::Armed(None));
    let waiting = || server.arms.table.lock().unwrap().subs.len();
    assert_eq!(waiting(), 2);
    drop(pushed);
    until("the server forgets the subscription", || waiting() == 0).await;
    // The closed stream is not kept; the client is not left holding one for waits.
    assert_eq!(client.wait_streams(&addr), 0);
}

/// A relay between clients and `server` that counts the bytes each way.
async fn counting_relay(server: SocketAddr) -> (SocketAddr, Arc<AtomicU64>, Arc<AtomicU64>) {
    async fn forward(mut from: OwnedReadHalf, mut to: OwnedWriteHalf, count: Arc<AtomicU64>) {
        let mut buf = vec![0u8; 64 << 10];
        while let Ok(n @ 1..) = from.read(&mut buf).await {
            count.fetch_add(n as u64, Ordering::Relaxed);
            if to.write_all(&buf[..n]).await.is_err() {
                return;
            }
        }
    }
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (up, down) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    let (count_up, count_down) = (up.clone(), down.clone());
    tokio::spawn(async move {
        while let Ok((client, _)) = listener.accept().await {
            let server = TcpStream::connect(server).await.unwrap();
            let (client_read, client_write) = client.into_split();
            let (server_read, server_write) = server.into_split();
            tokio::spawn(forward(client_read, server_write, count_up.clone()));
            tokio::spawn(forward(server_read, client_write, count_down.clone()));
        }
    });
    (addr, up, down)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subscription_to_arms_made_one_at_a_time_costs_bytes_linear_in_the_arms() {
    const N: usize = 400;
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let (relay, up, down) = counting_relay(server.addr).await;
    let relay = relay.to_string();
    let client = ChunkClient::new(2);
    let token = [4u8; 16];
    let uuids: Vec<u64> = (0..N as u64).collect();
    let mut pushed = client.push_arms(&relay, token, &uuids);
    // The last first, each answered before the next is armed: a watch sent again for the arms
    // still pending would send each of them again at each arm.
    for k in (0..N).rev() {
        server.arm_uses(k as u64, token, lent(vec![1; 8]), after(30.0), 1);
        assert_eq!(answered(&mut pushed.ready[k]).await, Watched::Armed(None));
    }
    until("the stream is kept", || client.wait_streams(&relay) == 1).await;
    // A hello and its answer, and the request: 40 bytes and a uuid each. Each answer is a frame
    // of one row: 5 bytes and a row.
    let hello = (HELLO_BYTES + 64) as u64;
    let (up, down) = (up.load(Ordering::Relaxed), down.load(Ordering::Relaxed));
    assert!(up <= hello + (REQUEST_BYTES + 8 * N) as u64, "{up}");
    assert!(down <= hello + (N * (5 + WATCH_ROW_BYTES)) as u64, "{down}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_window_holds_the_bytes_pulled_and_not_landed_to_its_size_and_lands_what_is_longer() {
    const MIB: usize = 1 << 20;
    let server = Arc::new(ChunkServer::start("127.0.0.1:0").await.unwrap());
    let addr = server.addr.to_string();
    let window = 5 * MIB as u64;
    let client = ChunkClient::new(4).with_window(window);
    // Eight arms of 2 MiB pulled at once, two at a time; and one of 9 MiB, in parts of at most
    // the window.
    let mut sizes = vec![2 * MIB; 8];
    sizes.push(9 * MIB);
    let pulls: Vec<_> = (sizes.iter().enumerate())
        .map(|(uuid, &n)| {
            let uuid = uuid as u64;
            let token = arm(&server, uuid, lent(bytes(n, uuid)), after(30.0));
            let (client, addr) = (client.clone(), addr.clone());
            tokio::spawn(async move {
                let (got, r) =
                    (client.pull_into(&addr, uuid, token, vec![0u8; n], after(30.0))).await;
                r.unwrap();
                assert!(got == bytes(n, uuid), "arm {uuid}");
            })
        })
        .collect();
    for p in pulls {
        p.await.unwrap();
    }
    assert_eq!(
        server.armed(),
        0,
        "every arm was consumed, the long one in parts"
    );
    let peak = client.window_peak(&addr);
    assert!(peak <= window, "{peak} bytes in a window of {window}");
    assert!(peak >= 2 * MIB as u64, "{peak}: no pull held its bytes");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_window_below_the_bytes_of_the_arms_ready_does_not_hold_back_an_arm_made_later() {
    const KIB: usize = 1 << 10;
    let server = Arc::new(ChunkServer::start("127.0.0.1:0").await.unwrap());
    let addr = server.addr.to_string();
    let client = ChunkClient::new(2).with_window(64 * KIB as u64);
    let token = [9u8; 16];
    let uuids: Vec<u64> = (0..16).collect();
    let mut pushed = client.push_arms(&addr, token, &uuids);
    let n = 48 * KIB;
    // The arms are made last first, one at a time, with room in the window for one pull at a
    // time: each is pulled once it is made, and gives its bytes back.
    for uuid in (0..16u64).rev() {
        server.arm_uses(uuid, token, lent(bytes(n, uuid)), after(30.0), 1);
        let Watched::Armed(sum) = answered(&mut pushed.ready[uuid as usize]).await else {
            panic!("refused");
        };
        let never = std::future::pending();
        let arming = Arming::Known(sum);
        let pulled = client.pull(
            &addr,
            uuid,
            token,
            0,
            vec![0u8; n],
            after(30.0),
            never,
            arming,
            false,
        );
        let (got, r) = pulled.await;
        r.unwrap();
        assert!(got == bytes(n, uuid));
    }
    assert!(client.window_peak(&addr) <= 64 * KIB as u64);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_warm_up_carries_traffic_over_every_stream_by_the_byte_count_and_leaves_them_idle() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let addr = server.addr.to_string();
    let client = ChunkClient::new(4);
    let each = 3 * WARM_REQUEST_BYTES;
    let warmed = client
        .warm_up(&addr, server.warm_token(), each, 60.0)
        .await
        .unwrap();
    assert_eq!(warmed.streams, 4);
    assert_eq!(warmed.bytes, 4 * each);
    assert!(
        warmed.seconds > 0.0 && warmed.seconds < 60.0,
        "{}",
        warmed.seconds
    );
    // The server counts a piece once its write returns, which can be after the client has read
    // it.
    until("the server counts what the warm-up took", || {
        server.warmed_bytes() >= warmed.bytes
    })
    .await;
    assert_eq!(server.warmed_bytes(), warmed.bytes);
    // The streams are idle, open, and carry no more than they did: the stripes' and the arms'
    // counts are those of a client that has pulled nothing.
    let peer = client.peer(&addr);
    assert_eq!(peer.routes()[0].idle.lock().unwrap().len(), 4);
    assert!(client.received_by_addr().is_empty());
    assert_eq!(server.sent_bytes(), 0);
    let n = 4 * MIN_STRIPE_BYTES;
    let token = arm(&server, 1, lent(bytes(n, 1)), after(30.0));
    let (got, r) = client
        .pull_into(&addr, 1, token, vec![0u8; n], after(30.0))
        .await;
    r.unwrap();
    assert!(got == bytes(n, 1));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_warm_up_ends_at_its_seconds_between_requests_and_takes_a_request_a_stream_at_least() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let addr = server.addr.to_string();
    let client = ChunkClient::new(3);
    let token = server.warm_token();
    // No seconds: each stream takes the one request it starts with.
    let warmed = client.warm_up(&addr, token, u64::MAX, 0.0).await.unwrap();
    assert_eq!(warmed.bytes, 3 * WARM_REQUEST_BYTES);
    // Some seconds, and no byte count that ends it: whole requests, over as many as the time
    // allows, and ended within a few requests of it.
    let warmed = client.warm_up(&addr, token, u64::MAX, 0.3).await.unwrap();
    assert_eq!(warmed.bytes % WARM_REQUEST_BYTES, 0);
    assert!(warmed.bytes >= 3 * WARM_REQUEST_BYTES);
    assert!(
        warmed.seconds >= 0.3 && warmed.seconds < 30.0,
        "{}",
        warmed.seconds
    );
    let taken = 3 * WARM_REQUEST_BYTES + warmed.bytes;
    until("the server counts what the warm-ups took", || {
        server.warmed_bytes() >= taken
    })
    .await;
    assert_eq!(server.warmed_bytes(), taken);
    // No bytes: nothing is asked of the server.
    let warmed = client.warm_up(&addr, token, 0, 60.0).await.unwrap();
    assert_eq!(warmed.bytes, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_warm_up_under_a_wrong_token_is_refused_and_one_under_the_right_takes_no_arm() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let addr = server.addr.to_string();
    let client = ChunkClient::new(2);
    let n = 2 * MIN_STRIPE_BYTES;
    let token = arm(&server, 7, lent(bytes(n, 7)), after(30.0));
    // A grant's token is not the warm-up's; neither is another uuid's.
    let r = client.warm_up(&addr, token, WARM_REQUEST_BYTES, 1.0).await;
    assert!(matches!(r, Err(PullError::Refused)), "{r:?}");
    assert_eq!(server.warmed_bytes(), 0);
    // A request of more than a request's bytes is out of range.
    let mut conn = open(&addr, None).await.unwrap();
    conn.write_all(&HELLO).await.unwrap();
    read_hello_answer(&mut conn, &addr).await.unwrap();
    let warm = server.warm_token();
    let asked = ask(
        &mut conn,
        warm::WARM_UUID,
        &warm,
        warm::WARM_ASK,
        WARM_REQUEST_BYTES + 1,
    );
    assert!(matches!(asked.await, Err(PullError::OutOfRange { .. })));
    client
        .warm_up(&addr, server.warm_token(), WARM_REQUEST_BYTES, 1.0)
        .await
        .unwrap();
    assert_eq!(server.armed(), 1, "the arm is still there");
    let (got, r) = client
        .pull_into(&addr, 7, token, vec![0u8; n], after(30.0))
        .await;
    r.unwrap();
    assert!(got == bytes(n, 7));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_dropped_warm_up_closes_its_streams_and_the_server_sends_no_more() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let addr = server.addr.to_string();
    let client = ChunkClient::new(2);
    let (token, a) = (server.warm_token(), addr.clone());
    let c = client.clone();
    let warming = tokio::spawn(async move { c.warm_up(&a, token, u64::MAX / 2, 3600.0).await });
    until("the warm-up has carried bytes", || {
        server.warmed_bytes() > 0
    })
    .await;
    warming.abort();
    let _ = warming.await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let before = server.warmed_bytes();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(server.warmed_bytes(), before);
    // The streams it held were closed with it, not given back idle.
    assert_eq!(client.peer(&addr).routes()[0].idle.lock().unwrap().len(), 0);
}

/// Pulls at once, by a client that pulls from at most `most` servers at once, 3 arms of 16 MiB
/// from each of `servers` servers: each lands whole. The most servers pulled from at once.
async fn pulled_from_at_once(servers: usize, most: usize) -> usize {
    let client = ChunkClient::new(4);
    client.set_sources(most);
    let n = 16 * MIN_STRIPE_BYTES;
    let mut started = Vec::new();
    let mut arms = Vec::new();
    for s in 0..servers {
        let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
        for k in 0..3 {
            let uuid = (3 * s + k) as u64;
            let token = arm(&server, uuid, lent(bytes(n, uuid)), after(30.0));
            arms.push((server.addr.to_string(), uuid, token));
        }
        started.push(server);
    }
    let pulls: Vec<_> = (arms.into_iter())
        .map(|(addr, uuid, token)| {
            let client = client.clone();
            tokio::spawn(async move {
                let pulled = client.pull_into(&addr, uuid, token, vec![0u8; n], after(30.0));
                let (got, r) = pulled.await;
                r.unwrap();
                assert!(got == bytes(n, uuid), "pull {uuid}");
            })
        })
        .collect();
    for p in pulls {
        p.await.unwrap();
    }
    client.sources_peak()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_pulls_from_at_most_its_bound_of_servers_at_once_and_every_pull_lands() {
    assert_eq!(pulled_from_at_once(6, 2).await, 2);
    assert!(pulled_from_at_once(3, 4).await <= 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pull_that_fails_or_stops_gives_its_server_back_and_the_next_server_is_pulled_from() {
    let client = ChunkClient::new(4);
    client.set_sources(1);
    let n = 3 * MIN_STRIPE_BYTES;
    let servers = [
        ChunkServer::start("127.0.0.1:0").await.unwrap(),
        ChunkServer::start("127.0.0.1:0").await.unwrap(),
        ChunkServer::start("127.0.0.1:0").await.unwrap(),
    ];
    let addrs: Vec<String> = servers.iter().map(|s| s.addr.to_string()).collect();
    let tokens: Vec<Token> = (0..3u64)
        .map(|k| arm(&servers[k as usize], k, lent(bytes(n, k)), after(30.0)))
        .collect();
    // A pull of bytes past its arm fails once its server is held, as with no bound.
    let never = std::future::pending();
    let past = MIN_STRIPE_BYTES as u64;
    let failed = client.pull_into_or(
        &addrs[0],
        0,
        tokens[0],
        past,
        vec![0u8; n],
        after(30.0),
        never,
    );
    let (_, failed) = failed.await;
    assert!(
        matches!(failed, Err(PullError::OutOfRange { .. })),
        "{failed:?}"
    );
    // A pull stopped while it holds its server.
    let stop = tokio::time::sleep(Duration::from_millis(1));
    let (_, stopped) = client
        .pull_into_or(&addrs[1], 1, tokens[1], 0, vec![0u8; n], after(30.0), stop)
        .await;
    assert!(
        matches!(stopped, Ok(_) | Err(PullError::Stopped)),
        "{stopped:?}"
    );
    let pulled = client.pull_into(&addrs[2], 2, tokens[2], vec![0u8; n], after(30.0));
    let (got, r) = tokio::time::timeout(Duration::from_secs(10), pulled)
        .await
        .expect("the third server is pulled from");
    r.unwrap();
    assert!(got == bytes(n, 2));
    assert_eq!(client.sources_peak(), 1);
}
