//! A stripe whose stream fails is asked for again, and a server counts the bytes of a stripe sent
//! only once its send has returned.

use std::sync::atomic::AtomicBool;

use super::*;

/// A chunk that one stripe takes whole, larger than the buffers of the streams to it: a send of it
/// has not returned while its reader has not read it.
pub(super) const BIG: usize = 32 << 20;
/// The bytes of a cut stripe's body that its client gets.
const CUT_AFTER: usize = 4096;

pub(super) fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut rng = fastrand::Rng::with_seed(seed);
    (0..n).map(|_| rng.u8(..)).collect()
}

pub(super) fn lent(v: Vec<u8>) -> Lent {
    Arc::new(v)
}

fn arm_uses(server: &ChunkServer, uuid: u64, bytes: Lent, uses: u32) -> Token {
    let token: Token = std::array::from_fn(|_| fastrand::u8(..));
    server.arm_uses(uuid, token, bytes, after(60.0), uses);
    token
}

pub(super) fn arm(server: &ChunkServer, uuid: u64, bytes: Lent) -> Token {
    arm_uses(server, uuid, bytes, 1)
}

/// Waits until `cond` holds, for at most 10 s.
pub(super) async fn until(what: &str, cond: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !cond() {
        assert!(Instant::now() < deadline, "{what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// The bytes of arm `uuid` taken by stripes being sent, if the arm is live.
fn in_flight(server: &ChunkServer, uuid: u64) -> Option<u64> {
    let table = server.arms.table.lock().unwrap();
    table.live.get(&uuid).map(|a| a.in_flight)
}

/// A pull of arm `uuid` at `addr` into `n` bytes, which waits for the arm, by `deadline`.
pub(super) async fn pulled(
    client: &ChunkClient,
    addr: &str,
    uuid: u64,
    token: Token,
    n: usize,
    deadline: Instant,
    crc: bool,
) -> (Vec<u8>, Result<Pulled, PullError>) {
    let (never, wait) = (std::future::pending(), Arming::Wait { sum: false });
    let dest = vec![0u8; n];
    client
        .pull(addr, uuid, token, 0, dest, deadline, never, wait, crc)
        .await
}

/// A stream of a raw client to `addr`, its hello answered.
async fn raw(addr: SocketAddr) -> TcpStream {
    let mut conn = TcpStream::connect(addr).await.unwrap();
    conn.write_all(&HELLO).await.unwrap();
    read_hello_answer(&mut conn, &addr.to_string())
        .await
        .unwrap();
    conn
}

/// A raw client's stripe `offset`+`len` of `uuid` asked for on `conn`, and the first `read` bytes
/// of its body read, `OK` first.
async fn take(conn: &mut TcpStream, uuid: u64, token: &Token, len: u64, read: usize) {
    ask(conn, uuid, token, 0, len).await.unwrap();
    conn.read_exact(&mut vec![0u8; read]).await.unwrap();
}

/// A link between a client and a server that forwards each stream's requests and answers, and
/// breaks the link as the test says.
struct Flaky {
    addr: SocketAddr,
    shared: Arc<FlakyState>,
}

struct FlakyState {
    /// Where the link's streams lead.
    to: Mutex<SocketAddr>,
    /// The stripes yet to be cut: a stripe is answered, its first `CUT_AFTER` bytes forwarded,
    /// and both its ends closed.
    cuts: AtomicUsize,
    cut: AtomicUsize,
    /// Whether the link accepts no stream once it has cut one, and where its streams lead from
    /// then on, if given.
    gone_after_cut: AtomicBool,
    after_cut_to: Mutex<Option<SocketAddr>>,
    gone: AtomicBool,
    /// Whether a stripe's body is held after its answer's status, until released.
    hold: watch::Sender<bool>,
    held: AtomicUsize,
    /// Whether a cut closes the client's end of the stream first, and the server's only once the
    /// link is killed.
    client_first: AtomicBool,
    /// A change closes every stream open now.
    kill: watch::Sender<u64>,
    streams: AtomicUsize,
    /// The requests of no bytes at offset 0 forwarded.
    probes: AtomicUsize,
    /// Whether the server has seen the streams closed at its end fail, if the test says: the link
    /// then keeps its ends to the client open until it has, rather than for `SERVER_FIRST`.
    server_saw: Mutex<Option<Arc<dyn Fn() -> bool + Send + Sync>>>,
}

impl Flaky {
    async fn to(server: SocketAddr) -> Flaky {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let shared = Arc::new(FlakyState {
            to: Mutex::new(server),
            cuts: AtomicUsize::new(0),
            cut: AtomicUsize::new(0),
            gone_after_cut: AtomicBool::new(false),
            after_cut_to: Mutex::new(None),
            gone: AtomicBool::new(false),
            hold: watch::channel(false).0,
            held: AtomicUsize::new(0),
            client_first: AtomicBool::new(false),
            kill: watch::channel(0).0,
            streams: AtomicUsize::new(0),
            probes: AtomicUsize::new(0),
            server_saw: Mutex::new(None),
        });
        let state = shared.clone();
        tokio::spawn(async move {
            while let Ok((down, _)) = listener.accept().await {
                let state = state.clone();
                tokio::spawn(async move {
                    let _ = flaky_stream(down, &state).await;
                });
            }
        });
        Flaky { addr, shared }
    }

    fn cut_next(&self, stripes: usize) {
        self.shared.cuts.store(stripes, Ordering::SeqCst);
    }

    fn cut_client_first(&self) {
        self.shared.client_first.store(true, Ordering::SeqCst);
    }

    fn cut(&self) -> usize {
        self.shared.cut.load(Ordering::SeqCst)
    }

    fn streams(&self) -> usize {
        self.shared.streams.load(Ordering::SeqCst)
    }

    fn probes(&self) -> usize {
        self.shared.probes.load(Ordering::SeqCst)
    }

    /// Keeps the client's end of a stream closed at the server's open until `saw` holds.
    fn server_first_until(&self, saw: impl Fn() -> bool + Send + Sync + 'static) {
        *self.shared.server_saw.lock().unwrap() = Some(Arc::new(saw));
    }

    /// Closes every stream open now.
    fn kill(&self) {
        self.shared.kill.send_modify(|k| *k += 1);
    }
}

/// How long the link keeps its end to the client open after it closed its end to the server, so
/// that the server has seen its stream fail before the client does.
const SERVER_FIRST: Duration = Duration::from_millis(30);

/// Forwards `down`'s requests to the server and its answers back, until the link is killed.
async fn flaky_stream(mut down: TcpStream, link: &FlakyState) -> io::Result<()> {
    let mut killed = link.kill.subscribe();
    let kills = *killed.borrow();
    link.streams.fetch_add(1, Ordering::SeqCst);
    if link.gone.load(Ordering::SeqCst) {
        return Ok(());
    }
    let server = *link.to.lock().unwrap();
    let mut up = TcpStream::connect(server).await?;
    let ended = tokio::select! {
        r = forward(&mut down, &mut up, link) => r,
        _ = killed.changed() => Ok(()),
    };
    if link.client_first.load(Ordering::SeqCst) {
        drop(down);
        let _ = killed.wait_for(|k| *k != kills).await;
        return ended;
    }
    // The server learns that the stream failed before the client does.
    drop(up);
    let saw = link.server_saw.lock().unwrap().clone();
    match saw {
        Some(saw) => until("the server saw its stream fail", || saw()).await,
        None => tokio::time::sleep(SERVER_FIRST).await,
    }
    ended
}

/// Forwards `down`'s requests to `up` and its answers back.
async fn forward(down: &mut TcpStream, up: &mut TcpStream, link: &FlakyState) -> io::Result<()> {
    let mut hello = [0u8; HELLO_BYTES];
    let mut answer = [0u8; 2];
    down.read_exact(&mut hello).await?;
    up.write_all(&hello).await?;
    up.read_exact(&mut answer).await?;
    down.write_all(&answer).await?;
    let mut req = [0u8; REQUEST_BYTES];
    loop {
        down.read_exact(&mut req).await?;
        up.write_all(&req).await?;
        let offset = u64::from_le_bytes(req[24..32].try_into().unwrap());
        let len = u64::from_le_bytes(req[32..40].try_into().unwrap());
        let mut status = [0u8; 1];
        up.read_exact(&mut status).await?;
        down.write_all(&status).await?;
        if len == 0 {
            if offset == 0 {
                link.probes.fetch_add(1, Ordering::SeqCst);
            }
            if offset == SUM_ASK && status[0] == OK {
                let mut sum = [0u8; SUM_BYTES];
                up.read_exact(&mut sum).await?;
                down.write_all(&sum).await?;
            }
            continue;
        }
        if status[0] != OK {
            continue;
        }
        let mut hold = link.hold.subscribe();
        if *hold.borrow() {
            link.held.fetch_add(1, Ordering::SeqCst);
            let _ = hold.wait_for(|h| !*h).await;
        }
        let cut = link
            .cuts
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |c| c.checked_sub(1));
        if cut.is_ok() {
            tokio::io::copy(&mut (&mut *up).take(CUT_AFTER as u64), &mut *down).await?;
            link.cut.fetch_add(1, Ordering::SeqCst);
            if link.gone_after_cut.load(Ordering::SeqCst) {
                link.gone.store(true, Ordering::SeqCst);
            }
            if let Some(next) = link.after_cut_to.lock().unwrap().take() {
                *link.to.lock().unwrap() = next;
            }
            return Ok(());
        }
        tokio::io::copy(&mut (&mut *up).take(len), &mut *down).await?;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stripe_cut_mid_body_once_is_asked_for_again_and_lands_without_a_second_send() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let link = Flaky::to(server.addr).await;
    link.cut_next(1);
    let client = ChunkClient::new(1);
    let want = bytes(BIG, 1);
    let token = arm(&server, 1, lent(want.clone()));
    let addr = link.addr.to_string();
    let (got, r) = pulled(&client, &addr, 1, token, BIG, after(30.0), false).await;
    let retried = r.unwrap().retried;
    assert!(got == want);
    let wasted = CUT_AFTER as u64;
    let want_retried = Retried {
        stripes: 1,
        attempts: 1,
        bytes: wasted,
    };
    assert_eq!(retried, want_retried);
    assert_eq!(client.retries(), 1);
    // The cut stripe's send failed, so the server counted the bytes once.
    until("the stripe counted", || server.sent_bytes() == BIG as u64).await;
    until("the arm consumed", || server.armed() == 0).await;
    let (_, again) = pulled(&client, &addr, 1, token, BIG, after(30.0), false).await;
    assert!(matches!(again, Err(PullError::Refused)), "{again:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_crc_of_a_stripe_asked_for_again_is_that_of_its_last_attempt() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let link = Flaky::to(server.addr).await;
    link.cut_next(1);
    let client = ChunkClient::new(1);
    let want = bytes(BIG, 2);
    let token = arm(&server, 1, lent(want.clone()));
    let addr = link.addr.to_string();
    let (got, r) = pulled(&client, &addr, 1, token, BIG, after(30.0), true).await;
    let pulled = r.unwrap();
    assert!(got == want);
    assert_eq!(pulled.retried.attempts, 1);
    assert_eq!(pulled.crc, Some(crc32c::crc32c(&want)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stripe_its_client_dropped_mid_send_leaves_its_bytes_to_the_next_request() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let addr = server.addr.to_string();
    let client = ChunkClient::new(1);
    let want = lent(bytes(BIG, 3));
    // One use: a client takes the arm's whole stripe and drops the stream a megabyte in.
    let token = arm(&server, 1, want.clone());
    let mut conn = raw(server.addr).await;
    take(&mut conn, 1, &token, BIG as u64, 1 << 20).await;
    assert_eq!(in_flight(&server, 1), Some(BIG as u64));
    drop(conn);
    until("the stripe released", || in_flight(&server, 1) == Some(0)).await;
    assert_eq!(server.sent_bytes(), 0);
    let (got, r) = pulled(&client, &addr, 1, token, BIG, after(30.0), false).await;
    r.unwrap();
    assert!(got == slice(&want));
    // Two uses: the same drop leaves each of the two whole reads its own bytes.
    let token = arm_uses(&server, 2, want.clone(), 2);
    let mut conn = raw(server.addr).await;
    take(&mut conn, 2, &token, BIG as u64, 1 << 20).await;
    drop(conn);
    until("the stripe released", || in_flight(&server, 2) == Some(0)).await;
    for _ in 0..2 {
        let (got, r) = pulled(&client, &addr, 2, token, BIG, after(30.0), false).await;
        r.unwrap();
        assert!(got == slice(&want));
    }
    until("the arm consumed", || server.armed() == 0).await;
}

/// A stripe is counted sent once the server's write of it returned, which says only that the
/// kernel took its bytes, not that its client has them: this is the limit of what a retry can ask
/// for again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stripe_that_fits_the_streams_buffers_is_counted_sent_though_its_client_dropped_it() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let n = 512 << 10;
    let token = arm(&server, 1, lent(bytes(n, 4)));
    let mut conn = raw(server.addr).await;
    take(&mut conn, 1, &token, n as u64, 1024).await;
    drop(conn);
    until("the arm consumed", || server.armed() == 0).await;
    assert_eq!(server.sent_bytes(), n as u64);
    let client = ChunkClient::new(1);
    let addr = server.addr.to_string();
    let (_, r) = pulled(&client, &addr, 1, token, n, after(30.0), false).await;
    assert!(matches!(r, Err(PullError::Refused)), "{r:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stream_the_server_closed_while_it_was_idle_is_replaced_without_a_retry() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let link = Flaky::to(server.addr).await;
    let client = ChunkClient::new(2);
    let addr = link.addr.to_string();
    let n = 3 * MIN_STRIPE_BYTES;
    for uuid in 1..=2u64 {
        let want = bytes(n, uuid);
        let token = arm(&server, uuid, lent(want.clone()));
        let (got, r) = pulled(&client, &addr, uuid, token, n, after(30.0), true).await;
        assert!(r.unwrap().retried == Retried::default());
        assert!(got == want);
        let streams = link.streams();
        // The streams the pull kept, for its wait and its stripes, are closed from the server's end.
        link.kill();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(link.streams(), streams);
    }
    assert!(link.streams() > 2);
    assert_eq!(client.retries(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_refused_arm_is_not_asked_for_again_and_opens_no_stream() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let link = Flaky::to(server.addr).await;
    let client = ChunkClient::new(2);
    let addr = link.addr.to_string();
    let n = 2 * MIN_STRIPE_BYTES;
    let token = arm(&server, 1, lent(bytes(n, 5)));
    let (_, r) = pulled(&client, &addr, 1, token, n, after(30.0), false).await;
    r.unwrap();
    until("the arm consumed", || server.armed() == 0).await;
    let streams = link.streams();
    let (_, r) = pulled(&client, &addr, 1, token, n, after(30.0), false).await;
    assert!(matches!(r, Err(PullError::Refused)), "{r:?}");
    assert_eq!(link.streams(), streams);
    // A wrong token is refused as well.
    arm(&server, 2, lent(bytes(n, 6)));
    let (_, r) = pulled(&client, &addr, 2, [0; 16], n, after(30.0), false).await;
    assert!(matches!(r, Err(PullError::Refused)), "{r:?}");
    assert_eq!(client.retries(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_that_cannot_be_reached_after_a_cut_fails_the_pull_at_once() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let link = Flaky::to(server.addr).await;
    link.cut_next(1);
    link.shared.gone_after_cut.store(true, Ordering::SeqCst);
    let client = ChunkClient::new(1);
    let token = arm(&server, 1, lent(bytes(BIG, 7)));
    let addr = link.addr.to_string();
    let t0 = Instant::now();
    let (_, r) = pulled(&client, &addr, 1, token, BIG, after(30.0), false).await;
    assert!(matches!(r, Err(PullError::Io(_))), "{:?}", r.err());
    assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());
    assert_eq!((link.cut(), client.retries()), (1, 0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_restarted_without_the_arm_fails_the_pull_within_the_probes_bound() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let restarted = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let link = Flaky::to(server.addr).await;
    link.cut_next(1);
    let client = ChunkClient::new(1);
    let token = arm(&server, 1, lent(bytes(BIG, 8)));
    let addr = link.addr.to_string();
    // The streams the link opens from the cut on lead to a server that never saw the arm.
    *link.shared.after_cut_to.lock().unwrap() = Some(restarted.addr);
    let t0 = Instant::now();
    let (_, r) = pulled(&client, &addr, 1, token, BIG, after(30.0), false).await;
    assert!(matches!(r, Err(PullError::Io(_))), "{:?}", r.err());
    assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());
    assert_eq!(client.retries(), 0);
}

/// A client learns that a stream failed before the server does when the link breaks, so the
/// server may still hold the failed attempt's bytes when the stripe is asked for again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_retry_of_bytes_its_failed_attempt_still_holds_fails_with_that_failure() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let link = Flaky::to(server.addr).await;
    link.cut_next(1);
    link.cut_client_first();
    let client = ChunkClient::new(1);
    let token = arm(&server, 1, lent(bytes(BIG, 5)));
    let addr = link.addr.to_string();
    let (_, r) = pulled(&client, &addr, 1, token, BIG, after(30.0), false).await;
    assert!(matches!(r, Err(PullError::Io(_))), "{:?}", r.err());
    assert_eq!(in_flight(&server, 1), Some(BIG as u64));
    link.kill();
    until("the stripe released", || in_flight(&server, 1) == Some(0)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stripe_is_asked_for_at_most_four_times_and_only_while_the_deadline_leaves_time() {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let link = Flaky::to(server.addr).await;
    let big = lent(bytes(BIG, 9));
    let addr = link.addr.to_string();

    // With no rate of the server's to judge by, a stripe is asked for once more.
    let client = ChunkClient::new(1);
    link.cut_next(usize::MAX);
    let token = arm(&server, 1, big.clone());
    let t0 = Instant::now();
    let (_, r) = pulled(&client, &addr, 1, token, BIG, after(30.0), false).await;
    assert!(matches!(r, Err(PullError::Io(_))), "{:?}", r.err());
    assert_eq!(link.cut(), 2);
    assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());

    // Once a stripe has landed, at most four attempts.
    link.cut_next(0);
    let token = arm(&server, 2, big.clone());
    let (_, r) = pulled(&client, &addr, 2, token, BIG, after(30.0), false).await;
    r.unwrap();
    let before = link.cut();
    link.cut_next(usize::MAX);
    let token = arm(&server, 3, big.clone());
    let (_, r) = pulled(&client, &addr, 3, token, BIG, after(30.0), false).await;
    assert!(matches!(r, Err(PullError::Io(_))), "{:?}", r.err());
    assert_eq!(link.cut() - before, STRIPE_TRIES as usize);
    assert_eq!(client.retries(), 1 + u64::from(STRIPE_TRIES - 1));

    // A deadline that leaves less than twice the time the stripe takes, at the rate of the
    // server's stripes, ends the pull at its first failure.
    let client = ChunkClient::new(1);
    client.peer(&addr).rate.store(1 << 20, Ordering::Relaxed);
    link.cut_next(usize::MAX);
    let before = link.cut();
    let token = arm(&server, 4, big);
    let (_, r) = pulled(&client, &addr, 4, token, BIG, after(20.0), false).await;
    assert!(matches!(r, Err(PullError::Io(_))), "{:?}", r.err());
    assert_eq!(link.cut() - before, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_stripes_of_many_arms_that_fail_at_once_share_one_probe_and_all_land() {
    let server = Arc::new(ChunkServer::start("127.0.0.1:0").await.unwrap());
    let link = Flaky::to(server.addr).await;
    let (streams, arms) = (4, 12);
    // Until the server has let go of the failed stripes' bytes, a stripe asked for again is out of
    // range, which a stripe with no rate of the server's to judge by is not asked for after.
    let s = server.clone();
    let released = move || (1..=arms as u64).all(|u| in_flight(&s, u).unwrap_or(0) == 0);
    link.server_first_until(released);
    let client = ChunkClient::new(streams);
    let big = lent(bytes(BIG, 10));
    let addr = link.addr.to_string();
    link.shared.hold.send_replace(true);
    let pulls: Vec<_> = (1..=arms as u64)
        .map(|uuid| {
            let (client, addr, big) = (client.clone(), addr.clone(), big.clone());
            let token = arm(&server, uuid, big);
            tokio::spawn(async move {
                pulled(&client, &addr, uuid, token, BIG, after(60.0), false).await
            })
        })
        .collect();
    until("the stripes held", || {
        link.shared.held.load(Ordering::SeqCst) == streams
    })
    .await;
    until("every pull's wait made", || link.probes() >= arms).await;
    let before = link.probes();
    // Every stream open now fails at once, before a held stripe can land or be counted sent;
    // the streams opened after carry their stripes whole.
    link.kill();
    link.shared.hold.send_replace(false);
    let mut retried = Retried::default();
    for pull in pulls {
        let (got, r) = pull.await.unwrap();
        let r = r.unwrap().retried;
        assert!(got == slice(&big));
        retried.stripes += r.stripes;
        retried.attempts += r.attempts;
    }
    assert_eq!(retried.stripes, 4);
    assert!(retried.attempts >= 4, "{retried:?}");
    assert!(link.probes() - before <= 2, "{}", link.probes() - before);
}

/// The arms of a revoked pending grant, as the lender disarms them: one whose stripe is being sent
/// and could be asked for again once its stream fails, and one not armed yet, that a read waits
/// for.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_revoked_arm_with_a_stripe_in_flight_is_not_asked_for_again_and_a_waiting_read_is_refused(
) {
    let server = ChunkServer::start("127.0.0.1:0").await.unwrap();
    let link = Flaky::to(server.addr).await;
    link.cut_next(1);
    link.shared.hold.send_replace(true);
    let client = ChunkClient::new(1);
    let addr = link.addr.to_string();
    let sent = lent(bytes(BIG, 11));
    let token = arm(&server, 1, sent.clone());
    let sending = {
        let (client, addr) = (client.clone(), addr.clone());
        tokio::spawn(async move { pulled(&client, &addr, 1, token, BIG, after(60.0), false).await })
    };
    until("the stripe held", || {
        link.shared.held.load(Ordering::SeqCst) == 1
    })
    .await;
    assert_eq!(in_flight(&server, 1), Some(BIG as u64));
    let waiting = {
        let (client, addr) = (client.clone(), addr.clone());
        tokio::spawn(
            async move { pulled(&client, &addr, 2, [7; 16], BIG, after(60.0), false).await },
        )
    };
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!waiting.is_finished());

    let t0 = Instant::now();
    assert!(!server.disarm(2));
    let (_, r) = waiting.await.unwrap();
    assert!(matches!(r, Err(PullError::Refused)), "{:?}", r.err());
    assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());

    // The uuid is armed again while its old stripe is still being sent: the old stripe's end must
    // not count against the new arm.
    assert!(server.disarm(1));
    let again = arm(&server, 1, sent);
    assert_ne!(again, token);
    link.shared.hold.send_replace(false);
    let (_, r) = sending.await.unwrap();
    assert!(matches!(r, Err(PullError::Io(_))), "{:?}", r.err());
    assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());
    assert_eq!((link.cut(), client.retries()), (1, 0));
    assert_eq!(in_flight(&server, 1), Some(0));
    assert!(server.disarm(1));
    assert_eq!(server.armed(), 0);
    assert_eq!(server.sent_bytes(), 0);
    drop(client);
    until("the streams closed", || {
        server.arms.conns.lock().unwrap().is_empty()
    })
    .await;
}
