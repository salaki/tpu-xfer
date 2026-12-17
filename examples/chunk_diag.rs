//! The chunk transport (`tcp::ChunkClient` and `ChunkServer`) against plain TCP on one host, over
//! loopback or the host's own address: what separates their throughput between two hosts,
//! reproduced on one. Each raw point lands `--gib` GiB a request, every chunk of it pulled at
//! once, as a two-host benchmark's raw arm does; each plain point times TCP over as many
//! streams as a plain TCP benchmark would, over a window after a ramp, or over the same bytes
//! from the first connect.
//!
//! Beside the library's client and server run stand-ins that speak the transport's protocol the
//! same way, one request a stripe and a stripe a stream at a time: a client that counts its reads
//! and times each stream's idle time between a stripe's last byte and the next stripe's first,
//! and a server, a thread a stream, that waits `delay` before it answers each request, as a
//! network's round trip would, and may pace every stream's sends to one shared rate, as one link
//! would. Every point records the GB/s of the whole request, the time to its first tenth of
//! bytes, the GB/s between its first and third quarters of bytes, and the process's CPU seconds
//! per GB (both ends).
//!
//! Prints a line a point, then one line of every point, shaped as pytest's summary line is so
//! that tools that keep pytest summaries keep it:
//!
//!     cargo run --release --example chunk_diag -- [--gib N] [--reps N]

use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream as StdStream, UdpSocket};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::runtime::Runtime;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinHandle;
use tpu_xfer::tcp::{after, ChunkClient, ChunkServer, Dest, Token, MIN_STRIPE_BYTES};

const MIB: usize = 1 << 20;
/// The chunk transport's hello, a server of one NIC's answer to it, its request and its `OK`
/// (src/tcp.rs).
const HELLO: usize = 8;
const HELLO_ANSWER: [u8; 2] = [OK, 0];
const REQUEST: usize = 40;
const OK: u8 = 0;
/// Each end's runtime threads, the floor of the Python module's runtime (`tcp::workers_for`).
const THREADS: usize = 16;
/// Plain TCP's send blocks and receive buffers.
const SEND_BYTES: usize = 64 * MIB;
const RECV_BYTES: usize = 4 * MIB;
/// Plain TCP's ramp and window, the window shorter than a two-host benchmark's.
const RAMP: Duration = Duration::from_millis(500);
const WINDOW: Duration = Duration::from_secs(1);
/// The bytes a paced send takes its turn of the shared rate for.
const PACE_PIECE: usize = 256 << 10;
const SAMPLE: Duration = Duration::from_micros(250);
const PULL_S: f64 = 120.0;

#[derive(Clone, Copy)]
struct At {
    ip: IpAddr,
    /// The MSS the server's listener clamps its streams to.
    mss: Option<i32>,
}

#[derive(Clone, Copy)]
struct Shape {
    streams: usize,
    chunk: usize,
}

struct Env {
    n: usize,
    reps: usize,
    src: Arc<Vec<u8>>,
    /// The address of the destination, `n` bytes kept alive by `main`.
    dest: usize,
    client_rt: Runtime,
    server_rt: Runtime,
    seq: AtomicU64,
}

/// A range of the destination that one pull alone writes.
#[derive(Clone, Copy)]
struct Part {
    at: usize,
    len: usize,
}

impl Dest for Part {
    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: each part is a range of the destination of its own, which `main` keeps alive
        // past every pull, and only the pull it is given to writes it.
        unsafe { std::slice::from_raw_parts_mut(self.at as *mut u8, self.len) }
    }
}

/// A chunk of the source, lent to the library's server.
struct Slice {
    all: Arc<Vec<u8>>,
    at: usize,
    len: usize,
}

impl AsRef<[u8]> for Slice {
    fn as_ref(&self) -> &[u8] {
        &self.all[self.at..self.at + self.len]
    }
}

fn pattern(n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    for (i, w) in v.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        *w = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes();
    }
    v
}

fn cpu_s() -> f64 {
    // SAFETY: getrusage only writes the struct it is given.
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
    tv(ru.ru_utime) + tv(ru.ru_stime)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return f64::NAN;
    }
    v[((v.len() - 1) as f64 * q) as usize]
}

fn us(d: Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

/// This host's address as a peer would reach it: the source of its route out.
fn own_ip() -> Option<IpAddr> {
    let s = UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect("10.255.255.255:1").ok()?;
    let ip = s.local_addr().ok()?.ip();
    (!ip.is_loopback()).then_some(ip)
}

fn listen(at: At) -> TcpListener {
    let l = TcpListener::bind((at.ip, 0)).expect("a listener binds");
    if let Some(mss) = at.mss {
        // SAFETY: setsockopt reads `mss` for the length given, within the call.
        let r = unsafe {
            libc::setsockopt(
                l.as_raw_fd(),
                libc::IPPROTO_TCP,
                libc::TCP_MAXSEG,
                (&raw const mss).cast(),
                size_of::<libc::c_int>() as libc::socklen_t,
            )
        };
        assert_eq!(r, 0, "TCP_MAXSEG: {}", std::io::Error::last_os_error());
    }
    l
}

/// The MSS a stream sends with.
fn mss_of(c: &StdStream) -> i32 {
    let mut mss: libc::c_int = 0;
    let mut len = size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: getsockopt writes at most `len` bytes to `mss`, and `len` back.
    let r = unsafe {
        libc::getsockopt(
            c.as_raw_fd(),
            libc::IPPROTO_TCP,
            libc::TCP_MAXSEG,
            (&raw mut mss).cast(),
            &mut len,
        )
    };
    if r == 0 {
        mss
    } else {
        -1
    }
}

/// Writes all of `b`, counting the write calls.
fn write_counted(c: &mut StdStream, mut b: &[u8], writes: &AtomicU64) -> std::io::Result<()> {
    while !b.is_empty() {
        match c.write(b) {
            Ok(k) => b = &b[k..],
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
        writes.fetch_add(1, Relaxed);
    }
    Ok(())
}

/// One link's rate, shared by every stream that sends through it: each piece takes the next
/// free turn, and a turn no stream takes is lost, as a link's idle time is.
struct Pacer {
    next: Mutex<Instant>,
    ns_per_byte: f64,
}

impl Pacer {
    fn new(gbps: f64) -> Arc<Self> {
        Arc::new(Self {
            next: Mutex::new(Instant::now()),
            ns_per_byte: 1.0 / gbps,
        })
    }

    fn wait(&self, bytes: usize) {
        let start = {
            let mut next = self.next.lock().unwrap();
            let start = (*next).max(Instant::now());
            *next = start + Duration::from_nanos((bytes as f64 * self.ns_per_byte) as u64);
            start
        };
        let now = Instant::now();
        if start > now {
            std::thread::sleep(start - now);
        }
    }
}

/// Sends `b`, paced in pieces if `pacer` is given.
fn send(c: &mut StdStream, b: &[u8], pacer: Option<&Pacer>, writes: &AtomicU64) -> bool {
    let Some(pacer) = pacer else {
        return write_counted(c, b, writes).is_ok();
    };
    for piece in b.chunks(PACE_PIECE) {
        pacer.wait(piece.len());
        if write_counted(c, piece, writes).is_err() {
            return false;
        }
    }
    true
}

#[derive(Default)]
struct SrvStats {
    writes: AtomicU64,
    stripes: AtomicU64,
    /// Microseconds from a stripe's last write to its stream's next request.
    gaps: Mutex<Vec<f64>>,
}

/// The stand-in server: a thread a stream, answering the transport's requests for chunk
/// `uuid & 0xffff_ffff` of the source, each after `delay`.
struct Mimic {
    addr: SocketAddr,
    st: Arc<SrvStats>,
}

fn mimic(env: &Env, at: At, chunk: usize, delay: Duration, pacer: Option<Arc<Pacer>>) -> Mimic {
    let l = listen(at);
    let addr = l.local_addr().unwrap();
    let st = Arc::new(SrvStats::default());
    let (src, stats) = (env.src.clone(), st.clone());
    // The accept thread outlives the point, idle once its client is gone.
    std::thread::spawn(move || {
        for c in l.incoming() {
            let Ok(c) = c else { return };
            let (src, st, pacer) = (src.clone(), stats.clone(), pacer.clone());
            std::thread::spawn(move || serve_mimic(c, &src, chunk, delay, pacer.as_deref(), &st));
        }
    });
    Mimic { addr, st }
}

fn serve_mimic(
    mut c: StdStream,
    src: &[u8],
    chunk: usize,
    delay: Duration,
    pacer: Option<&Pacer>,
    st: &SrvStats,
) {
    let _ = c.set_nodelay(true);
    let mut hello = [0u8; HELLO];
    if c.read_exact(&mut hello).is_err() || c.write_all(&HELLO_ANSWER).is_err() {
        return;
    }
    let mut req = [0u8; REQUEST];
    let mut done: Option<Instant> = None;
    while c.read_exact(&mut req).is_ok() {
        if let Some(d) = done.take() {
            st.gaps.lock().unwrap().push(us(d.elapsed()));
        }
        let word = |i: usize| u64::from_le_bytes(req[i..i + 8].try_into().unwrap());
        let (uuid, offset, len) = (word(0), word(24) as usize, word(32) as usize);
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
        if c.write_all(&[OK]).is_err() {
            return;
        }
        if len == 0 {
            continue;
        }
        let at = (uuid & 0xffff_ffff) as usize * chunk + offset;
        if !send(&mut c, &src[at..at + len], pacer, &st.writes) {
            return;
        }
        st.stripes.fetch_add(1, Relaxed);
        done = Some(Instant::now());
    }
}

#[derive(Default)]
struct CliStats {
    bytes: AtomicU64,
    reads: AtomicU64,
    stripes: AtomicU64,
    /// Microseconds, on a stream, from a stripe's last byte to the next stripe's first.
    gaps: Mutex<Vec<f64>>,
    /// Microseconds from a stripe's last byte to the stream's next request.
    turns: Mutex<Vec<f64>>,
    /// Microseconds from a request to its status.
    answers: Mutex<Vec<f64>>,
}

struct MStream {
    c: TcpStream,
    /// When the stream's last stripe ended, in this rep.
    last: Option<Instant>,
}

/// The stand-in client, as `Peer` in src/tcp.rs pulls: a wait for the arm on a stream of its
/// own, then the chunk's stripes, each a task that takes a permit in the chunk's order and an
/// idle stream, asks for its stripe and reads it whole.
struct MClient {
    addr: SocketAddr,
    streams: usize,
    permits: Arc<Semaphore>,
    idle: Mutex<Vec<MStream>>,
    waits: Mutex<Vec<TcpStream>>,
    st: CliStats,
}

async fn open(addr: SocketAddr) -> TcpStream {
    let mut c = TcpStream::connect(addr).await.expect("a stream opens");
    c.set_nodelay(true).unwrap();
    let mut hello = b"TXFR".to_vec();
    hello.extend(tpu_xfer::WIRE_VERSION.to_le_bytes());
    c.write_all(&hello).await.expect("a hello is sent");
    let mut answer = [0u8; HELLO_ANSWER.len()];
    c.read_exact(&mut answer)
        .await
        .expect("a hello is answered");
    assert_eq!(answer, HELLO_ANSWER, "a server of one NIC's answer");
    c
}

async fn ask(c: &mut TcpStream, uuid: u64, token: &Token, offset: u64, len: u64) {
    let mut req = [0u8; REQUEST];
    req[0..8].copy_from_slice(&uuid.to_le_bytes());
    req[8..24].copy_from_slice(token);
    req[24..32].copy_from_slice(&offset.to_le_bytes());
    req[32..40].copy_from_slice(&len.to_le_bytes());
    c.write_all(&req).await.expect("a request is sent");
    let mut status = [0u8; 1];
    c.read_exact(&mut status)
        .await
        .expect("a request is answered");
    assert_eq!(status[0], OK, "stripe {offset}+{len} of {uuid:#x} refused");
}

impl MClient {
    async fn connect(addr: SocketAddr, streams: usize) -> Arc<Self> {
        let mut idle = Vec::new();
        for _ in 0..streams {
            idle.push(MStream {
                c: open(addr).await,
                last: None,
            });
        }
        Arc::new(Self {
            addr,
            streams,
            permits: Arc::new(Semaphore::new(streams)),
            idle: Mutex::new(idle),
            waits: Mutex::new(vec![open(addr).await]),
            st: CliStats::default(),
        })
    }

    async fn pull(self: Arc<Self>, uuid: u64, token: Token, part: Part) {
        let kept = self.waits.lock().unwrap().pop();
        let mut w = match kept {
            Some(w) => w,
            None => open(self.addr).await,
        };
        ask(&mut w, uuid, &token, 0, 0).await;
        self.waits.lock().unwrap().push(w);
        let stripe = part.len.div_ceil(self.streams).max(MIN_STRIPE_BYTES);
        let mut tasks = Vec::new();
        for offset in (0..part.len).step_by(stripe) {
            let permit = self.permits.clone().acquire_owned().await.expect("open");
            let me = self.clone();
            let p = Part {
                at: part.at + offset,
                len: stripe.min(part.len - offset),
            };
            let from = offset as u64;
            tasks.push(tokio::spawn(me.stripe(uuid, token, from, p, permit)));
        }
        for t in tasks {
            t.await.expect("a stripe's task");
        }
    }

    async fn stripe(
        self: Arc<Self>,
        uuid: u64,
        token: Token,
        offset: u64,
        mut p: Part,
        _permit: OwnedSemaphorePermit,
    ) {
        let kept = self.idle.lock().unwrap().pop();
        let mut s = match kept {
            Some(s) => s,
            None => MStream {
                c: open(self.addr).await,
                last: None,
            },
        };
        let asked = Instant::now();
        ask(&mut s.c, uuid, &token, offset, p.len as u64).await;
        let answered = Instant::now();
        let buf = p.bytes();
        let (mut got, mut first) = (0, None);
        while got < buf.len() {
            let k = s.c.read(&mut buf[got..]).await.expect("a stripe's bytes");
            assert!(k > 0, "the server closed a stream mid-stripe");
            first.get_or_insert_with(Instant::now);
            got += k;
            self.st.reads.fetch_add(1, Relaxed);
        }
        let first = first.expect("a stripe has bytes");
        if let Some(last) = s.last {
            self.st.gaps.lock().unwrap().push(us(first - last));
            self.st.turns.lock().unwrap().push(us(asked - last));
        }
        self.st.answers.lock().unwrap().push(us(answered - asked));
        s.last = Some(Instant::now());
        self.st.bytes.fetch_add(got as u64, Relaxed);
        self.st.stripes.fetch_add(1, Relaxed);
        self.idle.lock().unwrap().push(s);
    }

    /// Forgets when each idle stream's last stripe ended, so that no gap spans two reps.
    fn new_rep(&self) {
        for s in self.idle.lock().unwrap().iter_mut() {
            s.last = None;
        }
    }

    fn reset(&self) {
        self.st.reads.store(0, Relaxed);
        self.st.stripes.store(0, Relaxed);
        self.st.gaps.lock().unwrap().clear();
        self.st.turns.lock().unwrap().clear();
        self.st.answers.lock().unwrap().clear();
    }

    /// Reads a stripe, mean KiB a read, the gaps' and turns' p50 and p90 in µs, the answers'
    /// p50, and the share of the streams' time idle between stripes over `s` seconds of reps.
    fn summary(&self, s: f64) -> String {
        let st = &self.st;
        let stripes = st.stripes.load(Relaxed).max(1) as f64;
        let reads = st.reads.load(Relaxed) as f64;
        let mut gaps = st.gaps.lock().unwrap().clone();
        let mut turns = st.turns.lock().unwrap().clone();
        let mut answers = st.answers.lock().unwrap().clone();
        let idle: f64 = gaps.iter().sum::<f64>() * 1e-6 / (self.streams as f64 * s);
        format!(
            ",rd{:.1}/{:.0}K,gap{:.0}/{:.0},turn{:.0}/{:.0},ans{:.0},idle{:.0}%",
            reads / stripes,
            st.bytes.load(Relaxed) as f64 / reads.max(1.0) / 1024.0,
            quantile(&mut gaps, 0.5),
            quantile(&mut gaps, 0.9),
            quantile(&mut turns, 0.5),
            quantile(&mut turns, 0.9),
            quantile(&mut answers, 0.5),
            idle * 100.0,
        )
    }
}

enum Srv {
    Real(ChunkServer),
    Mimic(Mimic),
}

impl Srv {
    fn addr(&self) -> SocketAddr {
        match self {
            Srv::Real(s) => s.addr,
            Srv::Mimic(m) => m.addr,
        }
    }

    fn arm(&self, env: &Env, uuid: u64, token: Token, at: usize, len: usize) {
        if let Srv::Real(s) = self {
            let all = env.src.clone();
            s.arm(uuid, token, Arc::new(Slice { all, at, len }), after(PULL_S));
        }
    }

    fn reset(&self) {
        if let Srv::Mimic(m) = self {
            m.st.writes.store(0, Relaxed);
            m.st.stripes.store(0, Relaxed);
            m.st.gaps.lock().unwrap().clear();
        }
    }

    /// Of the stand-in: writes a stripe, and the p50 µs from a stripe's last write to its
    /// stream's next request.
    fn summary(&self) -> String {
        let Srv::Mimic(m) = self else {
            return String::new();
        };
        let stripes = m.st.stripes.load(Relaxed).max(1) as f64;
        let mut gaps = m.st.gaps.lock().unwrap().clone();
        format!(
            ",wr{:.1},sgap{:.0}",
            m.st.writes.load(Relaxed) as f64 / stripes,
            quantile(&mut gaps, 0.5)
        )
    }
}

enum Cli {
    Real(ChunkClient, String),
    Mimic(Arc<MClient>),
}

impl Cli {
    fn spawn(&self, env: &Env, uuid: u64, token: Token, part: Part) -> JoinHandle<()> {
        match self {
            Cli::Real(c, addr) => {
                let (c, addr) = (c.clone(), addr.clone());
                env.client_rt.spawn(async move {
                    let (_, got) = c.pull_into(&addr, uuid, token, part, after(PULL_S)).await;
                    got.expect("a pull lands");
                })
            }
            Cli::Mimic(m) => env.client_rt.spawn(m.clone().pull(uuid, token, part)),
        }
    }

    /// Bytes of stripes landed so far.
    fn counter(&self) -> Box<dyn Fn() -> u64 + Send> {
        match self {
            Cli::Real(c, _) => {
                let c = c.clone();
                Box::new(move || c.received_by_addr().values().sum())
            }
            Cli::Mimic(m) => {
                let m = m.clone();
                Box::new(move || m.st.bytes.load(Relaxed))
            }
        }
    }
}

/// What a point measured: medians over its reps.
struct Got {
    gbps: f64,
    t10_ms: f64,
    mid: f64,
    cpu_per_gb: f64,
    extra: String,
}

struct Rep {
    gbps: f64,
    s: f64,
    t10_ms: f64,
    mid: f64,
    cpu_per_gb: f64,
}

fn got_of(reps: &[Rep], extra: String) -> Got {
    let m = |f: fn(&Rep) -> f64| median(reps.iter().map(f).collect());
    Got {
        gbps: m(|r| r.gbps),
        t10_ms: m(|r| r.t10_ms),
        mid: m(|r| r.mid),
        cpu_per_gb: m(|r| r.cpu_per_gb),
        extra,
    }
}

/// `f()`, with `count()` (bytes so far) sampled meanwhile: seconds since the start and bytes
/// since it.
fn sampled<T>(count: Box<dyn Fn() -> u64 + Send>, f: impl FnOnce() -> T) -> (T, Vec<(f64, u64)>) {
    let stop = Arc::new(AtomicBool::new(false));
    let stopped = stop.clone();
    let sampler = std::thread::spawn(move || {
        let (t0, b0) = (Instant::now(), count());
        let mut out = Vec::new();
        while !stopped.load(Relaxed) {
            out.push((t0.elapsed().as_secs_f64(), count() - b0));
            std::thread::sleep(SAMPLE);
        }
        out.push((t0.elapsed().as_secs_f64(), count() - b0));
        out
    });
    let got = f();
    stop.store(true, Relaxed);
    (got, sampler.join().expect("the sampler"))
}

/// The milliseconds to a tenth of `n` bytes, and the GB/s between a quarter and three quarters.
fn curve(samples: &[(f64, u64)], n: usize) -> (f64, f64) {
    let at = |q: f64| samples.iter().find(|s| s.1 as f64 >= q * n as f64).copied();
    let (Some(t10), Some(a), Some(b)) = (at(0.1), at(0.25), at(0.75)) else {
        return (f64::NAN, f64::NAN);
    };
    (t10.0 * 1e3, (b.1 - a.1) as f64 / (b.0 - a.0) / 1e9)
}

/// One request of every chunk of the destination, pulled at once.
fn rep(env: &Env, srv: &Srv, cli: &Cli, chunk: usize) -> Rep {
    let chunks = env.n / chunk;
    let seq = env.seq.fetch_add(1, Relaxed);
    let arms: Vec<(u64, Token)> = (0..chunks)
        .map(|k| {
            let uuid = (seq << 32) | k as u64;
            let token: Token = std::array::from_fn(|i| (uuid >> (8 * (i % 8))) as u8 ^ i as u8);
            srv.arm(env, uuid, token, k * chunk, chunk);
            (uuid, token)
        })
        .collect();
    let cpu0 = cpu_s();
    let (s, samples) = sampled(cli.counter(), || {
        let t0 = Instant::now();
        let pulls: Vec<JoinHandle<()>> = (arms.iter().enumerate())
            .map(|(k, &(uuid, token))| {
                let part = Part {
                    at: env.dest + k * chunk,
                    len: chunk,
                };
                cli.spawn(env, uuid, token, part)
            })
            .collect();
        env.client_rt.block_on(async {
            for p in pulls {
                p.await.expect("a pull's task");
            }
        });
        t0.elapsed().as_secs_f64()
    });
    let gb = env.n as f64 / 1e9;
    let (t10_ms, mid) = curve(&samples, env.n);
    Rep {
        gbps: gb / s,
        s,
        t10_ms,
        mid,
        cpu_per_gb: (cpu_s() - cpu0) / gb,
    }
}

enum SrvKind {
    Real,
    Mimic {
        delay_us: u64,
        pace_gbps: Option<f64>,
    },
}

enum CliKind {
    Real,
    Mimic,
}

/// The chunk transport between `srv` and `cli`: a warm-up request, then `env.reps` timed.
fn raw(env: &Env, at: At, shape: Shape, srv: SrvKind, cli: CliKind) -> Got {
    let srv = match srv {
        SrvKind::Real => {
            let l = listen(at);
            let _rt = env.server_rt.enter();
            let server = ChunkServer::from_std(l, &[]).expect("a chunk server starts");
            Srv::Real(server)
        }
        SrvKind::Mimic {
            delay_us,
            pace_gbps,
        } => {
            let delay = Duration::from_micros(delay_us);
            Srv::Mimic(mimic(
                env,
                at,
                shape.chunk,
                delay,
                pace_gbps.map(Pacer::new),
            ))
        }
    };
    let addr = srv.addr();
    let cli = match cli {
        CliKind::Real => {
            let c = ChunkClient::new(shape.streams);
            let to = addr.to_string();
            env.client_rt
                .block_on(c.connect(&to))
                .expect("streams open");
            Cli::Real(c, to)
        }
        CliKind::Mimic => Cli::Mimic(
            env.client_rt
                .block_on(MClient::connect(addr, shape.streams)),
        ),
    };
    let mut reps = Vec::new();
    for r in 0..=env.reps {
        if r == 1 {
            srv.reset();
            if let Cli::Mimic(m) = &cli {
                m.reset();
            }
        }
        if let Cli::Mimic(m) = &cli {
            m.new_rep();
        }
        let got = rep(env, &srv, &cli, shape.chunk);
        if r > 0 {
            reps.push(got);
        }
    }
    let s: f64 = reps.iter().map(|r| r.s).sum();
    let mut extra = srv.summary();
    if let Cli::Mimic(m) = &cli {
        extra += &m.summary(s);
    }
    {
        let _rt = env.client_rt.enter();
        drop(cli);
    }
    drop(srv);
    got_of(&reps, extra)
}

/// Plain TCP's source: on each stream, its first `SEND_BYTES` of the source again and again
/// until the sink closes it.
struct Plain {
    addr: SocketAddr,
    mss: Arc<AtomicI32>,
}

fn plain_source(env: &Env, at: At, pacer: Option<Arc<Pacer>>) -> Plain {
    let l = listen(at);
    let addr = l.local_addr().unwrap();
    let mss = Arc::new(AtomicI32::new(0));
    let (src, seen) = (env.src.clone(), mss.clone());
    std::thread::spawn(move || {
        for c in l.incoming() {
            let Ok(mut c) = c else { return };
            seen.store(mss_of(&c), Relaxed);
            let (src, pacer) = (src.clone(), pacer.clone());
            std::thread::spawn(move || {
                let writes = AtomicU64::new(0);
                while send(&mut c, &src[..SEND_BYTES], pacer.as_deref(), &writes) {}
            });
        }
    });
    Plain { addr, mss }
}

/// Plain TCP over `streams` streams, each draining into a buffer of its own: over `WINDOW` after
/// `RAMP` if `steady`, else until `n` bytes from the first connect. Also gives the mean bytes a
/// read.
fn plain_rep(addr: SocketAddr, streams: usize, n: usize, steady: bool) -> (Rep, f64) {
    let got = Arc::new(AtomicU64::new(0));
    let reads = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let count = got.clone();
    let (mut rep, samples) = sampled(Box::new(move || count.load(Relaxed)), || {
        let (cpu0, t0) = (cpu_s(), Instant::now());
        let sinks: Vec<_> = (0..streams)
            .map(|_| {
                let (got, reads, stop) = (got.clone(), reads.clone(), stop.clone());
                std::thread::spawn(move || {
                    let mut c = StdStream::connect(addr).expect("a plain stream connects");
                    let mut buf = vec![0u8; RECV_BYTES];
                    while !stop.load(Relaxed) {
                        let k = c.read(&mut buf).expect("plain TCP's bytes");
                        assert!(k > 0, "the source closed a stream");
                        got.fetch_add(k as u64, Relaxed);
                        reads.fetch_add(1, Relaxed);
                    }
                })
            })
            .collect();
        let rep = if steady {
            std::thread::sleep(RAMP);
            let (b0, c0, t1) = (got.load(Relaxed), cpu_s(), Instant::now());
            std::thread::sleep(WINDOW);
            let (b1, c1, s) = (got.load(Relaxed), cpu_s(), t1.elapsed().as_secs_f64());
            let gb = (b1 - b0) as f64 / 1e9;
            Rep {
                gbps: gb / s,
                s,
                t10_ms: f64::NAN,
                mid: f64::NAN,
                cpu_per_gb: (c1 - c0) / gb,
            }
        } else {
            while (got.load(Relaxed) as usize) < n {
                std::thread::sleep(SAMPLE);
            }
            let s = t0.elapsed().as_secs_f64();
            let gb = n as f64 / 1e9;
            Rep {
                gbps: gb / s,
                s,
                t10_ms: f64::NAN,
                mid: f64::NAN,
                cpu_per_gb: (cpu_s() - cpu0) / gb,
            }
        };
        stop.store(true, Relaxed);
        for t in sinks {
            t.join().expect("a plain sink");
        }
        rep
    });
    if !steady {
        (rep.t10_ms, rep.mid) = curve(&samples, n);
    }
    let per_read = got.load(Relaxed) as f64 / reads.load(Relaxed).max(1) as f64;
    (rep, per_read)
}

fn plain(env: &Env, at: At, streams: usize, pace_gbps: Option<f64>, steady: bool) -> Got {
    let src = plain_source(env, at, pace_gbps.map(Pacer::new));
    let (mut reps, mut per_read) = (Vec::new(), Vec::new());
    for _ in 0..env.reps {
        let (r, p) = plain_rep(src.addr, streams, env.n, steady);
        reps.push(r);
        per_read.push(p);
    }
    let extra = format!(
        ",rd{:.0}K,mss{}",
        median(per_read) / 1024.0,
        src.mss.load(Relaxed)
    );
    got_of(&reps, extra)
}

fn shown(name: &str, g: &Got) -> String {
    format!(
        "{name}={:.2}(t10:{:.0},mid{:.2},cpu{:.2}{})",
        g.gbps, g.t10_ms, g.mid, g.cpu_per_gb, g.extra
    )
}

fn runtime(name: &str) -> Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(THREADS)
        .thread_name(name)
        .enable_all()
        .build()
        .expect("a runtime starts")
}

fn main() {
    let (mut gib, mut reps) = (4usize, 3usize);
    let args: Vec<String> = std::env::args().skip(1).collect();
    for w in args.chunks(2) {
        let v = || w.get(1).and_then(|v| v.parse().ok()).expect("a number");
        match w[0].as_str() {
            "--gib" => gib = v(),
            "--reps" => reps = v(),
            a => panic!("unknown argument {a}"),
        }
    }
    let t0 = Instant::now();
    let n = gib << 30;
    let src = Arc::new(pattern(n));
    // Faulted in, as a pinned pool is.
    let mut dest = vec![1u8; n];
    let env = Env {
        n,
        reps,
        src,
        dest: dest.as_mut_ptr() as usize,
        client_rt: runtime("client"),
        server_rt: runtime("server"),
        seq: AtomicU64::new(1),
    };
    let lo = At {
        ip: IpAddr::from([127, 0, 0, 1]),
        mss: None,
    };
    let base = Shape {
        streams: 32,
        chunk: 64 * MIB,
    };
    let mut points = Vec::new();
    let mut point = |name: String, g: Got| {
        let t = shown(&name, &g);
        println!("chunk_diag point {t}");
        points.push(t);
    };
    let mimic0 = || SrvKind::Mimic {
        delay_us: 0,
        pace_gbps: None,
    };
    // The library's client and server, and the stand-ins in their place, at the base shape: each
    // pair's landing is checked once.
    for (name, srv, cli) in [
        ("raw", SrvKind::Real, CliKind::Real),
        ("raw_mc", SrvKind::Real, CliKind::Mimic),
        ("raw_ms", mimic0(), CliKind::Real),
        ("raw_mm", mimic0(), CliKind::Mimic),
    ] {
        dest.fill(0);
        let g = raw(&env, lo, base, srv, cli);
        assert!(dest == *env.src, "{name} landed wrong");
        point(name.into(), g);
    }
    point("tcp_w".into(), plain(&env, lo, 32, None, true));
    point("tcp_n".into(), plain(&env, lo, 32, None, false));
    // Streams and chunk sizes, the library's client and server against plain TCP.
    for streams in [16, 32, 64] {
        for chunk_mib in [16, 64, 256] {
            let shape = Shape {
                streams,
                chunk: chunk_mib * MIB,
            };
            let g = raw(&env, lo, shape, SrvKind::Real, CliKind::Real);
            point(format!("s{streams}c{chunk_mib}"), g);
        }
        point(
            format!("tcp_w{streams}"),
            plain(&env, lo, streams, None, true),
        );
    }
    // A round trip's delay before each answer, unpaced at the base shape, then over one link
    // of 10 GB/s, where 1 MiB stripes (32 MiB chunks) over 32 streams take as long a stripe as
    // the base shape's 2 MiB at 20 GB/s does, and 8 MiB stripes (256 MiB chunks) 8 times as long.
    let pace = 10.0;
    for delay_us in [0, 100, 500, 1000] {
        let srv = |pace_gbps| SrvKind::Mimic {
            delay_us,
            pace_gbps,
        };
        let c = |chunk_mib: usize| Shape {
            streams: 32,
            chunk: chunk_mib * MIB,
        };
        point(
            format!("d{delay_us}"),
            raw(&env, lo, base, srv(None), CliKind::Real),
        );
        let g = raw(&env, lo, c(32), srv(Some(pace)), CliKind::Real);
        point(format!("d{delay_us}p1"), g);
        let g = raw(&env, lo, c(256), srv(Some(pace)), CliKind::Real);
        point(format!("d{delay_us}p8"), g);
        let g = raw(&env, lo, c(32), srv(Some(pace)), CliKind::Mimic);
        point(format!("d{delay_us}p1m"), g);
    }
    point("tcp_p".into(), plain(&env, lo, 32, Some(pace), true));
    // A pod network's MTU of 1460 (an MSS of 1420 less TCP's options), and the host's own address.
    let clamped = At {
        mss: Some(1420),
        ..lo
    };
    let g = raw(&env, clamped, base, SrvKind::Real, CliKind::Real);
    point("mss_raw".into(), g);
    point("mss_tcp".into(), plain(&env, clamped, 32, None, true));
    if let Some(ip) = own_ip() {
        let own = At { ip, mss: None };
        point(
            "own_raw".into(),
            raw(&env, own, base, SrvKind::Real, CliKind::Real),
        );
        point("own_tcp".into(), plain(&env, own, 32, None, true));
    }
    drop(point);
    println!(
        "chunk_diag {} points, 0 failed in {:.0}s, {gib} GiB a request, {} CPUs | {}",
        points.len(),
        t0.elapsed().as_secs_f64(),
        std::thread::available_parallelism().map_or(0, |n| n.get()),
        points.join(" ")
    );
}
