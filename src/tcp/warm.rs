//! Warm-up of a pair's streams. A chunk server keeps a warm-up arm: a request at `WARM_ASK` for
//! the uuid `WARM_UUID`, under the server's warm-up token, is answered `OK` and as many zero bytes
//! as asked, at most `WARM_REQUEST_BYTES`. It is outside the arm table, so it takes no arm and
//! counts nothing as sent. A client carries traffic over its streams to a server with it, discarding
//! the bytes, so that the streams are past their first seconds' ramp before the first pull.

use super::*;

/// The uuid of a server's warm-up arm.
pub(crate) const WARM_UUID: u64 = u64::MAX;
/// The offset of a request for bytes of a server's warm-up arm.
pub(crate) const WARM_ASK: u64 = u64::MAX - 3;
/// The most bytes one warm-up request asks for.
pub const WARM_REQUEST_BYTES: u64 = 8 << 20;
/// The bytes of a warm-up request read at a time and discarded.
const WARM_PIECE_BYTES: usize = 256 << 10;

/// What a warm-up carried: the bytes over all its streams, the seconds it took and the streams.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Warmed {
    pub bytes: u64,
    pub seconds: f64,
    pub streams: usize,
}

/// Answers a request for `len` bytes of the warm-up arm under `token` on `conn`: whether `conn`
/// serves further requests.
pub(super) async fn answer_warm(
    conn: &mut TcpStream,
    arms: &Arms,
    token: &Token,
    len: u64,
) -> bool {
    static ZEROS: [u8; 1 << 20] = [0; 1 << 20];
    if !same(token, &arms.warm) {
        return conn.write_all(&[REFUSED]).await.is_ok();
    }
    if len > WARM_REQUEST_BYTES {
        return conn.write_all(&[OUT_OF_RANGE]).await.is_ok();
    }
    if conn.write_all(&[OK]).await.is_err() {
        return false;
    }
    let mut left = len as usize;
    while left > 0 {
        let n = left.min(ZEROS.len());
        if conn.write_all(&ZEROS[..n]).await.is_err() {
            return false;
        }
        arms.warmed.fetch_add(n as u64, Ordering::Relaxed);
        left -= n;
    }
    true
}

/// Aborts its tasks when dropped.
struct AbortOnDrop<T>(Vec<JoinHandle<T>>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        for task in &self.0 {
            task.abort();
        }
    }
}

impl Peer {
    /// Takes up to `bytes` of the server's warm-up arm over one stream of route `route`, held by
    /// `_permit`, in requests of `WARM_REQUEST_BYTES`, and stops after the request that ends at
    /// or past `until`: the bytes taken. The stream goes back idle once its last request is read.
    async fn warm_stream(
        &self,
        route: usize,
        warm: &Token,
        bytes: u64,
        until: Instant,
        _permit: OwnedSemaphorePermit,
    ) -> Result<u64, PullError> {
        let route = &self.routes()[route];
        let (mut conn, pooled) = self.stripe_stream(route).await?;
        let mut piece = vec![0u8; WARM_PIECE_BYTES];
        let mut taken = 0;
        while taken < bytes {
            let n = (bytes - taken).min(WARM_REQUEST_BYTES);
            let mut asked = ask(&mut conn, WARM_UUID, warm, WARM_ASK, n).await;
            // A kept stream that fails at the first request is one the server closed while idle.
            if pooled && taken == 0 && matches!(asked, Err(PullError::Io(_))) {
                conn = self.open(route.from, &route.to).await?;
                asked = ask(&mut conn, WARM_UUID, warm, WARM_ASK, n).await;
            }
            asked?;
            let mut left = n as usize;
            while left > 0 {
                let k = left.min(piece.len());
                conn.read_exact(&mut piece[..k]).await?;
                left -= k;
            }
            taken += n;
            if Instant::now() >= until {
                break;
            }
        }
        keep(&route.idle, conn);
        Ok(taken)
    }
}

impl ChunkClient {
    /// Carries traffic over each of the client's streams to the server `addr` (opened first, as
    /// [`Self::connect`] does), taking its warm-up arm (`warm`, the server's
    /// [`ChunkServer::warm_token`]) in requests of `WARM_REQUEST_BYTES` and discarding the bytes,
    /// until a stream has taken `bytes_per_stream` bytes or `seconds` have passed, checked after
    /// each request: so each stream takes at least one request, and ends between requests, idle.
    /// The streams are held as a pull's stripes hold them, so no more than the client's own are
    /// used, and a pull started meanwhile waits for them. The streams are closed if the call is
    /// dropped.
    pub async fn warm_up(
        &self,
        addr: &str,
        warm: Token,
        bytes_per_stream: u64,
        seconds: f64,
    ) -> Result<Warmed, PullError> {
        self.connect(addr).await?;
        let peer = self.peer(addr);
        let start = Instant::now();
        let until = start + Duration::from_secs_f64(seconds.max(0.0));
        let routes = peer.routes().len();
        // Each stream on a task of its own, so that they are received on as many threads at once.
        let tasks = (0..self.streams).map(|k| {
            let peer = peer.clone();
            tokio::spawn(async move {
                let permit = peer.permits.clone().acquire_owned().await;
                let permit = permit.expect("never closed");
                peer.warm_stream(k % routes, &warm, bytes_per_stream, until, permit)
                    .await
            })
        });
        let mut tasks = AbortOnDrop(tasks.collect());
        let (mut bytes, mut failed) = (0, None);
        for task in &mut tasks.0 {
            match task
                .await
                .expect("a warm-up's task is neither aborted nor panics")
            {
                Ok(taken) => bytes += taken,
                Err(e) => {
                    failed.get_or_insert(e);
                }
            }
        }
        match failed {
            Some(e) => Err(e),
            None => Ok(Warmed {
                bytes,
                seconds: start.elapsed().as_secs_f64(),
                streams: self.streams,
            }),
        }
    }
}
