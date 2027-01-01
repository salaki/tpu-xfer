//! Arms pushed to a subscriber. A request at `PUSH_ASK` subscribes its stream to the arms of the
//! uuids it lists: the server sends a frame of rows whenever some of them are armed or refused,
//! each uuid in one row, and the stream serves requests again once every uuid has been answered. A
//! batch of pulls learns of its arms on one stream this way, and starts each pull as its arm is
//! made.

use tokio::sync::{mpsc, oneshot};

use super::*;

/// A uuid's row of a frame: its index in the request's list, a status and a sum.
pub(super) type Row = (u32, Watched);

/// A subscription's wait for a uuid not armed yet.
pub(super) struct Sub {
    id: u64,
    index: u32,
    token: Token,
    tx: mpsc::UnboundedSender<Row>,
}

impl Table {
    /// `uuid` as a watch answers it for `token` at `now`: armed with its sum, refused (gone, under
    /// another token or past its deadline), or none while it is not armed yet.
    pub(super) fn seen(&self, uuid: u64, token: &Token, now: Instant) -> Option<Watched> {
        match self.live.get(&uuid) {
            Some(arm) if same(&arm.token, token) && arm.deadline > now => {
                Some(Watched::Armed(arm.sum))
            }
            Some(_) => Some(Watched::Refused),
            None => self.gone.contains_key(&uuid).then_some(Watched::Refused),
        }
    }

    /// Answers the subscriptions waiting for `uuid` with `arm`, just made.
    pub(super) fn arrived(&mut self, uuid: u64, arm: &Arm) {
        let Some(subs) = self.subs.remove(&uuid) else {
            return;
        };
        let now = Instant::now();
        for s in subs {
            let armed = same(&arm.token, &s.token) && arm.deadline > now;
            let row = if armed {
                Watched::Armed(arm.sum)
            } else {
                Watched::Refused
            };
            let _ = s.tx.send((s.index, row));
        }
    }

    /// Answers the subscriptions waiting for `uuid`, now gone, as refused.
    pub(super) fn vanished(&mut self, uuid: u64) {
        for s in self.subs.remove(&uuid).into_iter().flatten() {
            let _ = s.tx.send((s.index, Watched::Refused));
        }
    }
}

/// A subscription's place in the arm table, taken out when dropped.
pub(super) struct Subscribed {
    arms: Arc<Arms>,
    id: u64,
    uuids: Vec<u64>,
}

impl Drop for Subscribed {
    fn drop(&mut self) {
        let mut table = self.arms.table.lock().unwrap();
        for uuid in &self.uuids {
            if let Some(subs) = table.subs.get_mut(uuid) {
                subs.retain(|s| s.id != self.id);
                if subs.is_empty() {
                    table.subs.remove(uuid);
                }
            }
        }
    }
}

impl Arms {
    /// Sends `tx` the row of each of `uuids` that is armed or refused for `token` now, and each
    /// other as it is armed or goes; the rows' indexes are the uuids' places in `uuids`.
    fn subscribe(
        self: &Arc<Self>,
        uuids: Vec<u64>,
        token: &Token,
        tx: mpsc::UnboundedSender<Row>,
    ) -> Subscribed {
        let mut table = self.table.lock().unwrap();
        let id = table.subscriptions;
        table.subscriptions += 1;
        let now = Instant::now();
        for (k, &uuid) in uuids.iter().enumerate() {
            let index = k as u32;
            match table.seen(uuid, token, now) {
                Some(row) => {
                    let _ = tx.send((index, row));
                }
                None => table.subs.entry(uuid).or_default().push(Sub {
                    id,
                    index,
                    token: *token,
                    tx: tx.clone(),
                }),
            }
        }
        drop(table);
        Subscribed {
            arms: self.clone(),
            id,
            uuids,
        }
    }
}

/// The `n` uuids a watch or subscription lists, read from `conn`; none if `n` is more than
/// `MAX_WATCH`, which is answered `OUT_OF_RANGE`, or `conn` fails.
pub(super) async fn read_uuids(conn: &mut TcpStream, n: u64) -> Option<Vec<u64>> {
    if n > MAX_WATCH {
        let _ = conn.write_all(&[OUT_OF_RANGE]).await;
        return None;
    }
    let mut list = vec![0u8; 8 * n as usize];
    conn.read_exact(&mut list).await.ok()?;
    let (whole, _) = list.as_chunks::<8>();
    Some(whole.iter().map(|b| u64::from_le_bytes(*b)).collect())
}

/// A watch's answer to `rows`: `OK`, their count and each as `WATCH_ROW_BYTES`.
pub(super) fn watch_frame(rows: &[Row]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(5 + rows.len() * WATCH_ROW_BYTES);
    frame.push(OK);
    frame.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    for &(k, w) in rows {
        frame.extend_from_slice(&k.to_le_bytes());
        let (status, sum) = match w {
            Watched::Armed(sum) => (OK, sum),
            Watched::Refused => (REFUSED, None),
        };
        frame.push(status);
        frame.extend_from_slice(&sum_bytes(sum));
    }
    frame
}

/// The index and arm state of a row of a watch's answer.
pub(super) fn watch_row(r: &[u8; WATCH_ROW_BYTES]) -> Row {
    let k = u32::from_le_bytes(r[0..4].try_into().unwrap());
    let sum = sum_of_bytes(r[5..].try_into().unwrap());
    let w = if r[4] == OK {
        Watched::Armed(sum)
    } else {
        Watched::Refused
    };
    (k, w)
}

/// Answers a subscription to `n` uuids under `token` on `conn`, a frame whenever some are armed
/// or refused, until each has had its row: whether `conn` serves further requests.
pub(super) async fn answer_push(
    conn: &mut TcpStream,
    arms: &Arc<Arms>,
    n: u64,
    token: &Token,
) -> bool {
    let Some(uuids) = read_uuids(conn, n).await else {
        return false;
    };
    let mut left = uuids.len();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let _subscribed = arms.subscribe(uuids, token, tx);
    let mut rows = Vec::new();
    while left > 0 {
        // A client sends nothing more until its every uuid is answered.
        let mut probe = [0u8; 1];
        tokio::select! {
            got = rx.recv_many(&mut rows, usize::MAX) => {
                assert!(got > 0, "a subscription's table entries hold its sender until it is answered");
            }
            _ = conn.read(&mut probe) => return false,
        }
        left -= rows.len();
        if conn.write_all(&watch_frame(&rows)).await.is_err() {
            return false;
        }
        rows.clear();
    }
    true
}

/// What a pull learns of its arm from a subscription: armed, with the arm's sum, or refused; or
/// the error that ended the subscription.
pub(super) type Ready = Result<Watched, PullError>;

/// A batch's subscription to the arms of its pulls, each learned of as it is made: `ready[k]`
/// answers the k-th uuid. The subscription ends, its streams closed, when this is dropped.
pub(crate) struct ArmsPushed {
    pub(crate) ready: Vec<oneshot::Receiver<Ready>>,
    tasks: Vec<JoinHandle<()>>,
}

impl Drop for ArmsPushed {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort();
        }
    }
}

impl PullError {
    /// An error like this one, for each of the pulls a failed subscription fails.
    fn duplicate(&self) -> Self {
        match self {
            Self::Deadline => Self::Deadline,
            Self::Stopped => Self::Stopped,
            Self::Refused => Self::Refused,
            Self::OutOfRange { offset, len } => Self::OutOfRange {
                offset: *offset,
                len: *len,
            },
            Self::Wire { server, theirs } => Self::Wire {
                server: server.clone(),
                theirs: *theirs,
            },
            Self::Io(e) => Self::Io(io::Error::new(e.kind(), e.to_string())),
        }
    }
}

impl Peer {
    /// Subscribes to the arms of `uuids` under `token`, one stream to the server for each
    /// `MAX_WATCH` of them, on tasks of their own.
    pub(super) fn push_arms(self: &Arc<Self>, token: Token, uuids: &[u64]) -> ArmsPushed {
        let mut ready = Vec::with_capacity(uuids.len());
        let mut tasks = Vec::new();
        for list in uuids.chunks(MAX_WATCH as usize) {
            let (senders, receivers): (Vec<_>, Vec<_>) =
                list.iter().map(|_| oneshot::channel()).unzip();
            ready.extend(receivers);
            let (peer, list) = (self.clone(), list.to_vec());
            tasks.push(tokio::spawn(async move {
                peer.read_pushed(token, list, senders).await;
            }));
        }
        ArmsPushed { ready, tasks }
    }

    /// Answers each of `senders` with its uuid's arm as the server pushes it; those the
    /// subscription ends without answering get its error.
    async fn read_pushed(
        &self,
        token: Token,
        uuids: Vec<u64>,
        senders: Vec<oneshot::Sender<Ready>>,
    ) {
        let mut senders: Vec<Option<_>> = senders.into_iter().map(Some).collect();
        if let Err(e) = self.pushed(&token, &uuids, &mut senders).await {
            for s in senders.into_iter().flatten() {
                let _ = s.send(Err(e.duplicate()));
            }
        }
    }

    /// Subscribes `uuids` on a wait's stream and answers `senders` from the frames it reads. The
    /// stream is kept for the next wait once every uuid has been answered.
    async fn pushed(
        &self,
        token: &Token,
        uuids: &[u64],
        senders: &mut [Option<oneshot::Sender<Ready>>],
    ) -> Result<(), PullError> {
        let (mut conn, pooled) = self.wait_stream().await?;
        let mut req = Vec::with_capacity(REQUEST_BYTES + 8 * uuids.len());
        req.extend_from_slice(&(uuids.len() as u64).to_le_bytes());
        req.extend_from_slice(token);
        req.extend_from_slice(&PUSH_ASK.to_le_bytes());
        req.extend_from_slice(&0u64.to_le_bytes());
        for u in uuids {
            req.extend_from_slice(&u.to_le_bytes());
        }
        // A kept stream that fails before its first frame is one the server closed while it was
        // idle, replaced once.
        let mut head = [0u8; 5];
        let mut first = send_and_read(&mut conn, &req, &mut head).await;
        if pooled && first.is_err() {
            conn = self.open(self.bind, &self.addr).await?;
            first = send_and_read(&mut conn, &req, &mut head).await;
        }
        first?;
        let mut left = uuids.len();
        let mut framed = true;
        while left > 0 {
            if !framed {
                conn.read_exact(&mut head).await?;
            }
            framed = false;
            match head[0] {
                OK => {}
                REFUSED => return Err(PullError::Refused),
                _ => {
                    let (offset, len) = (PUSH_ASK, 0);
                    return Err(PullError::OutOfRange { offset, len });
                }
            }
            let count = u32::from_le_bytes(head[1..5].try_into().unwrap()) as usize;
            if count == 0 || count > left {
                let e = format!("a frame of {count} rows, with {left} uuids left");
                return Err(io::Error::new(io::ErrorKind::InvalidData, e).into());
            }
            let mut rows = vec![0u8; count * WATCH_ROW_BYTES];
            conn.read_exact(&mut rows).await?;
            let (whole, _) = rows.as_chunks::<WATCH_ROW_BYTES>();
            for r in whole {
                let (k, w) = watch_row(r);
                let sender = senders.get_mut(k as usize).and_then(Option::take);
                let Some(sender) = sender else {
                    let e = format!("a row for index {k}, answered already or out of range");
                    return Err(io::Error::new(io::ErrorKind::InvalidData, e).into());
                };
                let _ = sender.send(Ok(w));
            }
            left -= count;
        }
        keep(&self.idle_waits, conn);
        Ok(())
    }
}
