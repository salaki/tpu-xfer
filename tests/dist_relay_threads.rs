//! A relay that is created, used and closed leaves no thread behind and no relay registered:
//! the count of this process's threads after many broadcasts is the count after the first.
//! This is the only test of its binary, so that no other test's threads are counted.

use std::time::Duration;

use tpu_xfer::dist::relay::{Relay, RelayParams, Role, RootKind};
use tpu_xfer::dist::Chunks;
use tpu_xfer::{Agent, AgentConfig, DescList, Region};

const CHUNK: usize = 1 << 16;
const CHUNKS: usize = 4;
const T: Duration = Duration::from_secs(30);

fn threads() -> usize {
    std::fs::read_dir("/proc/self/task").unwrap().count()
}

fn listening(name: &str) -> Agent {
    let cfg = AgentConfig {
        listen: Some("127.0.0.1:0".into()),
        ..AgentConfig::default()
    };
    Agent::new(name, cfg).unwrap()
}

fn relay(agent: &Agent, region: &Region, role: Role, held: bool) -> Relay {
    let dest = (0..CHUNKS).map(|i| region.desc((i * CHUNK) as u64, CHUNK as u64));
    let chunks = Chunks {
        lens: vec![CHUNK as u64; CHUNKS],
        content: "payload".into(),
    };
    let params = RelayParams {
        id: "threads".into(),
        peer: "p".into(),
        role,
        chunks,
        have: if held { (0..CHUNKS).collect() } else { vec![] },
        deadline: T,
        stall: None,
    };
    agent.relay(params, DescList(dest.collect())).unwrap()
}

/// One broadcast of a held root to a node, each side's relay closed after.
async fn broadcast(root: &Agent, node: &Agent, want: &[u8]) {
    let held = root.register_vec(want.to_vec());
    let into = node.register_vec(vec![0; want.len()]);
    let held_role = Role::Root {
        root: RootKind::Held,
    };
    let source = relay(root, &held, held_role, true);
    let sink = relay(node, &into, Role::Node, false);
    let grant = source.open_edge("node").unwrap();
    let peer = node.load_remote(&root.local_meta()).unwrap();
    sink.add_source("root", peer, grant).unwrap();
    sink.done().await.unwrap();
    for r in [&sink, &source] {
        r.close().await;
    }
    assert!(root.relays("").is_empty() && node.relays("").is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn broadcasts_leave_no_thread_and_no_relay_behind() {
    let (root, node) = (listening("root"), listening("node"));
    let want: Vec<u8> = (0..CHUNK * CHUNKS).map(|i| (i * 7 % 251) as u8).collect();
    // The first broadcast starts what the agents start on use.
    broadcast(&root, &node, &want).await;
    let baseline = threads();
    for _ in 0..30 {
        broadcast(&root, &node, &want).await;
    }
    assert_eq!(threads(), baseline);
}
