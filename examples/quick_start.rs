use std::time::Duration;

use tpu_xfer::{Agent, AgentConfig, ExposeOpts, ReqOpts, Side};

#[tokio::main]
async fn main() -> Result<(), tpu_xfer::Error> {
    let cfg = AgentConfig {
        listen: Some("127.0.0.1:0".into()),
        ..AgentConfig::default()
    };
    let src = Agent::new("src", cfg.clone())?;
    let dst = Agent::new("dst", cfg)?;

    let region = src.register_vec(vec![7u8; 64 << 20]);
    let grant = src.expose(&region.descs(), ExposeOpts::read(Duration::from_secs(30)))?;

    let peer = dst.load_remote(&src.local_meta())?;
    // One piece: `descs()` is one descriptor over the region, and no descriptor may cross a piece.
    let pool = dst.alloc_pinned(64 << 20, 64 << 20, None, None)?;
    let req = dst.request(
        Side::Remote(peer, grant),
        Side::Local(pool.descs()),
        ReqOpts::new(Duration::from_secs(30)),
    )?;
    let report = req.post()?.done().await?;
    println!("{} bytes in {:.3} s", report.bytes, report.seconds);
    Ok(())
}
