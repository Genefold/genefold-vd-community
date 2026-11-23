//! `genefold-vd-server`: TCP front end for a seeded genefold-vd database.
//!
//! Newline-delimited JSON requests (`server` crate docs). The process is
//! read/query/shutdown only; mutations stay with the `genefold_vd` CLI
//! commands, which hold the cross-process artifact lock (POSIX-only
//! upstream).

use std::sync::Arc;

use clap::Parser;
use genefold_vd::api::GeneFoldDB;
use genefold_vd::persistence::LanceStorage;
use genefold_vd_server::run_server;
use tokio::net::TcpListener;

#[derive(Parser)]
#[command(
    name = "genefold-vd-server",
    version,
    about = "Serve genefold-vd queries over TCP (newline-delimited JSON)"
)]
struct Args {
    /// Directory containing the seeded database
    #[arg(long, short = 'r', alias = "db")]
    repo_dir: String,

    /// Host address to bind
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Port to bind (0 picks an ephemeral port)
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Explicit dataset name_id when the directory holds several (#35-3)
    #[arg(long)]
    dataset: Option<String>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let args = Args::parse();
    let db = GeneFoldDB::<LanceStorage>::spawn_with(args.repo_dir.clone(), args.dataset.as_deref())
        .await?;
    let (name_id, nrows, ncols) = db.identity();
    log::info!("loaded dataset {name_id} ({nrows} x {ncols})");

    let listener = TcpListener::bind((args.host.as_str(), args.port)).await?;
    let server = run_server(Arc::new(db), listener);
    tokio::select! {
        result = server => {
            result?;
        }
        _ = tokio::signal::ctrl_c() => {
            log::info!("ctrl-c: stopping");
        }
    }
    Ok(())
}
