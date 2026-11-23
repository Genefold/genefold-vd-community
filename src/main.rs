use clap::Parser;
use std::process::ExitCode;
use tokio::runtime::Runtime;

use genefold_vd::cli::Cli;
use genefold_vd::cli::dispatch::dispatch;

fn main() -> ExitCode {
    // Initialise logging / env
    genefold_vd::init();

    // Parse CLI args (clap exits with code 2 on usage errors by itself).
    let args = Cli::parse();

    // Single multi-threaded Tokio runtime for the whole CLI
    let rt = Runtime::new().expect("failed to create Tokio runtime");

    match rt.block_on(dispatch(args.cmd)) {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::from(u8::try_from(e.exit_code()).unwrap_or(1))
        }
    }
}
