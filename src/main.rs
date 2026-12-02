//! Binary entry point: CLI parsing, logging setup, tokio runtime, signal
//! handling. All swarm logic lives in the `swarm` library crate.

use std::process::ExitCode;

use clap::Parser;
use swarm::config::{Cli, Config};
use swarm::swarm::Swarm;

fn main() -> ExitCode {
    let cli = Cli::parse();

    // Install the subscriber before `Config::from_cli`, which may warn.
    let level = match cli.log_level.to_ascii_lowercase().as_str() {
        "trace" => tracing::Level::TRACE,
        "debug" => tracing::Level::DEBUG,
        "info" => tracing::Level::INFO,
        "warn" => tracing::Level::WARN,
        "error" => tracing::Level::ERROR,
        other => {
            eprintln!("warning: unknown --log-level {other:?}, using info");
            tracing::Level::INFO
        }
    };
    tracing_subscriber::fmt()
        .with_max_level(level)
        .init();

    let cfg = match Config::from_cli(cli) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    // Build the runtime manually (and drop it on the way out) so a second
    // Ctrl-C during shutdown cannot panic inside the `#[tokio::main]`
    // double-drop path.
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("error: failed to build async runtime: {e}");
            return ExitCode::from(1);
        }
    };

    let code = runtime.block_on(async {
        let sw = match Swarm::start(cfg).await {
            Ok(sw) => sw,
            Err(e) => {
                tracing::error!(error = %e, "failed to start swarm");
                return 1;
            }
        };
        tracing::info!("swarm is running; press Ctrl-C to stop");

        // Wait for the first SIGINT or SIGTERM.
        let mut sigint = match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
        {
            Ok(s) => s,
            Err(e) => {
                tracing::error!(%e, "failed to install SIGINT handler");
                return 1;
            }
        };
        let mut sigterm =
            match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                Ok(s) => s,
                Err(e) => {
                    tracing::error!(%e, "failed to install SIGTERM handler");
                    return 1;
                }
            };
        tokio::select! {
            _ = sigint.recv() => tracing::info!("SIGINT received — shutting down"),
            _ = sigterm.recv() => tracing::info!("SIGTERM received — shutting down"),
        }

        sw.shutdown().await;
        0
    });

    if code == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(code)
    }
}
