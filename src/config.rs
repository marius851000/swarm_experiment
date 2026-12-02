//! Runtime configuration. Everything comes from CLI args — no env vars.

use std::path::PathBuf;

use clap::Parser;

/// Run a swarm of parallel LLM agents on an OpenAI-compatible endpoint.
#[derive(Debug, Parser, Clone)]
#[command(name = "swarm", version, about = "A single executable running a swarm of parallel LLM agents")]
pub struct Cli {
    /// Number of agents to run.
    #[arg(long, value_parser = clap::value_parser!(usize))]
    pub agents: usize,

    /// Root directory: holds agent workspaces, the shared workspace, and state.
    /// Required; state is always persisted here and reloaded on restart.
    #[arg(long)]
    pub dir: PathBuf,

    /// Base URL of the OpenAI-compatible endpoint (must include /v1, no trailing slash).
    #[arg(long)]
    pub base_url: String,

    /// API key for the endpoint.
    #[arg(long)]
    pub api_key: String,

    /// Shared goal for the swarm. Required on a fresh start; on reload the
    /// stored goal wins.
    #[arg(long)]
    pub goal: Option<String>,

    /// Comma-separated agent names. Default: agent-0 … agent-N-1.
    #[arg(long, value_delimiter = ',')]
    pub names: Option<Vec<String>>,

    /// Model name sent to the endpoint.
    #[arg(long, default_value = "qwen3.8-27B")]
    pub model: String,

    /// Per-agent context window in tokens (used for compaction decisions).
    /// This is the context size of ONE agent's conversation, not the sum
    /// across agents: with llama.cpp, pass the server's per-slot size
    /// (`--ctx-size`), not the total (`--ctx-size * --parallel`).
    #[arg(long, default_value_t = 100000)]
    pub context_window: usize,

    /// Compact when prompt tokens exceed this fraction of the context window.
    #[arg(long, default_value_t = 0.75, value_parser = clap::value_parser!(f32))]
    pub compact_threshold: f32,

    /// Tool output cap in KiB (default 6).
    #[arg(long, default_value_t = 6, value_parser = clap::value_parser!(u64))]
    pub max_output_kb: u64,

    /// Cap on parallel LLM inference requests. No default (unlimited).
    /// Waiters are ordered by (priority tier, hierarchy depth, creation order).
    #[arg(long, value_parser = clap::value_parser!(usize))]
    pub max_parallel_inference: Option<usize>,

    /// Allow network access inside the command sandbox (default: blocked).
    #[arg(long)]
    pub sandbox_net: bool,

    /// Disable the sandbox. DEV ONLY — commands run as the current user.
    #[arg(long)]
    pub unsafe_no_sandbox: bool,

    /// Log level: trace, debug, info, warn, error.
    #[arg(long, default_value = "info")]
    pub log_level: String,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub agents: usize,
    pub dir: PathBuf,
    pub base_url: String,
    pub api_key: String,
    pub goal: Option<String>,
    pub names: Option<Vec<String>>,
    pub model: String,
    pub context_window: usize,
    /// Prompt-token threshold above which auto-compaction triggers.
    pub compact_threshold_tokens: usize,
    pub max_output_bytes: usize,
    /// None = unlimited parallel inference; Some(n) = at most n concurrent
    /// LLM requests across all agents.
    pub max_parallel_inference: Option<usize>,
    pub sandbox_net: bool,
    pub unsafe_no_sandbox: bool,
    pub log_level: String,
}

impl Config {
    pub fn from_cli(cli: Cli) -> Result<Self, String> {
        if cli.agents == 0 {
            return Err("--agents must be at least 1".into());
        }
        if cli.max_output_kb == 0 || cli.max_output_kb > 1024 {
            return Err("--max-output-kb must be between 1 and 1024".into());
        }
        if !(0.0 < cli.compact_threshold && cli.compact_threshold < 1.0) {
            return Err("--compact-threshold must be between 0 and 1 (exclusive)".into());
        }
        if cli.max_parallel_inference == Some(0) {
            return Err("--max-parallel-inference must be at least 1 (or omitted)".into());
        }
        let base_url = cli.base_url.trim_end_matches('/').to_string();
        if !base_url.ends_with("/v1") {
            tracing::warn!(
                "base-url {base_url} does not end in /v1; if requests 404, check the endpoint path"
            );
        }
        let compact_threshold_tokens =
            (cli.context_window as f64 * cli.compact_threshold as f64) as usize;
        Ok(Self {
            agents: cli.agents,
            dir: cli.dir,
            base_url,
            api_key: cli.api_key,
            goal: cli.goal,
            names: cli.names,
            model: cli.model,
            context_window: cli.context_window,
            compact_threshold_tokens,
            max_output_bytes: (cli.max_output_kb as usize) * 1024,
            max_parallel_inference: cli.max_parallel_inference,
            sandbox_net: cli.sandbox_net,
            unsafe_no_sandbox: cli.unsafe_no_sandbox,
            log_level: cli.log_level,
        })
    }

    /// Parse a log-level string into a tracing level (case-insensitive).
    pub fn tracing_level(&self) -> tracing::Level {
        match self.log_level.to_ascii_lowercase().as_str() {
            "trace" => tracing::Level::TRACE,
            "debug" => tracing::Level::DEBUG,
            "info" => tracing::Level::INFO,
            "warn" => tracing::Level::WARN,
            "error" => tracing::Level::ERROR,
            other => {
                tracing::warn!("unknown log level {other:?}, using info");
                tracing::Level::INFO
            }
        }
    }
}
