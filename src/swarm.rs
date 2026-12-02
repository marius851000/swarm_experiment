//! Swarm orchestration: core (roster/goal/hierarchy) load-or-create, sandbox
//! probe, agent spawning, the scheduled-message timer tick, the periodic
//! `logs/status.txt` debug snapshot, and graceful shutdown.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::task::JoinHandle;

use crate::agent::{run, Agent, AgentLog, AgentState, RESTARTED_NOTICE};
use crate::config::Config;
use crate::core::{AgentStatus, Core};
use crate::llm::{types, LlmClient};
use crate::messages::{MessageBus, MessageKind};
use crate::persistence::{atomic_write, Store};
use crate::scheduler::Scheduler;
use crate::sandbox;
use crate::time::{now_epoch, now_utc};
use crate::user::{UserRelay, USER_NAME};

/// Cooperative + abortive shutdown signal, handed to every agent task.
///
/// Level-triggered: `triggered()` reads a flag that is set before the
/// watch notification is sent, so a fresh subscriber can never miss it
/// (all subscribers are created in `Swarm::start`, before `shutdown()`
/// can be called). `wait()` resolves as soon as shutdown begins — and
/// dropping the last `Sender` (i.e. the `SwarmHandle`) also wakes everyone.
#[derive(Clone)]
pub struct Shutdown {
    flag: Arc<AtomicBool>,
    rx: tokio::sync::watch::Receiver<()>,
}

impl Shutdown {
    fn new(flag: Arc<AtomicBool>, tx: &tokio::sync::watch::Sender<()>) -> Self {
        Self {
            flag,
            rx: tx.subscribe(),
        }
    }

    /// Whether a shutdown has been requested.
    pub fn triggered(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }

    /// Wait until a shutdown is requested (returns immediately if it
    /// already was, or if the swarm handle was dropped).
    pub async fn wait(&self) {
        loop {
            if self.triggered() {
                return;
            }
            let mut rx = self.rx.clone();
            if rx.changed().await.is_err() {
                // All senders dropped: the SwarmHandle is gone, so the
                // process is going away. Treat as shutdown.
                return;
            }
        }
    }
}

/// Handle to a running swarm.
pub struct SwarmHandle {
    shutdown: Arc<AtomicBool>,
    tx: tokio::sync::watch::Sender<()>,
    core: Arc<Core>,
    /// Static tasks: root agents, the user relay, the timer tick — each with
    /// a display name. Dynamically spawned sub-agents register their handles
    /// in the core instead.
    handles: Vec<(String, JoinHandle<()>)>,
}

impl SwarmHandle {
    /// Stop all agents fast: in-flight LLM requests and tool executions
    /// are aborted immediately (a lost response is acceptable), each agent
    /// saves its state once, and the tasks are dropped after a short
    /// deadline as a backstop.
    pub async fn shutdown(mut self) {
        tracing::info!("shutting down swarm (aborting in-flight work)");
        self.shutdown.store(true, Ordering::Relaxed);
        let _ = self.tx.send(());
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let mut handles = std::mem::take(&mut self.handles);
        handles.extend(self.core.drain_handles());
        for (name, handle) in handles {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                tracing::warn!(agent = %name, "shutdown deadline reached; not waiting further");
                break;
            }
            match tokio::time::timeout(remaining, handle).await {
                Ok(Ok(())) => tracing::info!(agent = %name, "agent stopped"),
                Ok(Err(e)) => tracing::warn!(agent = %name, error = %e, "agent task panicked"),
                Err(_) => tracing::warn!(agent = %name, "agent did not stop before the deadline"),
            }
        }
    }
}

/// Swarm coordinator.
pub struct Swarm;

impl Swarm {
    /// Load (or freshly create) the core, create the directory layout,
    /// probe the sandbox, and spawn one task per root agent plus the user
    /// relay and the timer tick.
    pub async fn start(cfg: Config) -> Result<SwarmHandle> {
        let store = Arc::new(Store::new(cfg.dir.clone()));
        let core = Core::load(cfg.agents, &cfg.names, &cfg.goal, store.clone())
            .await
            .map_err(anyhow::Error::msg)?;
        let roster = core.roster().await;
        if roster.iter().any(|n| n == USER_NAME) {
            anyhow::bail!(
                "the name \"user\" is reserved for the human channel and cannot be an agent name; \
                 it was found in the state under {} — edit the saved state and rename that agent",
                cfg.dir.display()
            );
        }
        store
            .create_layout(&roster)
            .await
            .with_context(|| format!("creating directory layout under {}", cfg.dir.display()))?;

        let tpl = sandbox::probe(!cfg.unsafe_no_sandbox, cfg.sandbox_net)
            .await
            .map_err(anyhow::Error::msg)?;

        let client = Arc::new(LlmClient::new(&cfg.base_url, &cfg.api_key, &cfg.model));
        let bus = Arc::new(MessageBus::new(Store::new(cfg.dir.clone())));
        let sched = Scheduler::new(cfg.max_parallel_inference);
        // Tier changes must re-sort the live wait queue (see `update_key`).
        core.set_scheduler(sched.clone());
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let (shutdown_tx, _) = tokio::sync::watch::channel(());

        let mut handles = Vec::with_capacity(roster.len() + 2);
        for name in &roster {
            let log = Arc::new(AgentLog::new(&store, name));
            let state = match store.load_agent(name).await.context("loading agent state")? {
                Some(mut s) => {
                    s.sanitize_trailing_incomplete();
                    // Self-heal histories poisoned by a truncated generation
                    // (invalid tool-call argument strings that the server
                    // would reject on every request).
                    let fixed = s.sanitize_tool_args();
                    if fixed > 0 {
                        tracing::warn!(
                            agent = %name,
                            repaired = fixed,
                            "repaired malformed tool-call arguments in loaded history"
                        );
                    }
                    // Restart notice: an agent that was mid-task when the
                    // process died must learn that its in-flight work was
                    // likely killed. Paused agents are deliberately parked
                    // and stay untouched. This is a plain history append —
                    // no bus delivery, so it does NOT raise the agent's
                    // priority or clear its yielded tier.
                    if !core.is_paused(name).await {
                        s.append(types::user_msg(RESTARTED_NOTICE));
                        if let Err(e) = store.save_agent(&s).await {
                            tracing::error!(agent = %name, %e, "failed to save restart notice");
                        }
                        log
                            .event("swarm restarted; restart notice appended to history")
                            .await;
                    }
                    s
                }
                None => AgentState::seed(name.clone()),
            };
            let agent = Arc::new(Agent {
                name: name.clone(),
                core: core.clone(),
                sched: sched.clone(),
                client: client.clone(),
                bus: bus.clone(),
                sandbox: sandbox::Sandbox {
                    tpl: tpl.clone(),
                    agent_home: store.agent_home(name),
                    shared: store.shared(),
                },
                store: store.clone(),
                context_window: cfg.context_window,
                compact_threshold_tokens: cfg.compact_threshold_tokens,
                max_output_bytes: cfg.max_output_bytes,
                shutdown: Shutdown::new(shutdown_flag.clone(), &shutdown_tx),
                log,
            });
            // Subscribed before `shutdown()` can run: no missed wakeups.
            let shutdown = Shutdown::new(shutdown_flag.clone(), &shutdown_tx);
            tracing::info!(agent = %name, history_len = state.history.len(), "spawning agent");
            // Root handles live ONLY here (not in the core) so shutdown
            // waits for each exactly once.
            handles.push((name.clone(), tokio::spawn(run(agent, state, shutdown))));
        }

        // The human user's file relay (input file → root broadcasts; agent
        // replies → output.md). See `user` module.
        let relay_shutdown = Shutdown::new(shutdown_flag.clone(), &shutdown_tx);
        handles.push((
            USER_NAME.to_string(),
            tokio::spawn(UserRelay::new(store.as_ref()).run(bus.clone(), core.clone(), relay_shutdown)),
        ));

        // Scheduled-message delivery (also fires timers that came due while
        // the swarm was down, on the first tick).
        let timer_shutdown = Shutdown::new(shutdown_flag.clone(), &shutdown_tx);
        handles.push((
            "timers".to_string(),
            tokio::spawn(timer_tick(core.clone(), bus.clone(), timer_shutdown)),
        ));

        // Debug aid: overwrite `logs/status.txt` every second with a
        // depth-indented tree of every agent's scheduling status.
        let status_shutdown = Shutdown::new(shutdown_flag.clone(), &shutdown_tx);
        handles.push((
            "status".to_string(),
            tokio::spawn(status_tick(store.clone(), core.clone(), status_shutdown)),
        ));

        Ok(SwarmHandle {
            shutdown: shutdown_flag,
            tx: shutdown_tx,
            core,
            handles,
        })
    }
}

/// Deliver due scheduled messages every second until shutdown. The first
/// tick immediately fires anything that came due while the swarm was down.
async fn timer_tick(core: Arc<Core>, bus: Arc<MessageBus>, shutdown: Shutdown) {
    loop {
        for t in core
            .fire_due(now_epoch())
            .await
            .into_iter()
            .chain(core.fire_due_reminders(now_epoch()).await)
        {
            tracing::info!(from = %t.from, to = %t.to, "scheduled message due; delivering");
            if let Err(e) = bus.send(&t.from, &t.to, MessageKind::Personal, &t.text).await {
                tracing::error!(from = %t.from, to = %t.to, %e, "scheduled message delivery failed");
            }
            core.on_message_received(&t.to).await;
        }
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_secs(1)) => {}
            _ = shutdown.wait() => return,
        }
    }
}

/// Overwrite `<dir>/logs/status.txt` every second with a depth-indented
/// tree of every agent's scheduling status (debug aid). Atomic write, so a
/// reader never sees a torn file.
async fn status_tick(store: Arc<Store>, core: Arc<Core>, shutdown: Shutdown) {
    let path = store.status_path();
    loop {
        let snapshot = core.status_snapshot().await;
        let body = render_status(&snapshot);
        if let Err(e) = atomic_write(&path, body.as_bytes()).await {
            tracing::warn!(error = %e, "failed to write status.txt");
        }
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_secs(1)) => {}
            _ = shutdown.wait() => return,
        }
    }
}

/// Render the status tree: one line per agent, indented one tab per depth
/// level, columns `name / role / tier` plus `RUNNING` for agents currently
/// executing a turn and `PAUSED` for bailed sub-agents. Orphans (parent
/// missing from the roster) are appended at the end so no agent is ever
/// dropped from the report.
fn render_status(snapshot: &[AgentStatus]) -> String {
    let mut children: HashMap<&str, Vec<&AgentStatus>> = HashMap::new();
    let mut roots: Vec<&AgentStatus> = Vec::new();
    for s in snapshot {
        match s.parent.as_deref() {
            Some(p) => children.entry(p).or_default().push(s),
            None => roots.push(s),
        }
    }

    let mut out = format!(
        "# swarm status — {} ({} agents)\n",
        now_utc(),
        snapshot.len()
    );
    let mut visited: Vec<&str> = Vec::new();
    for root in &roots {
        walk_status(&mut out, root, &children, &mut visited);
    }
    // Defensive: any agent whose parent is absent from the snapshot (or part
    // of a cycle) would be skipped by the DFS above — list it unindented.
    for s in snapshot {
        if !visited.contains(&s.name.as_str()) {
            out.push_str(&format!("{}\tORPHAN\t{}", s.name, s.tier.as_str()));
            if s.running {
                out.push_str("\tRUNNING");
            }
            if s.paused {
                out.push_str("\tPAUSED");
            }
            out.push('\n');
        }
    }
    out
}

fn walk_status<'a>(
    out: &mut String,
    s: &'a AgentStatus,
    children: &HashMap<&str, Vec<&'a AgentStatus>>,
    visited: &mut Vec<&'a str>,
) {
    if visited.contains(&s.name.as_str()) {
        return; // cycle guard
    }
    visited.push(&s.name);
    let indent = "\t".repeat(s.depth as usize);
    let role = if s.parent.is_none() { "root" } else { "sub" };
    out.push_str(&format!(
        "{}{}\t{}\t{}",
        indent, s.name, role, s.tier.as_str()
    ));
    if s.running {
        out.push_str("\tRUNNING");
    }
    if s.paused {
        out.push_str("\tPAUSED");
    }
    out.push('\n');
    if let Some(kids) = children.get(s.name.as_str()) {
        for kid in kids {
            walk_status(out, kid, children, visited);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::Tier;

    fn st(
        name: &str,
        parent: Option<&str>,
        depth: u32,
        tier: Tier,
        paused: bool,
        running: bool,
    ) -> AgentStatus {
        AgentStatus {
            name: name.to_string(),
            parent: parent.map(|p| p.to_string()),
            depth,
            tier,
            paused,
            running,
        }
    }

    #[test]
    fn status_tree_indents_by_depth() {
        let snapshot = vec![
            st("agent-0", None, 0, Tier::Normal, false, true),
            st("agent-0-1", Some("agent-0"), 1, Tier::Yielded, false, false),
            st("agent-0-1-1", Some("agent-0-1"), 2, Tier::High, false, true),
            st("agent-1", None, 0, Tier::High, false, false),
            st("agent-1-1", Some("agent-1"), 1, Tier::Normal, true, false),
        ];
        let out = render_status(&snapshot);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 6, "header + 5 agents\n{out}");
        assert!(lines[0].starts_with("# swarm status"), "{out}");
        assert_eq!(lines[1], "agent-0\troot\tnormal\tRUNNING");
        assert_eq!(lines[2], "\tagent-0-1\tsub\tyielded");
        assert_eq!(lines[3], "\t\tagent-0-1-1\tsub\thigh\tRUNNING");
        assert_eq!(lines[4], "agent-1\troot\thigh");
        assert_eq!(lines[5], "\tagent-1-1\tsub\tnormal\tPAUSED");
    }

    #[test]
    fn status_orphans_are_listed() {
        let snapshot = vec![
            st("agent-0", None, 0, Tier::Normal, false, false),
            // Parent not in the snapshot: must still appear.
            st("agent-0-9", Some("agent-0-missing"), 1, Tier::Normal, false, true),
        ];
        let out = render_status(&snapshot);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 3, "{out}");
        assert_eq!(lines[1], "agent-0\troot\tnormal");
        assert_eq!(lines[2], "agent-0-9\tORPHAN\tnormal\tRUNNING");
    }
}
