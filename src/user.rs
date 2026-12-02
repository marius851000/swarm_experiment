//! The human user's channel into the swarm, implemented as a file relay.
//!
//! The user is addressed by the reserved name `user`. Two files under
//! `--dir`:
//!
//! - `user/input.txt` — the user writes one line per message (a newline-terminated
//!   line = one message, broadcast to all ROOT agents). The file is cleared after
//!   each read. Detection is a 500 ms poll, so a line is relayed within ~0.5 s.
//! - `user/output.md` — append-only record: every user line and every
//!   agent→user reply, as `## <utc> · <sender>` sections.
//!
//! Root agents reach the user with `send_message` to `user`; those messages land in
//! the durable `state/inboxes/user.jsonl` (zero bus changes) and this relay
//! appends them to `output.md`. Agents cannot read `output.md`: replies to the
//! human are fire-and-forget from the agent's point of view. Sub-agents cannot
//! message the user at all (hierarchy rules).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use tokio::io::AsyncWriteExt;

use crate::core::Core;
use crate::messages::{MessageBus, MessageKind};
use crate::persistence::Store;
use crate::swarm::Shutdown;
use crate::time::now_utc;

/// The human user's reserved name.
pub const USER_NAME: &str = "user";

/// Poll interval for the user input file.
const POLL_INTERVAL: Duration = Duration::from_millis(500);

/// Header written once to a fresh `user/output.md`.
const OUTPUT_HEADER: &str = "# User channel\n\n\
Write a line to `user/input.txt` (one line = one message, broadcast to all root agents).\n\
The input file is cleared after each read.\n\
Root agents reply here via `send_message` to `user`.\n\n";

/// The file relay between the human user and the agent swarm.
pub struct UserRelay {
    input_path: PathBuf,
    output_path: PathBuf,
}

impl UserRelay {
    pub fn new(store: &Store) -> Self {
        Self {
            input_path: store.user_input_path(),
            output_path: store.user_output_path(),
        }
    }

    /// Run the relay until `shutdown` is triggered. The target set (root
    /// agents) is re-fetched every tick so dynamically spawned sub-agents
    /// never receive user broadcasts.
    pub async fn run(self, bus: Arc<MessageBus>, core: Arc<Core>, shutdown: Shutdown) {
        let user_dir = self
            .input_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        if let Err(e) = tokio::fs::create_dir_all(&user_dir).await {
            tracing::error!(dir = %user_dir.display(), %e, "cannot create user dir");
            return;
        }
        if tokio::fs::metadata(&self.output_path).await.is_err() {
            if let Err(e) = self.append_output(OUTPUT_HEADER).await {
                tracing::warn!(path = %self.output_path.display(), %e, "cannot write user channel header");
            }
        }
        tracing::info!(input = %self.input_path.display(), output = %self.output_path.display(), "user channel started");

        loop {
            if shutdown.triggered() {
                break;
            }
            let roots = core.roots().await;
            if let Err(e) = self.poll_once(&bus, &roots).await {
                tracing::warn!(%e, "user channel poll failed");
            }
            tokio::select! {
                _ = tokio::time::sleep(POLL_INTERVAL) => {}
                _ = shutdown.wait() => break,
            }
        }
        tracing::info!("user channel stopped");
    }

    /// One relay cycle: user input → agents (broadcasts), agents → user
    /// (output.md).
    async fn poll_once(&self, bus: &MessageBus, roster: &[String]) -> std::io::Result<()> {
        // 1) User → agents. Read the input file (missing file = no message);
        //    each non-empty line is one message.
        let data = match tokio::fs::read_to_string(&self.input_path).await {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(e),
        };
        let lines: Vec<&str> = data.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        if !lines.is_empty() {
            let mut out = String::new();
            for line in &lines {
                out.push_str(&format!("## {} · {}\n{}\n\n", now_utc(), USER_NAME, line));
                for agent in roster {
                    if let Err(e) = bus.send(USER_NAME, agent, MessageKind::Broadcast, line).await {
                        tracing::warn!(target = %agent, %e, "failed to relay user message to agent");
                    }
                }
            }
            self.append_output(&out).await?;
            // Clear after reading + relaying. Small race: a write that lands
            // between the read and this truncate is lost — accepted for a
            // line-based channel (the user can re-send).
            let mut f = tokio::fs::OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&self.input_path)
                .await?;
            f.flush().await?;
        }

        // 2) Agents → user. The user has a durable inbox like any agent
        //    (state/inboxes/user.jsonl); append everything to output.md.
        let msgs = bus.drain(USER_NAME).await?;
        if !msgs.is_empty() {
            let mut out = String::new();
            for m in &msgs {
                out.push_str(&format!("## {} · {}\n{}\n\n", now_utc(), m.from, m.text));
            }
            self.append_output(&out).await?;
        }
        Ok(())
    }

    /// Append-only write to `user/output.md` (no fsync: a crash may lose the
    /// tail, which is acceptable for a log).
    async fn append_output(&self, text: &str) -> std::io::Result<()> {
        if let Some(parent) = self.output_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let mut f = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.output_path)
            .await?;
        f.write_all(text.as_bytes()).await?;
        f.flush().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_root(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "swarm-user-{}-{}-{label}",
            std::process::id(),
            std::thread::current().name().unwrap_or("t").replace(' ', "_")
        ))
    }

    async fn setup(label: &str) -> (PathBuf, Store, MessageBus) {
        let dir = tmp_root(label);
        let _ = tokio::fs::remove_dir_all(&dir).await;
        let store = Store::new(dir.clone());
        let bus = MessageBus::new(Store::new(dir.clone()));
        (dir, store, bus)
    }

    #[tokio::test]
    async fn input_lines_are_relayed_as_broadcasts_and_cleared() {
        let (dir, store, bus) = setup("relay").await;
        let relay = UserRelay::new(&store);
        tokio::fs::create_dir_all(relay.input_path.parent().unwrap()).await.unwrap();
        tokio::fs::write(&relay.input_path, "hello swarm\n\nsecond line\n").await.unwrap();

        relay
            .poll_once(&bus, &["agent-0".into(), "agent-1".into()])
            .await
            .unwrap();

        // Both agents received both lines, from "user", as broadcasts.
        for agent in ["agent-0", "agent-1"] {
            let msgs = bus.drain(agent).await.unwrap();
            assert_eq!(msgs.len(), 2, "{agent} should have 2 messages");
            assert_eq!(msgs[0].from, USER_NAME);
            assert_eq!(msgs[0].kind, MessageKind::Broadcast);
            assert_eq!(msgs[0].text, "hello swarm");
            assert_eq!(msgs[1].text, "second line");
        }

        // Input file was cleared.
        let cleared = tokio::fs::read_to_string(&relay.input_path).await.unwrap();
        assert_eq!(cleared, "");

        // output.md records the user lines.
        let out = tokio::fs::read_to_string(&relay.output_path).await.unwrap();
        assert!(out.contains("· user"));
        assert!(out.contains("hello swarm"));
        assert!(out.contains("second line"));
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn agent_replies_are_appended_to_output() {
        let (dir, store, bus) = setup("replies").await;
        let relay = UserRelay::new(&store);

        bus.send("agent-0", USER_NAME, MessageKind::Personal, "hi user")
            .await
            .unwrap();
        relay.poll_once(&bus, &["agent-0".into()]).await.unwrap();

        let out = tokio::fs::read_to_string(&relay.output_path).await.unwrap();
        assert!(out.contains("· agent-0"));
        assert!(out.contains("hi user"));

        // The inbox is drained: a second poll appends nothing.
        let out_before = out;
        relay.poll_once(&bus, &["agent-0".into()]).await.unwrap();
        let out_after = tokio::fs::read_to_string(&relay.output_path).await.unwrap();
        assert_eq!(out_before, out_after);
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn missing_input_file_is_a_noop() {
        let (_dir, store, bus) = setup("noop").await;
        let relay = UserRelay::new(&store);
        relay
            .poll_once(&bus, &["agent-0".into()])
            .await
            .expect("poll with no input file must not fail");
        assert!(bus.drain("agent-0").await.unwrap().is_empty());
    }
}
