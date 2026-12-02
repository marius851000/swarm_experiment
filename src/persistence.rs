//! Atomic state persistence.
//!
//! Every state file is written as `<file>.tmp.<pid>` in the same directory,
//! fsync'd, then `rename()`'d over the target. `rename` within one filesystem
//! is atomic on POSIX, so a crash mid-save leaves either the old or the new
//! file — never a torn one.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::Serialize;
use tokio::io::AsyncWriteExt;

use crate::agent::AgentState;
use crate::scheduler::Tier;

/// Schema version of the on-disk state layout.
pub const STATE_VERSION: u32 = 1;

/// Roster + goal + hierarchy metadata, stored in `<dir>/state/swarm.json`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SwarmState {
    pub version: u32,
    pub goal: String,
    /// Agent names, in creation (registry) order. Roots come first.
    pub agents: Vec<String>,
    /// Per-agent hierarchy metadata. `#[serde(default)]`: pre-§16 state
    /// files load as all-roots with no metadata.
    #[serde(default)]
    pub agents_meta: HashMap<String, AgentMeta>,
    /// Pending scheduled messages, with absolute fire times (epoch seconds).
    #[serde(default)]
    pub timers: Vec<Timer>,
    /// Recurring reminders (`add_regular_reminder` tool), with absolute next
    /// fire times (epoch seconds). `#[serde(default)]`: pre-reminder state
    /// files load with none.
    #[serde(default)]
    pub reminders: Vec<RegularReminder>,
    /// Volatile-looking but persisted priority tiers, so a restart keeps
    /// yielded/high agents in their tier. `#[serde(default)]`: pre-tier
    /// state files load as all-NORMAL.
    #[serde(default)]
    pub tiers: HashMap<String, Tier>,
}

/// Hierarchy metadata for one agent (roots: `parent = None`, `depth = 0`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AgentMeta {
    /// Immediate parent's name; `None` for a root agent.
    pub parent: Option<String>,
    /// Distance from a root: roots are 0, children = parent's depth + 1.
    pub depth: u32,
    /// Creation timestamp (epoch seconds); doubles as scheduler order key.
    pub created: u64,
    /// Sub-agent paused after bailing (waiting for a message from its parent).
    pub paused: bool,
}

/// A scheduled message waiting to fire (`schedule_message` tool).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Timer {
    /// Absolute fire time in epoch seconds.
    pub fire_at: u64,
    /// Sender (may equal `to` for self-reminders).
    pub from: String,
    /// Recipient.
    pub to: String,
    /// Message text.
    pub text: String,
}

/// A recurring reminder (`add_regular_reminder` tool): delivers `text` from
/// `from` to itself every `interval_secs`, starting at `next_fire_at`.
/// Identified by `name` (unique per sender) for deletion / replacement.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RegularReminder {
    /// Caller-chosen name, unique per sender; delete key.
    pub name: String,
    /// Next fire time in epoch seconds (advanced by `interval_secs` after
    /// each fire; catch-up skips missed fires after downtime).
    pub next_fire_at: u64,
    /// Interval between fires in seconds.
    pub interval_secs: u64,
    /// Owner; reminders are always delivered to self.
    pub from: String,
    /// Message text delivered on every fire.
    pub text: String,
}

/// All persisted state for one agent.
pub type PersistedAgent = AgentState;

/// Filesystem access for the state tree under `<dir>`.
#[derive(Debug, Clone)]
pub struct Store {
    /// The `--dir` root.
    dir: PathBuf,
}

impl Store {
    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    pub fn root(&self) -> &Path {
        &self.dir
    }

    /// `<dir>/state`
    pub fn state_dir(&self) -> PathBuf {
        self.dir.join("state")
    }

    /// `<dir>/state/agents`
    pub fn agent_state_dir(&self) -> PathBuf {
        self.state_dir().join("agents")
    }

    /// `<dir>/state/inboxes`
    pub fn inbox_dir(&self) -> PathBuf {
        self.state_dir().join("inboxes")
    }

    /// `<dir>/agents/<name>` — an agent's personal workspace.
    pub fn agent_home(&self, name: &str) -> PathBuf {
        self.dir.join("agents").join(name)
    }

    /// `<dir>/shared`
    pub fn shared(&self) -> PathBuf {
        self.dir.join("shared")
    }

    /// `<dir>/logs` — per-agent append-only activity logs (markdown).
    pub fn log_dir(&self) -> PathBuf {
        self.dir.join("logs")
    }

    /// `<dir>/logs/status.txt` — scheduler status, overwritten every second.
    pub fn status_path(&self) -> PathBuf {
        self.log_dir().join("status.txt")
    }

    /// `<dir>/user` — the human user's file relay (see `crate::user`).
    pub fn user_dir(&self) -> PathBuf {
        self.dir.join("user")
    }

    /// `<dir>/user/input.txt` — the user writes one line per message here.
    pub fn user_input_path(&self) -> PathBuf {
        self.user_dir().join("input.txt")
    }

    /// `<dir>/user/output.md` — user messages + agent replies, append-only.
    pub fn user_output_path(&self) -> PathBuf {
        self.user_dir().join("output.md")
    }

    pub fn swarm_path(&self) -> PathBuf {
        self.state_dir().join("swarm.json")
    }

    pub fn agent_path(&self, name: &str) -> PathBuf {
        self.agent_state_dir().join(format!("{name}.json"))
    }

    pub fn inbox_path(&self, name: &str) -> PathBuf {
        self.inbox_dir().join(format!("{name}.jsonl"))
    }

    /// Create the full directory tree (workspaces + state subdirs).
    pub async fn create_layout(&self, agent_names: &[String]) -> std::io::Result<()> {
        for name in agent_names {
            tokio::fs::create_dir_all(self.agent_home(name)).await?;
        }
        tokio::fs::create_dir_all(self.shared()).await?;
        tokio::fs::create_dir_all(self.log_dir()).await?;
        tokio::fs::create_dir_all(self.user_dir()).await?;
        tokio::fs::create_dir_all(self.agent_state_dir()).await?;
        tokio::fs::create_dir_all(self.inbox_dir()).await?;
        Ok(())
    }

    pub async fn load_swarm(&self) -> std::io::Result<Option<SwarmState>> {
        read_json(&self.swarm_path()).await
    }

    pub async fn save_swarm(&self, state: &SwarmState) -> std::io::Result<()> {
        atomic_write_json(&self.swarm_path(), state).await
    }

    pub async fn load_agent(&self, name: &str) -> std::io::Result<Option<AgentState>> {
        read_json(&self.agent_path(name)).await
    }

    pub async fn save_agent(&self, state: &AgentState) -> std::io::Result<()> {
        atomic_write_json(&self.agent_path(&state.name), state).await
    }
}

/// Write `data` atomically to `path` (tmp file + fsync + rename).
pub async fn atomic_write(path: &Path, data: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let tmp = tmp_path_for(path);
    let mut file = tokio::fs::File::create(&tmp).await?;
    file.write_all(data).await?;
    file.flush().await?;
    file.sync_all().await?;
    drop(file);
    tokio::fs::rename(&tmp, path).await?;
    // Best effort: fsync the directory so the rename itself is durable.
    if let Some(parent) = path.parent() {
        let _ = fsync_dir(parent).await;
    }
    Ok(())
}

/// Serialize `value` to JSON and write it atomically.
pub async fn atomic_write_json<T: Serialize>(path: &Path, value: &T) -> std::io::Result<()> {
    let data = serde_json::to_vec(value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    atomic_write(path, &data).await
}

/// Read a JSON file; missing file → `Ok(None)`.
pub async fn read_json<T: DeserializeOwned>(path: &Path) -> std::io::Result<Option<T>> {
    match tokio::fs::read(path).await {
        Ok(data) => {
            let value = serde_json::from_slice(&data)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
            Ok(Some(value))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

fn tmp_path_for(path: &Path) -> PathBuf {
    // Unique per write: two concurrent saves of the same file must not
    // share a tmp path (interleaved writes would publish a torn file).
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut tmp = path.to_path_buf();
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".into());
    tmp.set_file_name(format!(
        "{}.tmp.{}.{}",
        file_name,
        std::process::id(),
        seq
    ));
    tmp
}

/// Fsync a directory (Linux: opening a dir read-only yields an fsyncable fd).
async fn fsync_dir(dir: &Path) -> std::io::Result<()> {
    let file = tokio::fs::File::open(dir).await?;
    file.sync_all().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm;

    fn tmp_root(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "swarm-persist-{}-{}-{}",
            std::process::id(),
            std::thread::current()
                .name()
                .unwrap_or("thread")
                .replace(' ', "_"),
            label
        ))
    }

    #[tokio::test]
    async fn atomic_write_roundtrip() {
        let dir = tmp_root("roundtrip");
        let path = dir.join("sub/file.json");
        atomic_write_json(&path, &serde_json::json!({"a": [1, 2, 3]})).await.unwrap();
        let back: serde_json::Value = read_json(&path).await.unwrap().unwrap();
        assert_eq!(back["a"], serde_json::json!([1, 2, 3]));
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn atomic_write_replaces_existing_without_tear() {
        let dir = tmp_root("replace");
        let path = dir.join("f.json");
        atomic_write(&path, b"original, much longer content").await.unwrap();
        // Simulate a "torn" target, then atomically replace it.
        atomic_write(&path, b"short").await.unwrap();
        let data = tokio::fs::read(&path).await.unwrap();
        assert_eq!(data, b"short");
        // No tmp file left behind.
        let leftover = std::fs::read_dir(&dir).unwrap();
        for entry in leftover {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(!name.contains(".tmp."), "leftover tmp file: {name}");
        }
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn read_json_missing_file_is_none() {
        let dir = tmp_root("missing");
        let path = dir.join("nope.json");
        let r = read_json::<serde_json::Value>(&path).await.unwrap();
        assert!(r.is_none());
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn swarm_state_roundtrip() {
        let dir = tmp_root("swarm");
        let store = Store::new(dir.clone());
        let state = SwarmState {
            version: STATE_VERSION,
            goal: "build the thing".into(),
            agents: vec!["a".into(), "b".into()],
            agents_meta: HashMap::from([
                (
                    "a".to_string(),
                    AgentMeta {
                        parent: None,
                        depth: 0,
                        created: 100,
                        paused: false,
                    },
                ),
                (
                    "a-1".to_string(),
                    AgentMeta {
                        parent: Some("a".to_string()),
                        depth: 1,
                        created: 101,
                        paused: true,
                    },
                ),
            ]),
            timers: vec![Timer {
                fire_at: 999,
                from: "a".into(),
                to: "b".into(),
                text: "later".into(),
            }],
            reminders: vec![RegularReminder {
                name: "check-ci".into(),
                next_fire_at: 1234,
                interval_secs: 300,
                from: "a".into(),
                text: "check ci".into(),
            }],
            tiers: HashMap::from([
                ("a".to_string(), Tier::Yielded),
                ("b".to_string(), Tier::High),
            ]),
        };
        store.save_swarm(&state).await.unwrap();
        let loaded = store.load_swarm().await.unwrap().unwrap();
        assert_eq!(loaded.version, STATE_VERSION);
        assert_eq!(loaded.goal, "build the thing");
        assert_eq!(loaded.agents, vec!["a".to_string(), "b".to_string()]);
        let meta_a1 = loaded.agents_meta.get("a-1").unwrap();
        assert_eq!(meta_a1.parent.as_deref(), Some("a"));
        assert_eq!(meta_a1.depth, 1);
        assert!(meta_a1.paused);
        assert_eq!(loaded.timers.len(), 1);
        assert_eq!(loaded.timers[0].to, "b");
        assert_eq!(loaded.reminders.len(), 1);
        assert_eq!(loaded.reminders[0].name, "check-ci");
        assert_eq!(loaded.reminders[0].interval_secs, 300);
        assert_eq!(loaded.reminders[0].next_fire_at, 1234);
        assert_eq!(loaded.tiers.get("a"), Some(&Tier::Yielded));
        assert_eq!(loaded.tiers.get("b"), Some(&Tier::High));
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    /// Old state files (no `tiers` key) still load, as all-NORMAL.
    #[tokio::test]
    async fn pre_tier_state_file_loads() {
        let dir = tmp_root("pretier");
        tokio::fs::create_dir_all(&dir).await.unwrap();
        let path = dir.join("swarm.json");
        tokio::fs::write(
            &path,
            r#"{"version":1,"goal":"g","agents":["agent-0"],"agents_meta":{},"timers":[]}"#,
        )
        .await
        .unwrap();
        let loaded: SwarmState = read_json(&path).await.unwrap().unwrap();
        assert!(loaded.tiers.is_empty());
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn pre_v16_swarm_state_still_loads() {
        // A state file written before §16 (no agents_meta/timers keys) must
        // deserialize with defaults so old .testswarm dirs keep working.
        let dir = tmp_root("legacy");
        let path = dir.join("state/swarm.json");
        let legacy = serde_json::json!({
            "version": 1,
            "goal": "old goal",
            "agents": ["agent-0", "agent-1"],
        });
        atomic_write_json(&path, &legacy).await.unwrap();
        let loaded: SwarmState = read_json(&path).await.unwrap().unwrap();
        assert_eq!(loaded.goal, "old goal");
        assert_eq!(loaded.agents.len(), 2);
        assert!(loaded.agents_meta.is_empty());
        assert!(loaded.timers.is_empty());
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn agent_state_roundtrip() {
        let dir = tmp_root("agent");
        let store = Store::new(dir.clone());
        let mut agent = AgentState::new("agent-0");
        agent.history.push(llm::user_msg("hello"));
        agent.last_prompt_tokens = Some(42);
        store.save_agent(&agent).await.unwrap();
        let loaded = store.load_agent("agent-0").await.unwrap().unwrap();
        assert_eq!(loaded.name, "agent-0");
        assert_eq!(loaded.last_prompt_tokens, Some(42));
        assert_eq!(loaded.history.len(), 1);
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }
}
