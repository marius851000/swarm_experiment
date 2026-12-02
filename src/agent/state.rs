//! Per-agent persisted state: the conversation history and usage info.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::llm::types;

/// Everything persisted for one agent (`state/agents/<name>.json`).
///
/// The history never contains the system message — that is rebuilt from
/// swarm state (goal, roster, config) on every request, so the goal survives
/// compaction and restarts by construction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentState {
    pub name: String,
    pub history: Vec<Value>,
    /// `usage.prompt_tokens` from the last response (ground-truth context size).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_prompt_tokens: Option<usize>,
    #[serde(default)]
    pub updated_at: u64,
}

impl AgentState {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            history: Vec::new(),
            last_prompt_tokens: None,
            updated_at: 0,
        }
    }

    pub fn append(&mut self, msg: Value) {
        self.updated_at = now_secs();
        self.history.push(msg);
    }

    /// Fresh agents get a seed user message so the history is never empty
    /// (tools are always sent, so a bare system prompt would be odd).
    pub fn seed(name: impl Into<String>) -> Self {
        let mut s = Self::new(name);
        s.history.push(types::user_msg(
            "Begin. Your goal and workspace are described in the system prompt. \
             Start by orienting yourself (check /home/agent and /home/shared), then \
             take the first concrete step toward the goal.",
        ));
        s
    }

    /// `[system, ...history]` — the message array for a request, before
    /// pruning.
    pub fn request_messages(&self, system: &str) -> Vec<Value> {
        let mut v = Vec::with_capacity(self.history.len() + 1);
        v.push(types::system_msg(system));
        v.extend(self.history.iter().cloned());
        v
    }

    /// Repair invalid tool-call argument strings in the history (e.g. left
    /// behind by a generation truncated mid-argument). Servers such as
    /// llama.cpp reject the whole request otherwise. Returns the number of
    /// repaired arguments.
    pub fn sanitize_tool_args(&mut self) -> usize {
        types::sanitize_tool_args(&mut self.history)
    }

    /// Drop a trailing assistant `tool_calls` message whose `tool` results
    /// were not all persisted (a crash mid-tool-round). Without this, the
    /// next request would carry an assistant turn with missing results,
    /// which OpenAI-compatible endpoints reject.
    pub fn sanitize_trailing_incomplete(&mut self) {
        let Some(i) = self.history.iter().rposition(types::has_tool_calls) else {
            return;
        };
        let ids = self.history[i]
            .get("tool_calls")
            .and_then(|t| t.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|c| c.get("id").and_then(|v| v.as_str()).map(str::to_owned))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let got = self.history[i + 1..]
            .iter()
            .take_while(|m| types::role(m) == "tool")
            .filter(|m| {
                m.get("tool_call_id")
                    .and_then(|v| v.as_str())
                    .is_some_and(|id| ids.iter().any(|i| i == id))
            })
            .count();
        if got < ids.len() {
            tracing::warn!(
                agent = %self.name,
                results = got,
                expected = ids.len(),
                "dropping incomplete trailing tool-call round from loaded history"
            );
            self.history.truncate(i);
        }
    }
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
