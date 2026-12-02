//! Per-agent, append-only activity log in markdown.
//!
//! `<dir>/logs/<name>.md` is a human-readable record of what each agent did
//! received: incoming swarm messages, LLM responses (including reasoning),
//! tool calls and their full results, compactions, and errors. It lives outside the agent's sandboxed home, so agents cannot
//! tamper with it. Each agent is the sole writer of its own file, so no
//! locking is needed. The file survives restarts and is appended to across
//! runs (one `## … run started` section per process lifetime).
//!
//! Writes are append-only (O_APPEND) and not fsync'd: a crash may lose the
//! tail of the log, which is acceptable for a log.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use tokio::io::AsyncWriteExt;

use crate::llm::StreamSink;
use crate::messages::InboxMessage;
use crate::persistence::Store;
use crate::time::now_utc;

pub struct AgentLog {
    path: PathBuf,
    name: String,
}

impl AgentLog {
    pub fn new(store: &Store, name: &str) -> Self {
        Self {
            path: store.log_dir().join(format!("{name}.md")),
            name: name.to_string(),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// `# <name>` header (only for a fresh file) + a `## … run started` section.
    /// The tail is repaired first, fixing damage from an unclean exit.
    pub async fn run_started(&self, history_len: usize) {
        self.repair_tail().await;
        let mut text = String::new();
        if tokio::fs::metadata(&self.path).await.is_err() {
            text.push_str(&format!("# {}\n\n", self.name));
        }
        text.push_str(&format!(
            "## {} — run started (history: {history_len} message(s))\n\n",
            now_utc()
        ));
        self.append(&text).await;
    }

    /// One section per received message (personal or broadcast).
    pub async fn incoming(&self, msgs: &[InboxMessage]) {
        let mut text = String::new();
        for m in msgs {
            text.push_str(&format!(
                "### {} — message received ({} from {})\n",
                now_utc(),
                m.kind.as_str(),
                m.from
            ));
            for line in m.text.lines() {
                text.push_str(&format!("> {line}\n"));
            }
            text.push('\n');
        }
        self.append(&text).await;
    }

    // The agent's response is logged live via `AgentLog::stream_section` as
    // the LLM streams; there is no post-hoc response entry.
    pub async fn tool_call(&self, name: &str, args: &str) {
        self.append(&format!(
            "### {} — tool call: `{name}`\n{}\n",
            now_utc(),
            fenced("json", args)
        ))
        .await;
    }

    pub async fn tool_result(&self, name: &str, result: &str) {
        self.append(&format!(
            "### {} — tool result: `{name}` ({} chars)\n{}\n",
            now_utc(),
            result.chars().count(),
            fenced("text", result)
        ))
        .await;
    }

    /// Logged when a compaction attempt begins (before the summarizer call).
    pub async fn compaction_started(&self, history_len: usize) {
        self.append(&format!(
            "### {} — compaction started ({history_len} messages in history)\n",
            now_utc()
        ))
        .await;
    }

    pub async fn compacted(&self, before: usize, after: usize) {
        self.append(&format!(
            "### {} — compacted history ({before} → {after} messages)\n\n",
            now_utc()
        ))
        .await;
    }

    /// Free-form event: errors, context-exceeded, shutdown, …
    pub async fn event(&self, what: &str) {
        self.append(&format!("### {} — {}\n\n", now_utc(), what)).await;
    }

    async fn append(&self, text: &str) {
        let path = self.path.clone();
        if let Err(e) = append_file(&path, text).await {
            tracing::warn!(path = %self.path.display(), %e, "activity log write failed");
        }
    }

    /// Synchronous append for the streaming sink: the LLM client invokes it
    /// between awaits, and each write is a tiny O_APPEND buffer.
    fn append_sync(&self, text: &str) {
        if let Err(e) = append_file_sync(&self.path, text) {
            tracing::warn!(path = %self.path.display(), %e, "activity log write failed");
        }
    }

    /// A streaming response section: deltas are appended as they arrive so
    /// the log shows the generation live. One section per HTTP attempt.
    pub fn stream_section(&self) -> StreamSection<'_> {
        StreamSection {
            log: self,
            details_open: false,
        }
    }

    /// Repairs damage from an unclean exit: a torn final line is truncated,
    /// an unclosed code fence gets its closer, an unclosed `<details>` block
    /// gets closed. Idempotent; a well-formed file is left untouched.
    pub async fn repair_tail(&self) {
        let Ok(bytes) = tokio::fs::read(&self.path).await else {
            return; // missing (fresh file) or unreadable: nothing to repair
        };
        let Some((keep, append)) = repair_plan(&bytes) else {
            return;
        };
        let Ok(file) = tokio::fs::OpenOptions::new()
            .write(true)
            .open(&self.path)
            .await
        else {
            return;
        };
        if file.set_len(keep as u64).await.is_ok() && !append.is_empty() {
            let _ = append_file(&self.path, &append).await;
        }
    }
}

/// A live-streamed response section. The reasoning block is opened lazily on
/// the first reasoning delta and closed when content starts or the section
/// ends, so the markdown stays valid even if the process dies mid-stream
/// (the next startup's `repair_tail` closes anything left open).
pub struct StreamSection<'a> {
    log: &'a AgentLog,
    details_open: bool,
}

impl StreamSink for StreamSection<'_> {
    fn started(&mut self, attempt: u32) {
        self.details_open = false;
        self.log.append_sync(&format!(
            "### {} — response (streaming, attempt {attempt})\n",
            now_utc()
        ));
    }

    fn reasoning(&mut self, delta: &str) {
        if !self.details_open {
            self.log
                .append_sync("\n<details><summary>reasoning</summary>\n\n");
            self.details_open = true;
        }
        self.log.append_sync(delta);
    }

    fn content(&mut self, delta: &str) {
        if self.details_open {
            self.log.append_sync("\n\n</details>\n");
            self.details_open = false;
        }
        self.log.append_sync(delta);
    }

    fn finished(&mut self, finish_reason: Option<&str>, prompt_tokens: Option<usize>) {
        if self.details_open {
            self.log.append_sync("\n\n</details>\n");
            self.details_open = false;
        }
        let tokens = prompt_tokens
            .map(|t| format!(", prompt: {t} tokens"))
            .unwrap_or_default();
        self.log.append_sync(&format!(
            "\n*(finish: {}{tokens})*\n\n",
            finish_reason.unwrap_or("unknown")
        ));
    }

    fn failed(&mut self, error: &str) {
        if self.details_open {
            self.log.append_sync("\n\n</details>\n");
            self.details_open = false;
        }
        let one_line = error.lines().collect::<Vec<_>>().join(" ");
        self.log
            .append_sync(&format!("\n*(stream failed: {one_line})*\n\n"));
    }
}

/// Computes the repair for a log file: `(kept_byte_len, text_to_append)`,
/// or `None` when the file is already well-formed.
fn repair_plan(bytes: &[u8]) -> Option<(usize, String)> {
    // 1. A torn final line (no trailing newline) is dropped.
    let cut = match bytes.last() {
        None => return None,
        Some(b'\n') => bytes.len(),
        Some(_) => bytes
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(0, |p| p + 1),
    };
    // Each write is valid UTF-8 and the cut is at a newline boundary, so the
    // kept prefix must parse; if it does not, the file is not ours — leave it.
    let Ok(text) = std::str::from_utf8(&bytes[..cut]) else {
        return None;
    };

    let mut append = String::new();

    // 2. Unclosed code fences: a line whose leading backtick run (≥3) is
    // followed by an info string opens a fence; a bare run closes the
    // innermost fence it is long enough to close (or opens one if none is
    // open). Close whatever remains, innermost first, with matching lengths.
    let mut open: Vec<usize> = Vec::new();
    for line in text.lines() {
        let run = line.bytes().take_while(|&b| b == b'`').count();
        if run < 3 {
            continue;
        }
        if line[run..].trim().is_empty() {
            if open.last().is_some_and(|&top| top <= run) {
                open.pop();
            } else {
                open.push(run);
            }
        } else {
            open.push(run);
        }
    }
    for run in open.into_iter().rev() {
        for _ in 0..run {
            append.push('`');
        }
        append.push('\n');
    }

    // 3. Unclosed <details> block.
    if text.matches("<details>").count() > text.matches("</details>").count() {
        append.push_str("</details>\n");
    }

    if append.is_empty() && cut == bytes.len() {
        None
    } else {
        Some((cut, append))
    }
}

async fn append_file(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .await?;
    file.write_all(text.as_bytes()).await?;
    file.flush().await
}

fn append_file_sync(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    file.write_all(text.as_bytes())?;
    file.flush()
}

/// Markdown code fence that cannot be broken by backticks in `inner` (the
/// fence is one tick longer than the longest run in the content).
fn fenced(lang: &str, inner: &str) -> String {
    let max_run = inner
        .bytes()
        .fold((0usize, 0usize), |(best, run), b| {
            if b == b'`' {
                (best.max(run + 1), run + 1)
            } else {
                (best, 0)
            }
        })
        .0;
    let fence = "`".repeat(max_run.saturating_add(1).max(3));
    format!("{fence}{lang}\n{inner}\n{fence}\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::messages::MessageKind;

    fn tmp_root(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "swarm-log-{}-{}-{label}",
            std::process::id(),
            std::thread::current().name().unwrap_or("thread").replace(' ', "_")
        ))
    }

    #[tokio::test]
    async fn log_appends_and_keeps_single_header() {
        let dir = tmp_root("append");
        let store = Store::new(dir.clone());
        let log = AgentLog::new(&store, "agent-0");
        log.run_started(1).await;
        log.incoming(&[InboxMessage {
            from: "agent-1".into(),
            kind: MessageKind::Personal,
            text: "hello there\nsecond line".into(),
        }])
        .await;
        // A streamed response: reasoning first, then content, then the
        // finish footer.
        let mut section = log.stream_section();
        section.started(1);
        section.reasoning("thinking about ");
        section.reasoning("it");
        section.content("I will run a command.");
        section.finished(Some("stop"), Some(1234));
        log.tool_call("run_command", "{\"command\":\"ls\"}").await;
        log.tool_result("run_command", "total 0\n").await;
        log.compaction_started(10).await;
        log.compacted(10, 4).await;
        log.event("run stopped (shutdown)").await;
        // A second run appends without repeating the file header.
        log.run_started(4).await;

        let text = tokio::fs::read_to_string(log.path()).await.unwrap();
        assert_eq!(text.matches("# agent-0\n").count(), 1);
        assert_eq!(text.matches("run started").count(), 2);
        assert!(text.contains("message received (personal from agent-1)"));
        assert!(text.contains("> hello there"));
        assert!(text.contains("> second line"));
        assert!(text.contains("response (streaming, attempt 1)"));
        assert!(text.contains("<details><summary>reasoning</summary>"));
        assert!(text.contains("thinking about it"));
        assert!(text.contains("I will run a command."));
        assert!(text.contains("*(finish: stop, prompt: 1234 tokens)*"));
        assert!(text.contains("tool call: `run_command`"));
        assert!(text.contains("\"command\":\"ls\""));
        assert!(text.contains("tool result: `run_command` (8 chars)"));
        assert!(text.contains("compaction started (10 messages in history)"));
        assert!(text.contains("compacted history (10 → 4 messages)"));
        assert!(text.contains("run stopped (shutdown)"));
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn log_fences_safely() {
        let dir = tmp_root("fence");
        let store = Store::new(dir.clone());
        let log = AgentLog::new(&store, "a");
        // Content with triple backticks must not break the code fence.
        log.tool_call("run_command", "echo '```'").await;
        let text = tokio::fs::read_to_string(log.path()).await.unwrap();
        assert!(text.contains("````json\n"));
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn stream_section_marks_failed_attempts() {
        let dir = tmp_root("stream-fail");
        let store = Store::new(dir.clone());
        let log = AgentLog::new(&store, "a");
        let mut section = log.stream_section();
        section.started(1);
        section.reasoning("partial thought");
        section.failed("stream ended without a finish_reason");
        section.started(2);
        section.content("recovered");
        section.finished(Some("stop"), None);

        let text = tokio::fs::read_to_string(log.path()).await.unwrap();
        assert!(text.contains("response (streaming, attempt 1)"));
        assert!(text.contains("partial thought"));
        // The interrupted reasoning block is closed by `failed`.
        assert_eq!(text.matches("<details>").count(), 1);
        assert_eq!(text.matches("</details>").count(), 1);
        assert!(text.contains("*(stream failed: stream ended without a finish_reason)*"));
        assert!(text.contains("response (streaming, attempt 2)"));
        assert!(text.contains("*(finish: stop)*"));
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn repair_truncates_torn_final_line() {
        let dir = tmp_root("repair-torn");
        let store = Store::new(dir.clone());
        let log = AgentLog::new(&store, "a");
        append_file_sync(
            log.path(),
            "### t1 — response (streaming, attempt 1)\npartial del",
        )
        .unwrap();
        log.repair_tail().await;
        let text = tokio::fs::read_to_string(log.path()).await.unwrap();
        assert_eq!(text, "### t1 — response (streaming, attempt 1)\n");
        // Idempotent: a second repair changes nothing.
        log.repair_tail().await;
        let text = tokio::fs::read_to_string(log.path()).await.unwrap();
        assert_eq!(text, "### t1 — response (streaming, attempt 1)\n");
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn repair_closes_unclosed_fence_and_details() {
        let dir = tmp_root("repair-fence");
        let store = Store::new(dir.clone());
        let log = AgentLog::new(&store, "a");
        append_file_sync(
            log.path(),
            "### t1 — response (streaming, attempt 1)\n\n<details><summary>reasoning</summary>\n\nthinking\n\n### t2 — tool result\n```text\nsome output\n",
        )
        .unwrap();
        log.repair_tail().await;
        let text = tokio::fs::read_to_string(log.path()).await.unwrap();
        assert!(text.ends_with("some output\n```\n</details>\n"));
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn repair_leaves_clean_file_untouched() {
        let dir = tmp_root("repair-clean");
        let store = Store::new(dir.clone());
        let log = AgentLog::new(&store, "a");
        log.run_started(1).await;
        log.tool_result("run_command", "ok\n").await;
        let before = tokio::fs::read(log.path()).await.unwrap();
        log.repair_tail().await;
        let after = tokio::fs::read(log.path()).await.unwrap();
        assert_eq!(before, after);
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[test]
    fn repair_plan_cases() {
        // Well-formed file: untouched.
        assert_eq!(repair_plan(b"```text\nabc\n```\n"), None);
        // Torn line is cut.
        assert_eq!(repair_plan(b"### h\npartial"), Some((6, String::new())));
        // Unclosed fence gets a matching closer.
        let s = "```text\nabc\n";
        assert_eq!(
            repair_plan(s.as_bytes()),
            Some((s.len(), "```\n".to_string()))
        );
        // Unclosed details block gets closed.
        let s = "<details><summary>reasoning</summary>\n\nx\n";
        assert_eq!(
            repair_plan(s.as_bytes()),
            Some((s.len(), "</details>\n".to_string()))
        );
    }

}
