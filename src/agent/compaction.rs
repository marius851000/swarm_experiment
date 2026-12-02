//! Compaction (summarize + replace history) and pruning (per-request
//! token-saving transforms).
//!
//! Pruning NEVER mutates persisted state — it only shapes the outgoing
//! request. State changes only via compaction.

use serde_json::Value;

use crate::llm::types;

/// Prefix of the user message that carries the summary into a compacted
/// history. Doubles as the "this history has been compacted" marker.
pub const SUMMARY_PREFIX: &str = "Summary of conversation so far:";

/// User message appended when an agent stops (no stop condition exists).
pub const REPROMPT: &str = "Continue working toward the goal — do not stop. \
    Pick up where you left off and take the next concrete step. If you believe \
    the goal is complete, verify it, then keep improving or extending the work.";

/// Number of tail messages kept verbatim after a compaction.
pub const COMPACT_TAIL: usize = 10;

/// How many of the most recent messages pruning never touches.
pub const PROTECTED_TAIL: usize = 4;

/// Placeholder written over a pruned tool result.
pub fn trimmed_placeholder(len: usize) -> String {
    format!("[trimmed: ~{len} chars removed — re-run the command if you need this data]")
}

pub fn is_placeholder(content: &str) -> bool {
    content.starts_with("[trimmed:")
}

/// Summarizer system prompt for the compaction call.
pub const SUMMARIZER_SYSTEM: &str = "You are a context-summarizer for an AI agent swarm.\n\
The conversation below belongs to an agent that works continuously toward a goal.\n\
Produce a compact, structured summary in exactly this format:\n\
GOAL: (one line, restate the goal)\n\
DONE: (bullets)\n\
IN PROGRESS: (bullets)\n\
KEY FACTS & DECISIONS: (bullets; keep concrete file paths, commands, and numbers)\n\
OPEN QUESTIONS: (bullets)\n\
PENDING MESSAGES: (bullets, if any messages are awaiting a reply)\n\
NEXT STEPS: (bullets)\n\
Keep it under 800 words. Do not add commentary outside this format.";

/// Build the message array for the summarization call (no tools).
pub fn summary_request(agent_system: &str, history: &[Value]) -> Vec<Value> {
    let mut v = Vec::with_capacity(history.len() + 2);
    v.push(types::system_msg(&format!(
        "{SUMMARIZER_SYSTEM}\n\nThe agent's system prompt (for context):\n{agent_system}"
    )));
    v.extend(history.iter().cloned());
    v.push(types::user_msg("Produce the summary now."));
    v
}

/// Smallest index `i >= len - k` whose message is not a `tool` result, so the
/// kept tail never starts with an orphan tool message. Falls back to walking
/// backwards, then to the whole list.
pub fn cut_tail(msgs: &[Value], k: usize) -> &[Value] {
    if msgs.len() <= k {
        return msgs;
    }
    let start = msgs.len() - k;
    let mut i = start;
    while i < msgs.len() {
        if types::role(&msgs[i]) != "tool" {
            return &msgs[i..];
        }
        i += 1;
    }
    // The whole window is tool results: extend the tail backwards until a
    // user/assistant message is found (keeps fewer than k messages).
    let mut i = start;
    while i > 0 {
        i -= 1;
        if types::role(&msgs[i]) != "tool" {
            return &msgs[i..];
        }
    }
    msgs
}

/// A pruned copy of `msgs` at the given level:
/// - level 0: unchanged
/// - level >= 1: strip `reasoning_content` from assistant messages
/// - level >= 2: additionally replace the (level - 1) LARGEST unprotected
///   tool results with placeholders, largest first (the typical culprit is a
///   command that just dumped megabytes).
///
/// Never touched: the system prompt (index 0), the last `PROTECTED_TAIL`
/// messages, and `assistant tool_calls` / `tool` pairing (only tool *content*
/// is replaced).
pub fn prune_request(msgs: &[Value], level: usize) -> Vec<Value> {
    if level == 0 {
        return msgs.to_vec();
    }
    let mut out: Vec<Value> = msgs
        .iter()
        .map(|m| {
            let mut m = m.clone();
            if level >= 1 && types::role(&m) == "assistant" {
                if let Some(obj) = m.as_object_mut() {
                    obj.remove("reasoning_content");
                }
            }
            m
        })
        .collect();

    if level >= 2 {
        let replace_count = level - 1;
        let protected_from = out.len().saturating_sub(PROTECTED_TAIL);
        // Candidate tool results, largest first (unprotected, real content).
        let mut candidates: Vec<(usize, usize)> = out
            .iter()
            .enumerate()
            .filter(|(i, m)| {
                *i < protected_from
                    && types::role(m) == "tool"
                    && !is_placeholder(&types::content_str(m))
            })
            .map(|(i, m)| (i, types::content_str(m).len()))
            .collect();
        candidates.sort_by_key(|(_, len)| std::cmp::Reverse(*len));
        for (i, len) in candidates.into_iter().take(replace_count) {
            out[i]["content"] = Value::String(trimmed_placeholder(len));
        }
    }
    out
}

/// Maximum meaningful prune level for `msgs` (0..=1 + every replaceable tool result).
pub fn max_prune_level(msgs: &[Value]) -> usize {
    let protected_from = msgs.len().saturating_sub(PROTECTED_TAIL);
    let replaceable = msgs
        .iter()
        .enumerate()
        .filter(|(i, m)| {
            *i < protected_from
                && types::role(m) == "tool"
                && !is_placeholder(&types::content_str(m))
        })
        .count();
    1 + replaceable
}

/// Smallest prune level whose token estimate fits under 90% of the window.
pub fn prune_level_to_fit(msgs: &[Value], context_window: usize) -> usize {
    let target = context_window * 9 / 10;
    let max = max_prune_level(msgs);
    let mut level = 0;
    while level <= max {
        if types::estimate_tokens(&prune_request(msgs, level)) <= target {
            return level;
        }
        level += 1;
    }
    max
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn assistant_tc(id: &str) -> Value {
        types::assistant_msg(
            None,
            Some(&json!([{ "id": id, "type": "function",
                            "function": { "name": "run_command", "arguments": "{}" } }])),
            Some("long reasoning that is expensive to send back"),
        )
    }

    fn tool(id: &str, content: &str) -> Value {
        types::tool_result(id, content)
    }

    fn history() -> Vec<Value> {
        vec![
            types::user_msg("do a big thing"),
            assistant_tc("c1"),
            tool("c1", &"x".repeat(5000)),
            assistant_tc("c2"),
            tool("c2", &"y".repeat(10000)),
            types::user_msg("now smaller"),
            assistant_tc("c3"),
            tool("c3", &"z".repeat(500)),
            types::user_msg("thanks"),
            assistant_tc("c4"),
            tool("c4", &"w".repeat(3000)),
            types::user_msg("final"),
        ]
    }

    #[test]
    fn level_zero_is_identity() {
        let h = history();
        assert_eq!(prune_request(&h, 0), h);
    }

    #[test]
    fn level_one_strips_reasoning_only() {
        let h = history();
        let p = prune_request(&h, 1);
        assert_eq!(p.len(), h.len());
        for (a, b) in h.iter().zip(&p) {
            if types::role(a) == "assistant" {
                assert!(b.get("reasoning_content").is_none());
            }
            // content untouched at level 1
            assert_eq!(types::content_str(a), types::content_str(b));
        }
    }

    #[test]
    fn level_two_replaces_largest_unprotected_tool_result() {
        let h = history();
        let p = prune_request(&h, 2);
        // Largest unprotected tool result is "y"*10000 at index 4.
        assert!(types::content_str(&p[4]).starts_with("[trimmed: ~10000 chars"));
        // All other tool contents unchanged.
        assert_eq!(types::content_str(&p[2]), "x".repeat(5000));
        assert_eq!(types::content_str(&p[10]), "w".repeat(3000));
    }

    #[test]
    fn pruning_never_breaks_tool_pairing() {
        let h = history();
        let tc_orig = h.iter().filter(|m| types::has_tool_calls(m)).count();
        let tool_orig = h.iter().filter(|m| types::role(m) == "tool").count();
        for level in 0..=max_prune_level(&h) {
            let p = prune_request(&h, level);
            let tc_msgs = p.iter().filter(|m| types::has_tool_calls(m)).count();
            let tool_msgs = p.iter().filter(|m| types::role(m) == "tool").count();
            assert_eq!(tc_msgs, tc_orig, "level {level}");
            assert_eq!(tool_msgs, tool_orig, "level {level}"); // counts preserved
            // Every tool message is preceded (within 4 msgs) by an assistant
            // with tool_calls.
            for (i, m) in p.iter().enumerate() {
                if types::role(m) == "tool" {
                    assert!(
                        (0..i).rev().take(4).any(|j| types::has_tool_calls(&p[j])),
                        "orphan tool message at {i} (level {level})"
                    );
                }
            }
        }
    }

    #[test]
    fn protected_tail_is_never_replaced() {
        let h = history(); // 12 msgs; protected = last 4 (indices 8..12)
        let max = max_prune_level(&h);
        let p = prune_request(&h, max);
        for (i, m) in p.iter().enumerate().skip(8) {
            assert!(!types::content_str(m).starts_with("[trimmed:"), "index {i} was pruned");
        }
        // Unprotected ones are (largest first).
        assert!(types::content_str(&p[4]).starts_with("[trimmed:"));
        assert!(types::content_str(&p[2]).starts_with("[trimmed:"));
    }

    #[test]
    fn pruning_is_deterministic_and_monotone_in_level() {
        let h = history();
        let p1 = prune_request(&h, 2);
        let p2 = prune_request(&h, 2);
        assert_eq!(p1, p2);
        // Level 3 replaces one more (next-largest) tool result.
        let p3 = prune_request(&h, 3);
        assert!(types::content_str(&p3[2]).starts_with("[trimmed:"));
        assert_eq!(types::content_str(&p3[7]), "z".repeat(500));
    }

    #[test]
    fn cut_tail_respects_tool_boundary() {
        let h = history();
        // k=10, window starts at index 2 which is a tool msg → must start at 3.
        let t = cut_tail(&h, 10);
        assert_eq!(types::role(&t[0]), "assistant");
        assert_eq!(t.len(), h.len() - 3);
    }

    #[test]
    fn cut_tail_falls_back_when_window_is_all_tools() {
        // assistant with 2 tool calls → 2 consecutive tool messages.
        let h: Vec<Value> = vec![
            types::user_msg("u1"),
            assistant_tc("c1"),
            assistant_tc("c2"),
            tool("c1", "a"),
            tool("c2", "b"),
        ];
        // k=2 → window = [tool, tool]; walk back to the last assistant.
        let t = cut_tail(&h, 2);
        assert_eq!(types::role(&t[0]), "assistant");
        assert_eq!(t.len(), 3);
    }

    #[test]
    fn cut_tail_small_history_is_whole() {
        let h = history();
        assert_eq!(cut_tail(&h, 100).len(), h.len());
    }

    #[test]
    fn prune_level_to_fit_monotone() {
        let h = history();
        let tiny = prune_level_to_fit(&h, 100); // tiny window → max level
        let huge = prune_level_to_fit(&h, 10_000_000);
        assert_eq!(huge, 0);
        assert_eq!(tiny, max_prune_level(&h));
        let mid = prune_level_to_fit(&h, 5000);
        assert!(mid <= max_prune_level(&h));
    }

    #[test]
    fn summary_request_shape() {
        let h = history();
        let req = summary_request("sys", &h);
        assert_eq!(req.len(), h.len() + 2);
        assert_eq!(types::role(&req[0]), "system");
        assert!(types::content_str(&req[0]).contains("context-summarizer"));
        assert_eq!(types::role(&req[1]), "user"); // first history msg
        assert_eq!(types::content_str(req.last().unwrap()), "Produce the summary now.");
    }
}
