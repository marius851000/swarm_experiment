//! Message JSON helpers and tool schemas. Messages are raw `serde_json::Value`
//! so the swarm has surgical control (inject/strip `reasoning_content`,
//! replace tool-result content with pruning placeholders).

use serde_json::{json, Value};

/// Create a `user` message.
pub fn user_msg(content: &str) -> Value {
    json!({ "role": "user", "content": content })
}

/// Create a `system` message.
pub fn system_msg(content: &str) -> Value {
    json!({ "role": "system", "content": content })
}

/// Create an `assistant` message. `content` may be absent (e.g. pure
/// tool-call turns); `tool_calls` and `reasoning_content` are included only
/// when present.
pub fn assistant_msg(
    content: Option<&str>,
    tool_calls: Option<&Value>,
    reasoning: Option<&str>,
) -> Value {
    let mut m = json!({ "role": "assistant" });
    if let Some(c) = content {
        m["content"] = json!(c);
    }
    if let Some(tc) = tool_calls {
        m["tool_calls"] = tc.clone();
    }
    if let Some(r) = reasoning {
        m["reasoning_content"] = json!(r);
    }
    m
}

/// Create a `tool` result message.
pub fn tool_result(call_id: &str, content: &str) -> Value {
    json!({ "role": "tool", "tool_call_id": call_id, "content": content })
}

/// The message `role`, or `""` if missing.
pub fn role(msg: &Value) -> &str {
    msg.get("role").and_then(|r| r.as_str()).unwrap_or("")
}

/// The message `content` as a string (empty if absent or non-string).
pub fn content_str(msg: &Value) -> String {
    msg.get("content").and_then(|c| c.as_str()).unwrap_or("").to_string()
}

/// Whether the message carries tool calls.
pub fn has_tool_calls(msg: &Value) -> bool {
    msg.get("tool_calls")
        .and_then(|t| t.as_array())
        .is_some_and(|a| !a.is_empty())
}

/// Repair invalid `function.arguments` strings in place.
///
/// A generation truncated by the output limit (or a model glitch) can leave
/// a tool call whose `arguments` string is not valid JSON. OpenAI-compatible
/// servers (llama.cpp in particular) reject *any* request that carries such
/// a string, so one truncated call can poison the whole conversation. We
/// replace each invalid arguments string with `"{}"` (the empty object, which
/// the tool dispatcher reports as a missing-argument error) and return how
/// many arguments were repaired.
pub fn sanitize_tool_args(msgs: &mut [Value]) -> usize {
    let mut fixed = 0usize;
    for m in msgs.iter_mut().filter(|m| role(m) == "assistant") {
        if let Some(calls) = m.get_mut("tool_calls").and_then(|t| t.as_array_mut()) {
            for c in calls.iter_mut() {
                let Some(args) = c.pointer("/function/arguments").and_then(|a| a.as_str())
                else {
                    continue;
                };
                if serde_json::from_str::<Value>(args).is_err() {
                    c["function"]["arguments"] = json!("{}");
                    fixed += 1;
                }
            }
        }
    }
    fixed
}

/// Rough token estimate: chars/4 plus a small per-message overhead.
/// Good enough for compaction *decisions*; the API's `usage.prompt_tokens`
/// is the ground truth.
pub fn estimate_tokens(msgs: &[Value]) -> usize {
    let mut chars = 0usize;
    for m in msgs {
        chars += content_str(m).len();
        if let Some(r) = m.get("reasoning_content").and_then(|r| r.as_str()) {
            chars += r.len();
        }
        if let Some(tc) = m.get("tool_calls").and_then(|t| t.as_array()) {
            chars += serde_json::to_string(tc).map(|s| s.len()).unwrap_or(0);
        }
        chars += 4; // role/envelope overhead
    }
    chars / 4
}

/// The tool set an agent gets, by role.
///
/// Root agents get six tools: `run_command`, `send_message`, `broadcast`,
/// `create_subagent`, `yield`, `schedule_message`, `add_regular_reminder`,
/// `delete_regular_reminder`, `list_regular_reminder`. Sub-agents get the
/// same minus `broadcast` (eight tools).
pub fn tools_schema(max_output_kb: u64, is_root: bool) -> Value {
    let mut tools = Vec::with_capacity(6);

    tools.push(json!({
        "type": "function",
        "function": {
            "name": "run_command",
            "description": format!(
                "Run a shell command in your sandbox. Working directory is /home/agent (your \
                 personal persistent workspace). Output (stdout+stderr combined) is truncated to \
                 {kb} KiB — the first {kb} KiB are kept. Plan to page and extract rather than dump: \
                 check sizes with `wc -l` first, use `head`, `tail`, `sed -n 'A,Bp'`, `grep`, `awk`, \
                 and re-run with narrower output if the result is truncated. Commands are non-interactive."
                    ,
                kb = max_output_kb
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Shell command line to run." },
                    "timeout_secs": { "type": "integer", "description": "Optional timeout in seconds. Default 120, max 600." }
                },
                "required": ["command"]
            }
        }
    }));

    let send_desc = if is_root {
        "Send a private message to another agent: any other root agent, the user (to: \"user\"), \
         or one of your own sub-agents. Delivery is queued; the target sees it on its next \
         iteration, and receiving a message raises its priority to high."
    } else {
        "Send a private message to another agent. As a sub-agent you may target only your \
         immediate parent or one of your own sub-agents — nothing else. Delivery is queued; the \
         target sees it on its next iteration, and receiving a message raises its priority to \
         high."
    };
    tools.push(json!({
        "type": "function",
        "function": {
            "name": "send_message",
            "description": send_desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "to": { "type": "string", "description": "Name of the target agent (or \"user\" for roots)." },
                    "text": { "type": "string", "description": "Message text." }
                },
                "required": ["to", "text"]
            }
        }
    }));

    if is_root {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "broadcast",
                "description": "Broadcast a message to every other root agent. Sub-agents never see broadcasts.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": { "type": "string", "description": "Message text." }
                    },
                    "required": ["text"]
                }
            }
        }));
    }

    tools.push(json!({
        "type": "function",
        "function": {
            "name": "create_subagent",
            "description": "Spawn a sub-agent with an initial task prompt. It starts running immediately in \
             parallel. It can only message you, cannot broadcast, and reports \"done for now\" by \
             ending a turn with plain text (no tool call) — that text is delivered to you as a \
             <subagent-bail from=\"...\"> message, after which it pauses until you send it a message \
             (which wakes it). You can relaunch it with create_subagent at any time; a new prompt \
             resumes the same agent's history. With dedicated_workspace=false the child works in \
             your own /home/agent instead of getting a fresh home. Returns the child's name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": { "type": "string", "description": "The task prompt given to the new sub-agent." },
                    "dedicated_workspace": { "type": "boolean", "description": "Give the child its own personal home (default true), or share yours (false)." }
                },
                "required": ["prompt"]
            }
        }
    }));

    tools.push(json!({
        "type": "function",
        "function": {
            "name": "yield",
            "description": "Adjust your scheduling priority. No arguments. While at HIGH priority \
             (you just received a message or timer) yield drops you to NORMAL; from NORMAL it puts \
             you at YIELDED, which sorts you below every other agent; from YIELDED it is a no-op. \
             High priority is a temporary loan: as soon as the immediate need is solved (message \
             answered, requested task done), call yield. When you are idle with nothing pending, \
             yield so busier agents get inference slots. A new message will wake you at high \
             priority again — nothing is lost by yielding."
        }
    }));

    tools.push(json!({
        "type": "function",
        "function": {
            "name": "schedule_message",
            "description": "Schedule a message to be delivered after a delay — e.g. a reminder to \
             yourself in one hour. `to` may be yourself or any valid send_message target. When it \
             fires, the message is delivered exactly like a normal message (it wakes the \
             recipient at high priority). Survives restarts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": { "type": "string", "description": "Target agent name, or your own name for a self-reminder." },
                    "text": { "type": "string", "description": "Message text." },
                    "delay_secs": { "type": "integer", "description": "Delay in seconds until delivery." }
                },
                "required": ["to", "text", "delay_secs"]
            }
        }
    }));

    tools.push(json!({
        "type": "function",
        "function": {
            "name": "add_regular_reminder",
            "description": "Create a recurring reminder that sends `text` to yourself every \
             `interval_secs` seconds, forever, until you delete it — for tasks that need a \
             regular check (poll a build, watch a log, periodic status). Unlike \
             schedule_message it automatically reschedules after each fire. Each fire arrives \
             as a normal message and wakes you at high priority, so pick a sensible interval \
             (minimum 10s) and delete the reminder when it is no longer needed. Give it a \
             short unique `name` — re-adding the same name replaces (updates) it. Survives \
             restarts; missed fires after downtime are skipped (you get one message, not a burst).",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Short unique name for the reminder (used to delete or update it later)." },
                    "text": { "type": "string", "description": "Message text delivered on every fire." },
                    "interval_secs": { "type": "integer", "description": "Interval between fires in seconds (minimum 10)." }
                },
                "required": ["name", "text", "interval_secs"]
            }
        }
    }));

    tools.push(json!({
        "type": "function",
        "function": {
            "name": "delete_regular_reminder",
            "description": "Delete one of your recurring reminders by its name (as given to \
             add_regular_reminder). Use list_regular_reminder to see yours.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Name of the reminder to delete." }
                },
                "required": ["name"]
            }
        }
    }));

    tools.push(json!({
        "type": "function",
        "function": {
            "name": "list_regular_reminder",
            "description": "List your recurring reminders: name, interval, next fire, text. No arguments.",
            "parameters": { "type": "object", "properties": {} }
        }
    }));

    Value::Array(tools)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn message_helpers_shape() {
        let u = user_msg("hi");
        assert_eq!(role(&u), "user");
        assert_eq!(content_str(&u), "hi");

        let a = assistant_msg(Some("thought"), None, Some("reasoning"));
        assert_eq!(role(&a), "assistant");
        assert_eq!(a["content"], "thought");
        assert_eq!(a["reasoning_content"], "reasoning");
        assert!(a.get("tool_calls").is_none());

        let tc = json!([
            { "id": "c1", "type": "function", "function": { "name": "run_command", "arguments": "{\"command\":\"ls\"}" } }
        ]);
        let a2 = assistant_msg(None, Some(&tc), None);
        assert!(a2.get("content").is_none());
        assert!(has_tool_calls(&a2));

        let t = tool_result("c1", "out");
        assert_eq!(role(&t), "tool");
        assert_eq!(t["tool_call_id"], "c1");
        assert_eq!(content_str(&t), "out");
    }

    #[test]
    fn estimate_tokens_scales_with_content() {
        let small = vec![user_msg("short")];
        let big: Vec<Value> = (0..100)
            .map(|i| user_msg(&format!("line {i} padding padding padding padding")))
            .collect();
        assert!(estimate_tokens(&big) > estimate_tokens(&small));
        assert!(estimate_tokens(&small) > 0);
    }

    #[test]
    fn sanitize_tool_args_repairs_invalid_only() {
        let bad_args = "{\"command\":\"python3 - <<'EOF'\\nprint("; // truncated JSON
        let mut msgs = vec![
            user_msg("hello"),
            assistant_msg(
                None,
                Some(&json!([
                    { "id": "a", "type": "function",
                      "function": { "name": "run_command", "arguments": bad_args } },
                    { "id": "b", "type": "function",
                      "function": { "name": "run_command", "arguments": "{\"command\":\"ls\"}" } }
                ])),
                None,
            ),
            tool_result("a", "ok"),
            assistant_msg(Some("no tools here"), None, None),
        ];
        assert_eq!(sanitize_tool_args(&mut msgs), 1);
        // The bad one is now "{}", the good one is untouched.
        let calls = msgs[1]["tool_calls"].as_array().unwrap();
        assert_eq!(calls[0]["function"]["arguments"], "{}");
        assert_eq!(calls[1]["function"]["arguments"], "{\"command\":\"ls\"}");
        // Non-assistant messages are never touched (no tool_calls key).
        assert!(msgs[0].get("tool_calls").is_none());
        // Idempotent: a second pass repairs nothing.
        assert_eq!(sanitize_tool_args(&mut msgs), 0);
    }

    #[test]
    fn sanitize_tool_args_counts_each_bad_argument() {
        let mut msgs = vec![assistant_msg(
            None,
            Some(&json!([
                { "id": "a", "type": "function",
                  "function": { "name": "x", "arguments": "oops" } },
                { "id": "b", "type": "function",
                  "function": { "name": "y", "arguments": "[1, 2" } }
            ])),
            None,
        )];
        assert_eq!(sanitize_tool_args(&mut msgs), 2);
    }

    fn tool_names(s: &Value) -> Vec<&str> {
        s.as_array()
            .expect("array")
            .iter()
            .map(|t| t.pointer("/function/name").and_then(|n| n.as_str()).unwrap())
            .collect()
    }

    #[test]
    fn tools_schema_root_has_nine_tools() {
        let s = tools_schema(6, true);
        let names = tool_names(&s);
        assert_eq!(names.len(), 9);
        for expected in [
            "run_command",
            "send_message",
            "broadcast",
            "create_subagent",
            "yield",
            "schedule_message",
            "add_regular_reminder",
            "delete_regular_reminder",
            "list_regular_reminder",
        ] {
            assert!(names.contains(&expected), "missing {expected} in root schema");
        }
        // the 6 KiB cap must be stated in the prompt-facing description
        let desc = s.as_array().unwrap()[0]
            .pointer("/function/description")
            .and_then(|d| d.as_str())
            .unwrap();
        assert!(desc.contains("6 KiB"));
    }

    #[test]
    fn tools_schema_sub_has_eight_tools_no_broadcast() {
        let s = tools_schema(6, false);
        let names = tool_names(&s);
        assert_eq!(names.len(), 8);
        assert!(!names.contains(&"broadcast"));
        assert!(names.contains(&"run_command"));
        assert!(names.contains(&"send_message"));
        assert!(names.contains(&"create_subagent"));
        assert!(names.contains(&"yield"));
        assert!(names.contains(&"schedule_message"));
        assert!(names.contains(&"add_regular_reminder"));
        assert!(names.contains(&"delete_regular_reminder"));
        assert!(names.contains(&"list_regular_reminder"));
    }

    #[test]
    fn tools_schema_yield_has_no_parameters() {
        let s = tools_schema(6, true);
        let t = s
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["function"]["name"] == "yield")
            .unwrap();
        assert!(t["function"].get("parameters").is_none());
    }
}
