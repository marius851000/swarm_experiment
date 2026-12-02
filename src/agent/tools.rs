//! Tool execution: dispatches the agent's tools and returns their results
//! as plain strings (errors are text, never panics — the LLM reads them and
//! can react). Available tools depend on the agent's role: sub-agents have
//! no `broadcast`.

use std::time::Duration;

use serde_json::Value;

use super::Agent;
use crate::messages::MessageKind;
use crate::sandbox;
use crate::user::USER_NAME;

/// Default and hard bounds for `run_command` timeouts.
const DEFAULT_TIMEOUT_SECS: u64 = 120;
const MAX_TIMEOUT_SECS: u64 = 600;

fn get_str(v: &Value, key: &str) -> Option<String> {
    v.get(key)
        .and_then(|x| x.as_str())
        .map(str::to_string)
}

/// The tool names available to this agent (roots also have `broadcast`).
async fn available_tools(agent: &Agent) -> Vec<&'static str> {
    let is_root = agent
        .core
        .role_info(&agent.name)
        .await
        .map(|i| i.is_root)
        .unwrap_or(true);
    if is_root {
        vec![
            "run_command",
            "send_message",
            "broadcast",
            "create_subagent",
            "yield",
            "schedule_message",
            "add_regular_reminder",
            "delete_regular_reminder",
            "list_regular_reminder",
        ]
    } else {
        vec![
            "run_command",
            "send_message",
            "create_subagent",
            "yield",
            "schedule_message",
            "add_regular_reminder",
            "delete_regular_reminder",
            "list_regular_reminder",
        ]
    }
}

/// Execute one tool call. `args` is the raw JSON string from
/// `function.arguments`.
pub async fn execute_tool(agent: &Agent, name: &str, args: &str) -> String {
    let v: Value = match serde_json::from_str(args) {
        Ok(v) => v,
        Err(e) => {
            return format!("error: invalid tool arguments JSON: {e} (raw: {args})");
        }
    };
    match name {
        "run_command" => run_command(agent, &v).await,
        "send_message" => send_message(agent, &v).await,
        "broadcast" => broadcast(agent, &v).await,
        "create_subagent" => create_subagent(agent, &v).await,
        "yield" => yield_tool(agent).await,
        "schedule_message" => schedule_message(agent, &v).await,
        "add_regular_reminder" => add_regular_reminder(agent, &v).await,
        "delete_regular_reminder" => delete_regular_reminder(agent, &v).await,
        "list_regular_reminder" => list_regular_reminder(agent).await,
        other => {
            let avail = available_tools(agent).await.join(", ");
            format!("error: unknown tool {other:?} (available: {avail})")
        }
    }
}

async fn run_command(agent: &Agent, v: &Value) -> String {
    let command = match get_str(v, "command") {
        Some(c) if !c.trim().is_empty() => c,
        Some(_) => return "error: command is empty".into(),
        None => return "error: missing required argument 'command'".into(),
    };
    let timeout_secs = match v.get("timeout_secs").and_then(|t| t.as_u64()) {
        None => DEFAULT_TIMEOUT_SECS,
        Some(0) => 1,
        Some(t) if t > MAX_TIMEOUT_SECS => {
            return format!("error: timeout_secs must be <= {MAX_TIMEOUT_SECS}, got {t}");
        }
        Some(t) => t,
    };
    tracing::debug!(
        agent = %agent.name,
        command = %truncate(command.as_str(), 200),
        timeout_secs,
        "run_command"
    );
    let result = sandbox::run_in_sandbox(
        &agent.sandbox,
        &command,
        Duration::from_secs(timeout_secs),
        agent.max_output_bytes,
    )
    .await;
    result.to_tool_result(timeout_secs)
}

async fn send_message(agent: &Agent, v: &Value) -> String {
    let to = match get_str(v, "to") {
        Some(t) if !t.trim().is_empty() => t,
        _ => return "error: missing required argument 'to'".into(),
    };
    let text = match get_str(v, "text") {
        Some(t) if !t.trim().is_empty() => t,
        _ => return "error: missing required argument 'text' (or empty)".into(),
    };
    if to == agent.name {
        return format!("error: cannot send a message to yourself ({to})");
    }
    if !agent.core.can_send(&agent.name, &to).await {
        let known = agent.core.is_known(&to).await || to == USER_NAME;
        if !known {
            let roster = agent.core.roster().await;
            return format!(
                "error: unknown agent {to:?}. Known agents: {} (to message the human, use \"{USER_NAME}\")",
                roster.join(", ")
            );
        }
        return format!(
            "error: you are not allowed to message {to:?} (allowed: your parent, your own \
             sub-agents, other root agents if you are a root, and \"user\" if you are a root)"
        );
    }
    match agent
        .bus
        .send(&agent.name, &to, MessageKind::Personal, &text)
        .await
    {
        Ok(()) => {
            if to == USER_NAME {
                "delivered to user (their message box)".into()
            } else {
                format!("delivered to {to} (queued; they will see it on their next iteration)")
            }
        }
        Err(e) => format!("error: failed to deliver message to {to}: {e}"),
    }
}

async fn broadcast(agent: &Agent, v: &Value) -> String {
    let text = match get_str(v, "text") {
        Some(t) if !t.trim().is_empty() => t,
        _ => return "error: missing required argument 'text' (or empty)".into(),
    };
    let is_root = agent
        .core
        .role_info(&agent.name)
        .await
        .map(|i| i.is_root)
        .unwrap_or(false);
    if !is_root {
        return "error: sub-agents cannot broadcast; use send_message to your parent or \
                your own sub-agents"
            .into();
    }
    let targets: Vec<String> = agent
        .core
        .roots()
        .await
        .into_iter()
        .filter(|n| n != &agent.name)
        .collect();
    let mut failures = 0usize;
    for t in &targets {
        if let Err(e) = agent
            .bus
            .send(&agent.name, t, MessageKind::Broadcast, &text)
            .await
        {
            tracing::warn!(agent = %agent.name, target = %t, %e, "broadcast delivery failed");
            failures += 1;
        }
    }
    if failures == 0 {
        format!("broadcast to {} root agents", targets.len())
    } else {
        format!(
            "broadcast to {} root agents ({} delivery failures)",
            targets.len(),
            failures
        )
    }
}

async fn create_subagent(agent: &Agent, v: &Value) -> String {
    let prompt = match get_str(v, "prompt") {
        Some(p) if !p.trim().is_empty() => p,
        Some(_) => return "error: prompt is empty".into(),
        None => return "error: missing required argument 'prompt'".into(),
    };
    let dedicated = v
        .get("dedicated_workspace")
        .and_then(|b| b.as_bool())
        .unwrap_or(true);
    match agent.spawn_child(&prompt, dedicated).await {
        Ok(child) => format!(
            "created sub-agent {child}. It is running now; its \"done for now\" report will \
             arrive as <subagent-bail from=\"{child}\">…</subagent-bail>, after which it \
             pauses until you send it a message (which wakes it)."
        ),
        Err(e) => format!("error: {e}"),
    }
}

async fn yield_tool(agent: &Agent) -> String {
    let tier = agent.core.do_yield(&agent.name).await;
    format!("ok: priority tier is now {}", tier.as_str())
}

async fn schedule_message(agent: &Agent, v: &Value) -> String {
    let to = match get_str(v, "to") {
        Some(t) if !t.trim().is_empty() => t,
        _ => return "error: missing required argument 'to'".into(),
    };
    let text = match get_str(v, "text") {
        Some(t) if !t.trim().is_empty() => t,
        _ => return "error: missing required argument 'text' (or empty)".into(),
    };
    let delay_secs = match v.get("delay_secs").and_then(|d| d.as_u64()) {
        Some(d) => d,
        None => return "error: missing required argument 'delay_secs' (positive integer)".into(),
    };
    if delay_secs == 0 {
        return "error: delay_secs must be at least 1".into();
    }
    match agent.core.schedule(&agent.name, &to, &text, delay_secs).await {
        Ok(fire_at) => format!(
            "scheduled: will be delivered to {to} in {delay_secs}s (at unix time {fire_at}); \
             it wakes the recipient at high priority"
        ),
        Err(e) => format!("error: {e}"),
    }
}

fn truncate(s: &str, max: usize) -> &str {
    s.get(..max).unwrap_or(s)
}

async fn add_regular_reminder(agent: &Agent, v: &Value) -> String {
    let name = match get_str(v, "name") {
        Some(n) if !n.trim().is_empty() => n,
        _ => return "error: missing required argument 'name'".into(),
    };
    let text = match get_str(v, "text") {
        Some(t) if !t.trim().is_empty() => t,
        _ => return "error: missing required argument 'text' (or empty)".into(),
    };
    let interval_secs = match v.get("interval_secs").and_then(|d| d.as_u64()) {
        Some(d) => d,
        None => {
            return "error: missing required argument 'interval_secs' (positive integer)".into()
        }
    };
    match agent
        .core
        .add_reminder(&agent.name, &name, &text, interval_secs)
        .await
    {
        Ok(next_fire_at) => format!(
            "reminder {name:?} set: \"{text}\" sent to you every {interval_secs}s \
             (first at unix time {next_fire_at}); each fire wakes you at high priority. \
             Delete it with delete_regular_reminder when it is no longer needed."
        ),
        Err(e) => format!("error: {e}"),
    }
}

async fn delete_regular_reminder(agent: &Agent, v: &Value) -> String {
    let name = match get_str(v, "name") {
        Some(n) if !n.trim().is_empty() => n,
        _ => return "error: missing required argument 'name'".into(),
    };
    match agent.core.delete_reminder(&agent.name, &name).await {
        Ok(()) => format!("deleted reminder {name:?}"),
        Err(e) => format!("error: {e}"),
    }
}

async fn list_regular_reminder(agent: &Agent) -> String {
    let reminders = agent.core.list_reminders(&agent.name).await;
    if reminders.is_empty() {
        return "no regular reminders set".into();
    }
    let now = crate::time::now_epoch();
    let mut lines = Vec::with_capacity(reminders.len());
    for r in &reminders {
        lines.push(format!(
            "- {:?}: every {}s, next fire in {}s — {:?}",
            r.name,
            r.interval_secs,
            r.next_fire_at.saturating_sub(now),
            truncate(&r.text, 120)
        ));
    }
    format!("{} regular reminder(s):\n{}", reminders.len(), lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_str_behavior() {
        let v = Value::String("hi".into());
        assert_eq!(get_str(&Value::Object(Default::default()), "x"), None);
        let mut o = serde_json::Map::new();
        o.insert("a".into(), Value::String("b".into()));
        let v2 = Value::Object(o);
        assert_eq!(get_str(&v2, "a"), Some("b".into()));
        assert_eq!(get_str(&v2, "nope"), None);
        let _ = v;
    }
}
