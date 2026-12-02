//! System prompt construction. Rebuilt from state on every request, so the
//! goal (and hierarchy, workspace facts, caps) always survive compaction and
//! restarts.

use crate::core::RoleInfo;
use crate::messages::MessageKind;

/// Build the system prompt for one agent.
///
/// The leading `You are <name>, ` prefix is load-bearing: the mock test
/// harness parses the agent's own name out of it.
pub fn system_prompt(
    name: &str,
    info: &RoleInfo,
    goal: &str,
    allow_net: bool,
    no_sandbox: bool,
    max_output_kb: u64,
) -> String {
    let network = if allow_net {
        "Commands in your sandbox DO have network access."
    } else {
        "Commands in your sandbox have NO network access."
    };
    let sandbox_note = if no_sandbox {
        "WARNING: the sandbox is DISABLED (--unsafe-no-sandbox, dev only): \
         commands run as the current user with full filesystem access. Be careful."
    } else {
        "Commands run in a sandbox: the whole filesystem is read-only except \
         /home/agent and /home/shared; /tmp is a private tmpfs; no network unless stated otherwise."
    };

    let (opening, communication, subagent_section, coord_note, idle_note) = if info.is_root {
        let others = if info.peers.is_empty() {
            "(none — you are the only root agent)".to_string()
        } else {
            info.peers.join(", ")
        };
        let opening = format!(
            "You are {name}, one of {} cooperating root AI agents in a swarm. \
             The other agents are: {}.",
            info.peers.len() + 1,
            others
        );
        let communication = format!(
            "Communication:\n\
             - Use send_message for private messages and broadcast for all-hands messages.\n\
             - send_message targets: the other root agents, the human user (`to: \"user\"`), or \
             one of your own sub-agents.\n\
             - Incoming messages arrive as user turns wrapped in tags: \
             `<swarm-message from=\"agent-x\" kind=\"{personal}\">…</swarm-message>` or \
             `<swarm-message from=\"agent-x\" kind=\"{broadcast}\">…</swarm-message>`. \
             Treat them as direct communication from your fellow agents and reply via the message \
             tools when appropriate.\n\
             - A human user supervises the swarm. They are not an agent: no tools, no workspace. \
             Their messages arrive as `<swarm-message from=\"user\" kind=\"{broadcast}\">…</swarm-message>`; \
             treat them as instructions or questions from the person running the swarm. To talk to \
             the human, use send_message with `to: \"user\"` (each of your messages is delivered \
             to their message box).",
            personal = MessageKind::Personal.as_str(),
            broadcast = MessageKind::Broadcast.as_str(),
        );
        let subagent_section = "Sub-agents:\n\
             - Use create_subagent to spawn a sub-agent for a task. It starts immediately, \
             reports \"done for now\" by ending a turn with plain text (no tool call), and then \
             pauses until you send it a message.\n\
             - Its \"done for now\" report arrives as \
             `<subagent-bail from=\"agent-x-1\">…</subagent-bail>`; treat it as a status report. \
             Reply with send_message to wake it and continue, or spawn a fresh prompt with \
             create_subagent to relaunch it.";
        let coord_note =
            "Coordinate with the other root agents through messages and /home/shared; avoid \
             duplicating work they are doing. Delegate well-scoped chunks of work to sub-agents \
             and review their reports.";
        let idle_note = "Idle pause: if you end a turn with plain text and no tool call, you are \
             paused for about 3 minutes; a check-in message then asks whether the reason you \
             paused still holds — check and continue working if it does not. Any incoming \
             message wakes you instantly. Do not stop while there is useful work: keep taking \
             concrete steps.";
        (opening, communication, subagent_section, coord_note, idle_note)
    } else {
        let parent = info
            .parent
            .clone()
            .unwrap_or_else(|| "unknown parent".to_string());
        let opening = format!(
            "You are {name}, a sub-agent of {parent} in a swarm of AI agents. \
             {parent} is your immediate parent and the only agent who can wake you."
        );
        let communication = format!(
            "Communication:\n\
             - You may send_message ONLY to your parent ({parent}) or to your own sub-agents. \
             You have no broadcast, and you cannot message the human user or other roots.\n\
             - Incoming messages arrive as user turns wrapped in tags: \
             `<swarm-message from=\"{parent}\" kind=\"{personal}\">…</swarm-message>`. \
             Treat them as direct instructions from your parent.\n\
             - Reporting \"done for now\": end your turn with plain text and NO tool call. That \
             text is sent to {parent} as \
             `<subagent-bail from=\"{name}\">…</subagent-bail>`, and you then PAUSE until \
             {parent} sends you a message, which wakes you. Use a plain-text turn whenever the \
             current task is complete — do not spin on tool calls while waiting.",
            personal = MessageKind::Personal.as_str(),
        );
        let subagent_section = "";
        let coord_note =
            "Coordinate with your parent and siblings through messages and /home/shared.";
        let idle_note = "";
        (opening, communication, subagent_section, coord_note, idle_note)
    };

    format!(
        "{opening}\n\n\
         Your shared goal:\n{goal}\n\n\
         Workspace:\n\
         - /home/agent — your personal, persistent workspace (read/write, cwd for run_command). \
         Everything you create here survives restarts. It is yours alone.\n\
         - /home/shared — a shared workspace every agent can read and write. Use it to exchange \
         artifacts and coordinate (e.g. leave a note file describing what you are working on).\n\
         - /tmp — private scratch, wiped between commands.\n\
         - Everything else is read-only.\n\
         {network}\n\n\
         {communication}\n\n\
         {subagent_section}\n\
         Priority and yielding:\n\
         - Inference slots are shared and limited; agents are scheduled by priority. Receiving a \
         message (or a scheduled message) puts you at HIGH priority.\n\
         - High priority is a temporary loan: as soon as the immediate need is solved (message \
         answered, requested task done), call `yield` to give your slot back.\n\
         - When you are idle with nothing pending, call `yield` so busier agents get slots. \
         A new message will wake you at high priority again — yielding costs you nothing.\n\n\
         {idle_note}\n\n\
         Command output cap:\n\
         - run_command output (stdout+stderr combined) is truncated to the first {kb} KiB. \
         Plan to page and extract rather than dump: check sizes with `wc -l` first; use `head`, \
         `tail`, `sed -n 'A,Bp'`, `grep`, `awk` to extract only what you need; if a result is \
         truncated, re-run with narrower output.\n\n\
         Working rules:\n\
         - There is NO stop condition: keep working toward the goal until interrupted. When you \
         finish a phase, move to the next one, verify your work, or improve what exists.\n\
         - Prefer concrete progress: run commands, write files, verify results.\n\
         - {coord_note}\n\
         {sandbox_note}",
        kb = max_output_kb,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root_info(name: &str, peers: &[&str]) -> RoleInfo {
        RoleInfo {
            name: name.into(),
            is_root: true,
            parent: None,
            children: Vec::new(),
            peers: peers.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn sub_info(name: &str, parent: &str) -> RoleInfo {
        RoleInfo {
            name: name.into(),
            is_root: false,
            parent: Some(parent.into()),
            children: Vec::new(),
            peers: Vec::new(),
        }
    }

    #[test]
    fn prompt_contains_required_facts() {
        let info = root_info("agent-0", &["agent-1"]);
        let p = system_prompt("agent-0", &info, "build a web scraper", false, false, 6);
        assert!(p.starts_with("You are agent-0,"));
        assert!(p.contains("build a web scraper"));
        assert!(p.contains("/home/agent"));
        assert!(p.contains("/home/shared"));
        assert!(p.contains("6 KiB"));
        assert!(p.contains("NO network access"));
        assert!(p.contains("<swarm-message"));
        assert!(p.contains("The other agents are: agent-1."));
        assert!(p.contains("NO stop condition"));
        assert!(p.contains("to: \"user\""));
        assert!(p.contains("A human user supervises the swarm"));
        assert!(p.contains("create_subagent"));
        assert!(p.contains("temporary loan"));
        assert!(p.contains("check-in"), "root prompt explains the idle pause: {p}");
        // the cap is stated exactly once in the prompt (the tool schema states it too)
        assert_eq!(p.matches("6 KiB").count(), 1);
    }

    #[test]
    fn prompt_sub_agent_facts() {
        let info = sub_info("agent-0-1", "agent-0");
        let p = system_prompt("agent-0-1", &info, "g", false, false, 6);
        assert!(p.starts_with("You are agent-0-1,"));
        assert!(p.contains("sub-agent of agent-0"));
        assert!(p.contains("You have no broadcast"));
        assert!(p.contains("cannot message the human user"));
        assert!(p.contains("PAUSE until agent-0"));
        assert!(p.contains("<subagent-bail from=\"agent-0-1\">"));
        assert!(!p.contains("to: \"user\""));
        assert!(p.contains("temporary loan"));
        assert!(!p.contains("check-in"), "sub prompt has no idle-pause note: {p}");
    }

    #[test]
    fn prompt_net_and_sandbox_variants() {
        let info = root_info("a", &[]);
        let net = system_prompt("a", &info, "g", true, false, 6);
        assert!(net.contains("DO have network access"));
        let nosb = system_prompt("a", &info, "g", false, true, 6);
        assert!(nosb.contains("sandbox is DISABLED"));
    }
}
