//! The agent runtime: the endless run loop, one LLM turn with the
//! context-exceeded protocol (compact → prune reasoning → prune tool
//! results), and compaction.

mod compaction;
mod log;
mod prompt;
mod state;
mod tools;

pub use compaction::{REPROMPT, SUMMARY_PREFIX};
pub use log::AgentLog;
pub use state::AgentState;

/// User message appended to a non-paused agent's history when the swarm
/// starts from existing state. Injected directly (not via the message bus)
/// so it does NOT raise the agent's priority tier or clear a pause — it is
/// information, not a wake-up.
pub const RESTARTED_NOTICE: &str = "<swarm-restarted>The swarm process was interrupted and has \
    now restarted. Any task you were running was likely killed mid-execution: a command may \
    be half-done, files half-written, or a message you sent may not have arrived. Re-orient: \
    check your recent history and the workspace state, recover or redo any half-finished \
    work, then continue toward the goal.</swarm-restarted>";

/// How long a root agent that stopped without a tool call stays paused
/// before its check-in message arrives.
pub const IDLE_PAUSE_SECS: u64 = 180;

/// How long a tool may run before the agent's inference slot is released so
/// other agents can infer (`--max-parallel-inference`). Fast tools keep the
/// slot (and the server-side prompt cache); long ones give it up and the
/// next LLM request re-acquires it.
const SLOT_TOOL_GRACE: Duration = Duration::from_secs(5);

/// The check-in self-message delivered after `IDLE_PAUSE_SECS`. It travels
/// the normal timer path, so it wakes the paused agent at HIGH priority.
const IDLE_CHECK_TEXT: &str = "<idle-check>You paused because you ended your turn without a tool \
    call. Check whether the reason you paused still holds: has a wait ended, has new work \
    become possible, is there anything useful you can do now? If the reason no longer holds \
    (or it never was a real blocker), continue working toward the goal. If you are still \
    legitimately blocked, end your turn again with plain text and you will be checked again \
    in a few minutes.</idle-check>";

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};

use crate::core::Core;
use crate::llm::{types, ChatResponse, LlmClient, LlmError};
use crate::messages::{MessageBus, MessageKind};
use crate::persistence::Store;
use crate::scheduler::{Scheduler, Slot};
use crate::sandbox::Sandbox;
use crate::swarm::Shutdown;

/// One agent: identity + shared services. Shared across the run task via
/// `Arc`; the mutable conversation `state` is owned by the run loop.
pub struct Agent {
    pub name: String,
    /// Live swarm state (roster, hierarchy, tiers, timers, goal). The system
    /// prompt and tool list are rebuilt from it on every iteration, so newly
    /// spawned sub-agents are visible immediately.
    pub core: Arc<Core>,
    /// Inference-slot scheduler shared by every agent.
    pub sched: Arc<Scheduler>,
    pub client: Arc<LlmClient>,
    pub bus: Arc<MessageBus>,
    pub sandbox: Sandbox,
    pub store: Arc<Store>,
    pub context_window: usize,
    pub compact_threshold_tokens: usize,
    pub max_output_bytes: usize,
    /// This agent's shutdown signal (cloned into spawned sub-agents).
    pub shutdown: Shutdown,
    /// Append-only markdown activity log (`<dir>/logs/<name>.md`).
    pub log: Arc<AgentLog>,
}

impl Agent {
    /// Tool output cap in KiB (for the system prompt / tool schema).
    pub fn max_output_kb(&self) -> u64 {
        (self.max_output_bytes / 1024) as u64
    }

    /// Spawn a sub-agent of `self` (§16.1): allocate a name, register it in
    /// the core, seed its history with the creation prompt, and start it in
    /// parallel. `dedicated = false` → the child shares this agent's personal
    /// home instead of getting its own. Returns the child's name.
    pub async fn spawn_child(&self, prompt: &str, dedicated: bool) -> Result<String, String> {
        let parent = &self.name;
        let child = self
            .core
            .next_child_name(parent)
            .await
            .ok_or_else(|| format!("cannot allocate a child name for {parent}"))?
            .clone();
        self.core.register_child(parent, &child).await?;
        let home = if dedicated {
            let h = self.store.agent_home(&child);
            if let Err(e) = tokio::fs::create_dir_all(&h).await {
                return Err(format!("cannot create workspace for {child}: {e}"));
            }
            h
        } else {
            self.sandbox.agent_home.clone()
        };
        let sandbox = Sandbox {
            tpl: self.sandbox.tpl.clone(),
            agent_home: home,
            shared: self.sandbox.shared.clone(),
        };
        let mut st = AgentState::new(child.clone());
        st.append(types::user_msg(&format!(
            "You were created by {parent} with this task:\n{prompt}\nWork on it now. \
             When the current task is complete (or you are blocked), end your turn with \
             plain text (no tool call) to report back to {parent} — you will then pause \
             until {parent} messages you again."
        )));
        if let Err(e) = self.store.save_agent(&st).await {
            return Err(format!("cannot save initial state for {child}: {e}"));
        }
        let agent = Arc::new(Agent {
            name: child.clone(),
            core: self.core.clone(),
            sched: self.sched.clone(),
            client: self.client.clone(),
            bus: self.bus.clone(),
            sandbox,
            store: self.store.clone(),
            context_window: self.context_window,
            compact_threshold_tokens: self.compact_threshold_tokens,
            max_output_bytes: self.max_output_bytes,
            shutdown: self.shutdown.clone(),
            log: Arc::new(AgentLog::new(&self.store, &child)),
        });
        tracing::info!(parent = %parent, child = %child, dedicated, "spawning sub-agent");
        let handle = tokio::spawn(run(agent, st, self.shutdown.clone()));
        self.core.register_handle(child.clone(), handle);
        Ok(child)
    }
}

/// Run one agent forever (until `shutdown` is triggered). The loop never
/// stops on its own — there is no stop condition; every failure sleeps
/// (interruptibly) and retries. On shutdown, in-flight LLM requests and
/// tool executions are aborted and the state is saved one last time.
/// Run one agent forever (until `shutdown` is triggered). The loop never
/// stops on its own — there is no stop condition; every failure sleeps
/// (interruptibly) and retries. On shutdown, in-flight LLM requests and
/// tool executions are aborted and the state is saved one last time.
///
/// The future is boxed to break the type recursion
/// `run → handle_response → execute_tool → spawn_child → run` (a sub-agent
/// spawn re-enters `run`).
pub fn run(
    agent: Arc<Agent>,
    state: AgentState,
    shutdown: Shutdown,
) -> Pin<Box<dyn Future<Output = ()> + Send>> {
    Box::pin(run_inner(agent, state, shutdown))
}

async fn run_inner(agent: Arc<Agent>, mut state: AgentState, shutdown: Shutdown) {
    tracing::info!(agent = %agent.name, "agent started");
    agent.log.run_started(state.history.len()).await;
    // A parent never changes, so the role (and thus the tool list) is fixed.
    let is_root = agent
        .core
        .role_info(&agent.name)
        .await
        .map(|i| i.is_root)
        .unwrap_or(true);
    loop {
        if shutdown.triggered() {
            break;
        }

        // 1) Deliver pending inbox messages as one user turn.
        match agent.bus.drain(&agent.name).await {
            Ok(msgs) if !msgs.is_empty() => {
                tracing::info!(agent = %agent.name, count = msgs.len(), "delivering incoming messages");
                agent.log.incoming(&msgs).await;
                state.append(types::user_msg(&crate::messages::render_batch(&msgs)));
                save(agent.as_ref(), &state).await;
                agent.core.on_message_received(&agent.name).await;
            }
            Ok(_) => {}
            Err(e) => {
                tracing::error!(agent = %agent.name, %e, "inbox drain failed; retrying");
                agent.log.event(&format!("inbox drain failed: {e}")).await;
                interruptible_sleep(&shutdown, 5).await;
                continue;
            }
        }

        // 2) A bailed sub-agent with nothing new waits for its parent to
        //    wake it (the wake message is consumed inside the wait).
        if agent.core.is_paused(&agent.name).await
            && !wait_while_paused(agent.as_ref(), &mut state, &shutdown).await
        {
            break;
        }

        // 3) Rebuild the system prompt + tool list from live swarm state.
        let Some(info) = agent.core.role_info(&agent.name).await else {
            tracing::error!(agent = %agent.name, "agent no longer in roster; stopping");
            agent.log.event("agent no longer in roster; stopping").await;
            break;
        };
        let system = prompt::system_prompt(
            &agent.name,
            &info,
            agent.core.goal(),
            agent.sandbox.tpl.allow_net,
            !agent.sandbox.tpl.enabled,
            agent.max_output_kb(),
        );
        let tools = types::tools_schema(agent.max_output_kb(), is_root);

        // 4) Acquire an inference slot (priority-ordered, raced with
        //    shutdown), then run one LLM turn holding it.
        let key = agent.core.sched_key(&agent.name).await;
        let mut slot = tokio::select! {
            s = agent.sched.acquire(&agent.name, key) => s,
            _ = shutdown.wait() => break,
        };
        // A yielded agent that starts running is reset to NORMAL (a message
        // wake's HIGH tier is not touched).
        agent.core.on_run_start(&agent.name).await;
        agent.core.set_running(&agent.name, true).await;
        let turn = llm_turn(agent.as_ref(), &system, &mut state, &tools, &shutdown, &slot).await;
        // The slot stays held across response handling (tool execution and
        // compaction) for a short grace period: releasing it mid-iteration
        // would let another agent's request take the server slot and evict
        // this agent's cached prompt (llama.cpp caches per slot). A tool
        // running longer than `SLOT_TOOL_GRACE` releases it early (see
        // `handle_response`); otherwise it is released when the agent goes
        // back to waiting (inbox drain, pause, backoff sleep).
        match turn {
            Ok(resp) => {
                handle_response(agent.as_ref(), &system, &mut state, resp, &shutdown, &mut slot)
                    .await;
                agent.core.set_running(&agent.name, false).await;
            }
            Err(LlmError::Aborted) => {
                agent.core.set_running(&agent.name, false).await;
                break;
            }
            Err(e) => {
                // Release the slot while backing off so others can run.
                drop(slot);
                agent.core.set_running(&agent.name, false).await;
                tracing::error!(agent = %agent.name, error = %e, "LLM turn failed; retrying");
                agent.log.event(&format!("LLM turn failed: {e}")).await;
                interruptible_sleep(&shutdown, 5).await;
                if shutdown.triggered() {
                    break;
                }
            }
        }
    }
    save(agent.as_ref(), &state).await;
    agent.log.event("run stopped (shutdown)").await;
    tracing::info!(agent = %agent.name, "agent stopped");
}

/// Wait until a paused agent (bailed sub-agent or idle root) is woken by a
/// message. The wake message is consumed here (appended to history) — it is
/// not delivered a second time by the main loop. Returns `false` on shutdown.
async fn wait_while_paused(agent: &Agent, state: &mut AgentState, shutdown: &Shutdown) -> bool {
    tracing::info!(agent = %agent.name, "paused; waiting for a message");
    agent.log.event("paused; waiting for a message").await;
    loop {
        interruptible_sleep(shutdown, 1).await;
        if shutdown.triggered() {
            return false;
        }
        match agent.bus.drain(&agent.name).await {
            Ok(msgs) if !msgs.is_empty() => {
                tracing::info!(agent = %agent.name, count = msgs.len(), "woken by incoming messages");
                agent.log.incoming(&msgs).await;
                state.append(types::user_msg(&crate::messages::render_batch(&msgs)));
                save(agent, state).await;
                // Clears `paused` (persisted) and sets HIGH priority.
                agent.core.on_message_received(&agent.name).await;
                return true;
            }
            Ok(_) => {}
            Err(e) => {
                tracing::error!(agent = %agent.name, %e, "inbox drain failed while paused; retrying");
                agent.log.event(&format!("inbox drain failed while paused: {e}")).await;
            }
        }
    }
}

/// Process one LLM response: execute tool calls (saving after each) or, if
/// the model stopped, record it, compact, and re-prompt. The caller's
/// inference slot is held for a short grace period of tool execution; a
/// tool running longer than `SLOT_TOOL_GRACE` releases it (other agents may
/// infer), and it is re-acquired before compaction so compaction never runs
/// slot-free.
async fn handle_response(
    agent: &Agent,
    system: &str,
    state: &mut AgentState,
    resp: ChatResponse,
    shutdown: &Shutdown,
    slot: &mut Slot,
) {
    // The response was already logged live by the streaming section in
    // `llm_turn`; only tool calls and results are recorded here.
    match resp.tool_calls {
        Some(mut tool_calls) => {
            // Validate the generated arguments BEFORE anything is stored or
            // executed: a generation cut off by the output limit
            // (finish_reason "length") leaves an argument string that is not
            // valid JSON, and servers such as llama.cpp then reject every
            // future request carrying that history. Repair the call in
            // place, skip its execution, and tell the model why — the
            // history stays API-valid either way.
            let mut invalid: HashMap<String, String> = HashMap::new();
            if let Some(calls) = tool_calls.as_array_mut() {
                for call in calls.iter_mut() {
                    let id = call
                        .get("id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let name = call
                        .pointer("/function/name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("unknown")
                        .to_string();
                    let args = call
                        .pointer("/function/arguments")
                        .and_then(|v| v.as_str())
                        .unwrap_or("{}")
                        .to_string();
                    if serde_json::from_str::<Value>(&args).is_err() {
                        tracing::warn!(
                            agent = %agent.name,
                            tool = %name,
                            finish_reason = ?resp.finish_reason,
                            args = %args,
                            "invalid tool-call arguments; sanitizing and skipping execution"
                        );
                        if let Some(function) = call.get_mut("function") {
                            function["arguments"] = json!("{}");
                        }
                        invalid.insert(id, args);
                    }
                }
            }
            // The assistant turn must land in history BEFORE its results.
            state.append(types::assistant_msg(
                resp.content.as_deref(),
                Some(&tool_calls),
                resp.reasoning.as_deref(),
            ));
            if let Some(calls) = tool_calls.as_array() {
                for call in calls {
                    let id = call
                        .get("id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let name = call
                        .pointer("/function/name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("unknown")
                        .to_string();
                    let args = call
                        .pointer("/function/arguments")
                        .and_then(|v| v.as_str())
                        .unwrap_or("{}")
                        .to_string();
                    tracing::debug!(agent = %agent.name, tool = %name, "executing tool call");
                    // Log the RAW (possibly truncated) arguments for the
                    // record, not the sanitized "{}".
                    let logged_args = invalid.get(&id).map(String::as_str).unwrap_or(&args);
                    agent.log.tool_call(&name, logged_args).await;

                    if invalid.contains_key(&id) {
                        // Never execute a call whose arguments we could not
                        // parse; the model must resend (or stop).
                        let note = if resp.finish_reason.as_deref() == Some("length") {
                            "The model's output was cut off by the token limit before this tool call was complete, so its arguments are incomplete and the command was NOT executed. Break the work into smaller steps: write files in small pieces and run one short command at a time."
                        } else {
                            "The model produced invalid JSON for this tool call's arguments, so the call was NOT executed. Resend the tool call with valid JSON arguments."
                        };
                        agent.log.tool_result(&name, note).await;
                        state.append(types::tool_result(&id, note));
                        save(agent, state).await;
                        if shutdown.triggered() {
                            agent.log.event("shutdown while executing tools").await;
                            return;
                        }
                        continue;
                    }

                    // Abortable: a shutdown drops the in-flight tool (its
                    // child process, if any, is killed via kill_on_drop).
                    let exec = tools::execute_tool(agent, &name, &args);
                    tokio::pin!(exec);
                    let result = tokio::select! {
                        result = &mut exec => result,
                        _ = shutdown.wait() => {
                            agent.log.event("shutdown during tool execution").await;
                            return;
                        }
                        _ = tokio::time::sleep(SLOT_TOOL_GRACE) => {
                            // Long tool: give the slot up so other agents can
                            // infer, then keep waiting for the tool.
                            release_slot(slot);
                            agent.log.event(&format!(
                                "tool still running after {}s; inference slot released",
                                SLOT_TOOL_GRACE.as_secs()
                            ))
                            .await;
                            tokio::select! {
                                result = &mut exec => result,
                                _ = shutdown.wait() => {
                                    agent.log.event("shutdown during tool execution").await;
                                    return;
                                }
                            }
                        }
                    };
                    agent.log.tool_result(&name, &result).await;
                    state.append(types::tool_result(&id, &result));
                    save(agent, state).await;
                    if shutdown.triggered() {
                        agent.log.event("shutdown while executing tools").await;
                        return;
                    }
                }
            }
            // Auto-compaction: the request that produced these calls already
            // used more context than the threshold. A long tool may have
            // released the slot; re-acquire it — compaction never runs
            // slot-free.
            if state
                .last_prompt_tokens
                .is_some_and(|t| t > agent.compact_threshold_tokens)
            {
                ensure_slot(agent, shutdown, slot).await;
                match compact_now(agent, system, state, shutdown, slot).await {
                    Ok(Some((before, after))) => {
                        agent.log.compacted(before, after).await;
                        save(agent, state).await;
                    }
                    Ok(None) => {}
                    Err(LlmError::Aborted) => {
                        agent.log.event("shutdown during auto-compaction").await;
                    }
                    Err(e) => {
                        tracing::warn!(
                            agent = %agent.name,
                            error = %e,
                            "auto-compaction failed; will retry on the next trigger"
                        );
                        agent.log.event(&format!("auto-compaction failed: {e}")).await;
                    }
                }
            }
        }
        None => {
            // The model stopped: record the turn.
            state.append(types::assistant_msg(
                resp.content.as_deref(),
                None,
                resp.reasoning.as_deref(),
            ));
            save(agent, state).await;
            // Sub-agent bail (§16.1): the plain-text turn is the report. Send
            // it to the parent, mark paused, and wait to be woken. The parent
            // relaunches with create_subagent (same history, new prompt).
            if let Some(parent) = agent.core.parent_of(&agent.name).await {
                let report = match resp.content.as_deref() {
                    Some(c) if !c.trim().is_empty() => c.to_string(),
                    _ => "(no report)".to_string(),
                };
                let wrapped = format!(
                    "<subagent-bail from=\"{}\">{}</subagent-bail>",
                    agent.name, report
                );
                match agent
                    .bus
                    .send(&agent.name, &parent, MessageKind::Personal, &wrapped)
                    .await
                {
                    Ok(()) => {
                        agent
                            .log
                            .event(&format!(
                                "bailed; report sent to {parent}; pausing until woken"
                            ))
                            .await;
                    }
                    Err(e) => {
                        tracing::error!(agent = %agent.name, %e, "failed to deliver bail report");
                        agent
                            .log
                            .event(&format!("failed to deliver bail report to {parent}: {e}"))
                            .await;
                    }
                }
                agent.core.mark_paused(&agent.name).await;
                return;
            }
            // Roots have no stop condition, but an immediate re-prompt would
            // just burn an inference slot on an agent that just said it has
            // nothing to do. Compact, then pause: a timer-delivered check-in
            // self-message asks ~3 minutes later whether the reason for
            // pausing still holds, and its arrival wakes the agent at HIGH
            // priority through the normal message path.
            if state.history.len() >= 6 {
                match compact_now(agent, system, state, shutdown, slot).await {
                    Ok(Some((before, after))) => {
                        agent.log.compacted(before, after).await;
                    }
                    Ok(None) => {}
                    Err(LlmError::Aborted) => {
                        agent.log.event("shutdown during stop-compaction").await;
                        return;
                    }
                    Err(e) => {
                        tracing::warn!(agent = %agent.name, error = %e, "compaction on stop failed");
                        agent.log.event(&format!("compaction on stop failed: {e}")).await;
                    }
                }
            }
            if shutdown.triggered() {
                agent.log.event("shutdown before idle pause").await;
                return;
            }
            match agent
                .core
                .schedule(&agent.name, &agent.name, IDLE_CHECK_TEXT, IDLE_PAUSE_SECS)
                .await
            {
                Ok(fire_at) => {
                    // The timer is durable before the pause is, so a crash
                    // can never leave a paused agent without a wake-up.
                    agent.core.mark_paused(&agent.name).await;
                    agent.log
                        .event(&format!(
                            "stopped with no tool call; paused until the check-in fires (+{IDLE_PAUSE_SECS}s)"
                        ))
                        .await;
                    tracing::info!(agent = %agent.name, fire_at, "root idle; paused for check-in");
                }
                Err(e) => {
                    // Unreachable for a running agent, but never risk a
                    // paused agent with no wake-up: fall back to the
                    // immediate re-prompt.
                    tracing::error!(
                        agent = %agent.name,
                        %e,
                        "check-in scheduling failed; re-prompting immediately"
                    );
                    agent
                        .log
                        .event(&format!("check-in scheduling failed ({e}); re-prompting immediately"))
                        .await;
                    state.append(types::user_msg(REPROMPT));
                    state.last_prompt_tokens = None;
                    save(agent, state).await;
                }
            }
        }
    }
}

/// One LLM turn with the context-exceeded protocol: on a context-length
/// error, compact once, then prune (reasoning, then largest tool results,
/// one per level) until the request fits or nothing more is prunable.
async fn llm_turn(
    agent: &Agent,
    system: &str,
    state: &mut AgentState,
    tools: &Value,
    shutdown: &Shutdown,
    slot: &Slot,
) -> Result<ChatResponse, LlmError> {
    let mut prune = 0usize;
    let mut compacted = false;
    // The response is logged live as it streams (one section per HTTP
    // attempt, including failed ones).
    let mut section = agent.log.stream_section();
    // One-shot: a malformed-arguments 500 is repaired by sanitizing the
    // history; a second occurrence means the repair did not help, so it
    // falls through to the generic error path (sleep + retry at the top
    // level) instead of spinning here.
    let mut malformed_handled = false;
    loop {
        let req = state.request_messages(system);
        let pruned = compaction::prune_request(&req, prune);
        let chat = agent.client.chat(pruned, Some(tools), Some(&mut section));
        tokio::pin!(chat);
        let chat_result = tokio::select! {
            r = &mut chat => r,
            _ = shutdown.wait() => return Err(LlmError::Aborted),
        };
        match chat_result {
            Ok(resp) => {
                if let Some(t) = resp.prompt_tokens {
                    state.last_prompt_tokens = Some(t);
                }
                return Ok(resp);
            }
            Err(LlmError::ContextExceeded(e)) => {
                tracing::warn!(agent = %agent.name, error = %e, "context exceeded; compacting/pruning");
                if !compacted {
                    match compact_now(agent, system, state, shutdown, slot).await {
                        Ok(Some((before, after))) => {
                            agent.log.compacted(before, after).await;
                            compacted = true;
                            let req = state.request_messages(system);
                            prune = compaction::prune_level_to_fit(&req, agent.context_window);
                            continue;
                        }
                        Ok(None) => {
                            // Nothing worth compacting yet: go straight to
                            // pruning.
                            compacted = true;
                        }
                        Err(LlmError::Aborted) => return Err(LlmError::Aborted),
                        Err(e) => {
                            // Compaction itself failed (even it can't fit):
                            // fall through to pure pruning.
                            tracing::warn!(
                                agent = %agent.name,
                                error = %e,
                                "compaction failed; falling back to pruning"
                            );
                            compacted = true;
                        }
                    }
                }
                let max = compaction::max_prune_level(&state.request_messages(system));
                if prune >= max {
                    tracing::error!(
                        agent = %agent.name,
                        prune,
                        max,
                        "request still exceeds context at max prune level; backing off"
                    );
                    interruptible_sleep(shutdown, 5).await;
                    if shutdown.triggered() {
                        return Err(LlmError::Aborted);
                    }
                    return Err(LlmError::ContextExceeded(e));
                }
                prune += 1;
            }
            Err(LlmError::MalformedToolArgs(e)) if !malformed_handled => {
                malformed_handled = true;
                tracing::warn!(
                    agent = %agent.name,
                    error = %e,
                    "server rejected malformed tool-call arguments; sanitizing history and retrying"
                );
                let fixed = state.sanitize_tool_args();
                save(agent, state).await;
                agent.log
                    .event(&format!(
                        "server rejected malformed tool-call arguments ({fixed} repaired in history); retrying"
                    ))
                    .await;
                continue;
            }
            Err(e) => return Err(e),
        }
    }
}

/// Compact the history: a tool-less summarizer call, then replace the
/// history with `[summary user message, tail…]`. Returns `Ok(None)` when
/// the history is too small to be worth summarizing, otherwise
/// `Ok((before, after))` message counts.
/// Compact the history: a tool-less summarizer call, then replace the
/// history with `[summary user message, tail…]`. Returns `Ok(None)` when
/// the history is too small to be worth summarizing, otherwise
/// `Ok((before, after))` message counts. The caller's inference slot is
/// held for the summarizer call — compaction never runs slot-free.
async fn compact_now(
    agent: &Agent,
    system: &str,
    state: &mut AgentState,
    shutdown: &Shutdown,
    _slot: &Slot,
) -> Result<Option<(usize, usize)>, LlmError> {
    if state.history.len() < 4 {
        return Ok(None);
    }
    agent.log.compaction_started(state.history.len()).await;
    let req = compaction::summary_request(system, &state.history);
    let max_level = compaction::max_prune_level(&req);
    let mut level = 0usize;
    for attempt in 0..31u32 {
        let chat = agent
            .client
            .chat(compaction::prune_request(&req, level), None, None);
        tokio::pin!(chat);
        let chat_result = tokio::select! {
            r = &mut chat => r,
            _ = shutdown.wait() => return Err(LlmError::Aborted),
        };
        match chat_result {
            Ok(resp) => {
                let summary = resp.content.unwrap_or_default();
                if summary.trim().is_empty() {
                    return Err(LlmError::Fatal("summarizer returned empty content".into()));
                }
                let tail = compaction::cut_tail(&state.history, compaction::COMPACT_TAIL);
                let before = state.history.len();
                let mut new_history = Vec::with_capacity(tail.len() + 1);
                new_history.push(types::user_msg(&format!(
                    "{}\n{}",
                    SUMMARY_PREFIX,
                    summary.trim()
                )));
                new_history.extend(tail.iter().cloned());
                let after = new_history.len();
                state.history = new_history;
                state.last_prompt_tokens = None;
                tracing::info!(
                    agent = %agent.name,
                    attempt,
                    level,
                    before,
                    after,
                    "compacted history"
                );
                return Ok(Some((before, after)));
            }
            Err(LlmError::ContextExceeded(e)) => {
                if level >= max_level {
                    return Err(LlmError::ContextExceeded(e));
                }
                level += 1;
            }
            Err(e) => return Err(e),
        }
    }
    Err(LlmError::Fatal("compaction: prune-level retry budget exhausted".into()))
}

async fn save(agent: &Agent, state: &AgentState) {
    if let Err(e) = agent.store.save_agent(state).await {
        tracing::error!(agent = %agent.name, %e, "failed to save agent state");
    }
}

/// Sleep `secs`, waking early when a shutdown is requested.
async fn interruptible_sleep(shutdown: &Shutdown, secs: u64) {
    tokio::select! {
        _ = tokio::time::sleep(Duration::from_secs(secs)) => {}
        _ = shutdown.wait() => {}
    }
}

/// Release the caller's inference slot, replacing it with an inert one so
/// the reference stays usable (compaction re-acquires via `ensure_slot`).
fn release_slot(slot: &mut Slot) {
    drop(std::mem::replace(slot, Slot::released()));
}

/// Re-acquire the inference slot if a long-running tool released it. Raced
/// with shutdown: on shutdown the slot stays released (the caller's LLM
/// request aborts anyway).
async fn ensure_slot(agent: &Agent, shutdown: &Shutdown, slot: &mut Slot) {
    if slot.is_held() {
        return;
    }
    let key = agent.core.sched_key(&agent.name).await;
    *slot = tokio::select! {
        s = agent.sched.acquire(&agent.name, key) => s,
        _ = shutdown.wait() => Slot::released(),
    };
}
