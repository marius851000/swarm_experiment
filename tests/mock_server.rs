//! Integration test: a full two-agent swarm run against an in-process,
//! stateless OpenAI-compatible mock server.
//!
//! End-to-end coverage:
//! - tool calls executed (run_command via the unsandboxed dev path),
//! - message passing in both directions (send_message),
//! - compaction (the mock returns a canned summary for tool-less calls),
//! - the context-exceeded protocol (the mock 400s with a context-size error
//!   for marker-less requests of 5+ messages),
//! - crash survival: state is persisted to `--dir`, the swarm is restarted
//!   from the same directory and must resume coherently.
//! - sub-agent lifecycle: create_subagent → the child bails with a plain-text
//!   report → the parent wakes it with a message.
//!
//! Mock rules (in order, per request):
//! - Rule 1: no `tools` in the body -> 200, canned summary (compaction call).
//! - Rule 2: a user message contains the summary marker -> scripted cycle:
//!   last msg = tool result with "hello-swarm" -> send_message to the other
//!   agent; last msg = tool result with "delivered to" -> plain text (stop);
//!   last msg = user -> run_command `echo hello-swarm`; otherwise -> plain
//!   text (stop).
//! - Rule 3: otherwise, messages.len() >= 5 -> 400 context-size error.
//! - Rule 4: otherwise -> 200, run_command `echo hello-swarm`.
//!
//! Rule 3's `>= 5` gate is load-bearing: it lets each fresh agent make a few
//! turns before the first 400, which is what triggers the first compaction
//! (rule 1) and installs the marker that rule 2 keys on.

use std::path::{Path, PathBuf};
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::extract::{Json, Request};
use axum::http::{header::CONTENT_TYPE, StatusCode};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::post;
use axum::Router;
use serde_json::{json, Value};

use swarm::agent::SUMMARY_PREFIX;
use swarm::config::Config;
use swarm::swarm::Swarm;

const ROSTER: [&str; 2] = ["agent-0", "agent-1"];
const STEADY_STATE_SECS: u64 = 60;
const RESTART_OBSERVE_SECS: u64 = 10;

/// `choices[0].message` is plain text.
fn text_response(content: &str) -> Value {
    json!({
        "id": "mock",
        "choices": [{
            "message": { "role": "assistant", "content": content },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 100, "completion_tokens": 5 }
    })
}

/// `choices[0].message` is a single tool call. `arguments` is a JSON-encoded
/// string, as real endpoints send it.
fn tool_call_response(name: &str, arguments: &str) -> Value {
    json!({
        "id": "mock",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": { "name": name, "arguments": arguments }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": { "prompt_tokens": 100, "completion_tokens": 5 }
    })
}

/// 400 body shaped like an OpenAI error; the message matches
/// `swarm::llm::is_context_error` ("token count", "exceeds the model").
fn context_error_body() -> Value {
    json!({
        "error": {
            "message": "Requested token count 999999 exceeds the model's context size of 1000.",
            "type": "invalid_request_error"
        }
    })
}

/// The first invalid `function.arguments` string in the request's history,
/// if any.
fn find_bad_tool_args(messages: &[Value]) -> Option<String> {
    for m in messages {
        let Some(calls) = m.get("tool_calls").and_then(Value::as_array) else {
            continue;
        };
        for c in calls {
            let Some(args) = c.pointer("/function/arguments").and_then(Value::as_str) else {
                continue;
            };
            if serde_json::from_str::<Value>(args).is_err() {
                return Some(args.to_string());
            }
        }
    }
    None
}

/// 500 body shaped exactly like llama.cpp's rejection of a request whose
/// history contains tool calls with unparseable JSON arguments (integer
/// `code`: async-openai cannot parse it, so it surfaces as a raw body).
fn malformed_args_error_body(bad: &str) -> Value {
    json!({
        "error": {
            "code": 500,
            "message": format!(
                "Failed to parse tool call arguments as JSON: [json.exception.parse_error.101] \
                 parse error at line 1, column 1: syntax error while parsing value - invalid \
                 string: missing closing quote; last read: '{bad}'"
            ),
            "type": "server_error"
        }
    })
}

/// Middleware: when the request carries `"stream": true`, replay the
/// handler's JSON completion as an SSE chunk stream (the way llama.cpp and
/// OpenAI do). Error responses pass through as plain JSON, exactly like a
/// real server that rejects the request before streaming starts.
async fn sse_middleware(req: Request, next: Next) -> Response {
    let (parts, body) = req.into_parts();
    let bytes = to_bytes(body, 64 * 1024 * 1024).await.unwrap_or_default();
    let stream = serde_json::from_slice::<Value>(&bytes)
        .ok()
        .and_then(|v| v.get("stream").and_then(Value::as_bool))
        .unwrap_or(false);
    let req = Request::from_parts(parts, Body::from(bytes));
    let resp = next.run(req).await;
    if !stream || !resp.status().is_success() {
        return resp;
    }
    let (parts, body) = resp.into_parts();
    let bytes = to_bytes(body, 64 * 1024 * 1024).await.unwrap_or_default();
    match serde_json::from_slice::<Value>(&bytes) {
        Ok(value) => sse_response(&value),
        Err(_) => Response::from_parts(parts, Body::from(bytes)),
    }
}

fn sse_response(resp: &Value) -> Response {
    let choice = resp.pointer("/choices/0");
    let message = choice.and_then(|c| c.get("message"));
    let finish = choice
        .and_then(|c| c.get("finish_reason"))
        .cloned()
        .unwrap_or(Value::Null);
    let chunk = |delta: Value| {
        json!({
            "id": "mock",
            "choices": [{ "index": 0, "delta": delta, "finish_reason": Value::Null }]
        })
    };
    let mut out = String::new();
    out.push_str(&format!("data: {}\n\n", chunk(json!({ "role": "assistant" }))));
    append_reasoning_chunk(&mut out, message, &chunk);
    append_content_chunks(&mut out, message, &chunk);
    append_tool_call_chunks(&mut out, message, &chunk);
    append_final_chunk(&mut out, &finish, resp);
    out.push_str("data: [DONE]\n\n");
    sse_http_response(out)
}

/// A handler that replays the live-run failure mode: the first response is
/// a `run_command` tool call whose arguments are truncated mid-string
/// (invalid JSON, `finish_reason: "length"`); afterwards it stops. It also
/// rejects any request still carrying the poisoned arguments, exactly like
/// llama.cpp does.
async fn truncated_handler(Json(body): Json<Value>) -> (StatusCode, Json<Value>) {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    // Faithful: a poisoned history is rejected with the server error.
    if let Some(bad) = find_bad_tool_args(&messages) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(malformed_args_error_body(&bad)),
        );
    }

    // Once the agent has processed the truncated call (a tool result with
    // the "NOT executed" note is in the history), stop.
    let seen_note = messages.iter().any(|m| {
        m.get("role").and_then(Value::as_str) == Some("tool")
            && m.get("content")
                .and_then(Value::as_str)
                .is_some_and(|c| c.contains("NOT executed"))
    });
    if seen_note {
        return (StatusCode::OK, Json(text_response("truncation handled")));
    }

    // First request: the truncated tool call.
    (
        StatusCode::OK,
        Json(json!({
            "id": "mock",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "run_command",
                            "arguments": "{\"command\":\"python3 - <<'EOF'\\nprint("
                        }
                    }]
                },
                "finish_reason": "length"
            }],
            "usage": { "prompt_tokens": 100, "completion_tokens": 5 }
        })),
    )
}

/// A handler that holds the request for 120 s (longer than any test
/// deadline) so in-flight requests are guaranteed to be in flight when
/// `shutdown()` is called.
async fn slow_handler(Json(_body): Json<Value>) -> (StatusCode, Json<Value>) {
    tokio::time::sleep(Duration::from_secs(120)).await;
    (StatusCode::OK, Json(text_response("slow done")))
}

async fn chat_handler(Json(body): Json<Value>) -> (StatusCode, Json<Value>) {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    // Faithfulness: llama.cpp rejects any request whose history contains
    // tool calls with invalid JSON arguments (500). A regression that
    // stores a truncated generation would fail the test the same way the
    // live run did.
    if let Some(bad) = find_bad_tool_args(&messages) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(malformed_args_error_body(&bad)),
        );
    }

    let has_tools = body
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());

    // Rule 1: compaction (tool-less) call -> canned summary.
    if !has_tools {
        return (
            StatusCode::OK,
            Json(text_response(
                "GOAL: test\nDONE: none\nIN PROGRESS: none\nKEY FACTS & DECISIONS: none\n\
                 OPEN QUESTIONS: none\nPENDING MESSAGES: none\nNEXT STEPS: continue",
            )),
        );
    }

    let me = parse_own_name(&messages);
    let other = ROSTER
        .iter()
        .find(|n| **n != me)
        .copied()
        .unwrap_or(ROSTER[1]);

    let has_marker = messages.iter().any(|m| {
        m.get("role").and_then(Value::as_str) == Some("user")
            && m
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|c| c.contains(SUMMARY_PREFIX))
    });

    // Rule 2: compacted history -> scripted cycle that keeps the agents
    // working and talking to each other forever.
    if has_marker {
        let last = messages.last();
        let last_content = last
            .and_then(|m| m.get("content").and_then(Value::as_str))
            .unwrap_or("");
        let last_role = last
            .and_then(|m| m.get("role").and_then(Value::as_str))
            .unwrap_or("");

        if last_role == "tool" && last_content.contains("hello-swarm") {
            let args = format!("{{\"to\":\"{other}\",\"text\":\"hello back from {me}\"}}");
            return (StatusCode::OK, Json(tool_call_response("send_message", &args)));
        }
        if last_role == "tool" && last_content.contains("delivered to") {
            return (StatusCode::OK, Json(text_response("done for now")));
        }
        if last_role == "user" {
            return (
                StatusCode::OK,
                Json(tool_call_response(
                    "run_command",
                    "{\"command\":\"echo hello-swarm\"}",
                )),
            );
        }
        return (StatusCode::OK, Json(text_response("thinking...")));
    }

    // Rule 3: un-compacted history that has grown -> context-size error,
    // forcing the compact-then-retry protocol.
    if messages.len() >= 5 {
        return (StatusCode::BAD_REQUEST, Json(context_error_body()));
    }

    // Rule 4: early turns.
    (
        StatusCode::OK,
        Json(tool_call_response("run_command", "{\"command\":\"echo hello-swarm\"}")),
    )
}

/// The agent's name appears as the prefix of its system prompt:
/// "You are agent-0, one of 2 cooperating AI agents...".
fn parse_own_name(messages: &[Value]) -> String {
    for m in messages.iter().filter(|m| {
        m.get("role")
            .and_then(Value::as_str)
            .is_some_and(|r| r == "system")
    }) {
        let content = match m.get("content").and_then(Value::as_str) {
            Some(c) => c,
            None => continue,
        };
        if let Some(rest) = content.strip_prefix("You are ") {
            if let Some(name) = rest.split(',').next() {
                if ROSTER.contains(&name) {
                    return name.to_string();
                }
            }
        }
    }
    ROSTER[0].to_string()
}

/// Bind the mock on an ephemeral localhost port; returns the base URL
/// (without `/v1`). The server task lives for the process lifetime.
async fn start_mock_server() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("binding mock server");
    let addr = listener.local_addr().expect("local addr");
    let app = Router::new()
        .route("/v1/chat/completions", post(chat_handler))
        .layer(middleware::from_fn(sse_middleware));
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            eprintln!("mock server stopped: {e}");
        }
    });
    format!("http://{addr}")
}

/// Like `start_mock_server`, but with the 120 s handler.
async fn start_slow_server() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("binding slow mock server");
    let addr = listener.local_addr().expect("local addr");
    let app = Router::new()
        .route("/v1/chat/completions", post(slow_handler))
        .layer(middleware::from_fn(sse_middleware));
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            eprintln!("slow mock server stopped: {e}");
        }
    });
    format!("http://{addr}")
}

/// Handler for the user-channel test: once the agent has seen the probe
/// message from the user (and has not already replied), it sends the user a
/// reply; afterwards it just thinks. The reply is keyed on the assistant's
/// own tool call in the history, so it happens exactly once.
async fn user_handler(Json(body): Json<Value>) -> (StatusCode, Json<Value>) {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    if let Some(bad) = find_bad_tool_args(&messages) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(malformed_args_error_body(&bad)),
        );
    }

    let saw_probe = messages.iter().any(|m| {
        m.get("role").and_then(Value::as_str) == Some("user")
            && m
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|c| c.contains("user-probe"))
    });
    let replied = messages.iter().any(|m| {
        m.get("role").and_then(Value::as_str) == Some("assistant")
            && m.get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|calls| calls.iter().any(|c| c.to_string().contains("agent got it")))
    });

    if saw_probe && !replied {
        return (
            StatusCode::OK,
            Json(tool_call_response(
                "send_message",
                "{\"to\":\"user\",\"text\":\"agent got it\"}",
            )),
        );
    }
    (StatusCode::OK, Json(text_response("thinking")))
}

/// Like `start_mock_server`, but with the user-channel handler.
async fn start_user_server() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("binding user mock server");
    let addr = listener.local_addr().expect("local addr");
    let app = Router::new()
        .route("/v1/chat/completions", post(user_handler))
        .layer(middleware::from_fn(sse_middleware));
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            eprintln!("user mock server stopped: {e}");
        }
    });
    format!("http://{addr}")
}

/// Like `start_mock_server`, but with the truncated-tool-call handler.
async fn start_trunc_server() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("binding trunc mock server");
    let addr = listener.local_addr().expect("local addr");
    let app = Router::new()
        .route("/v1/chat/completions", post(truncated_handler))
        .layer(middleware::from_fn(sse_middleware));
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            eprintln!("trunc mock server stopped: {e}");
        }
    });
    format!("http://{addr}")
}

/// Handler for the sub-agent lifecycle test. The root (`agent-0`) spawns a
/// sub-agent; the sub (`agent-0-1`) always answers with a plain-text turn,
/// which is a bail: its text is delivered to the parent as
/// `<subagent-bail from="agent-0-1">…</subagent-bail>` and the sub pauses.
/// The parent then wakes it with a `send_message`.
async fn subagent_handler(Json(body): Json<Value>) -> (StatusCode, Json<Value>) {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    if let Some(bad) = find_bad_tool_args(&messages) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(malformed_args_error_body(&bad)),
        );
    }

    // Compaction (tool-less) call -> canned summary.
    let has_tools = body
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    if !has_tools {
        return (
            StatusCode::OK,
            Json(text_response(
                "GOAL: test\nDONE: none\nIN PROGRESS: none\nKEY FACTS & DECISIONS: none\n\
                 OPEN QUESTIONS: none\nPENDING MESSAGES: none\nNEXT STEPS: continue",
            )),
        );
    }

    let me = messages
        .iter()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("system"))
        .and_then(|m| m.get("content").and_then(Value::as_str))
        .and_then(|c| c.strip_prefix("You are "))
        .and_then(|rest| rest.split(',').next())
        .unwrap_or("agent-0")
        .to_string();

    // The sub bails on every turn (plain text, no tool call).
    if me == "agent-0-1" {
        return (StatusCode::OK, Json(text_response("subtask done")));
    }

    // Parent script.
    let history_has = |needle: &str| {
        messages.iter().any(|m| {
            m.get("content")
                .and_then(Value::as_str)
                .is_some_and(|c| c.contains(needle))
        })
    };
    let woke = messages.iter().any(|m| {
        m.get("role").and_then(Value::as_str) == Some("assistant")
            && m.get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|calls| {
                    calls
                        .iter()
                        .any(|c| c.to_string().contains("wake up and continue"))
                })
    });
    let saw_bail = history_has("<subagent-bail from=\"agent-0-1\"");
    if saw_bail && !woke {
        return (
            StatusCode::OK,
            Json(tool_call_response(
                "send_message",
                "{\"to\":\"agent-0-1\",\"text\":\"wake up and continue\"}",
            )),
        );
    }
    if saw_bail || history_has("created sub-agent agent-0-1") {
        return (StatusCode::OK, Json(text_response("parent waiting")));
    }
    (
        StatusCode::OK,
        Json(tool_call_response(
            "create_subagent",
            "{\"prompt\":\"do the subtask\",\"dedicated_workspace\":true}",
        )),
    )
}

/// Like `start_mock_server`, but with the sub-agent lifecycle handler.
async fn start_subagent_server() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("binding subagent mock server");
    let addr = listener.local_addr().expect("local addr");
    let app = Router::new()
        .route("/v1/chat/completions", post(subagent_handler))
        .layer(middleware::from_fn(sse_middleware));
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            eprintln!("subagent mock server stopped: {e}");
        }
    });
    format!("http://{addr}")
}

/// A handler whose agent never stops: every response is a `run_command`
/// tool call, so the agent is always mid-task (never paused) — exactly the
/// state the restart notice must reach.
async fn busy_handler(Json(_body): Json<Value>) -> (StatusCode, Json<Value>) {
    (
        StatusCode::OK,
        Json(tool_call_response("run_command", "{\"command\":\"true\"}")),
    )
}

/// Like `start_mock_server`, but with the never-stops handler.
async fn start_busy_server() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("binding busy mock server");
    let addr = listener.local_addr().expect("local addr");
    let app = Router::new()
        .route("/v1/chat/completions", post(busy_handler))
        .layer(middleware::from_fn(sse_middleware));
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            eprintln!("busy mock server stopped: {e}");
        }
    });
    format!("http://{addr}")
}

fn agent_state_path(dir: &Path, name: &str) -> PathBuf {
    dir.join("state").join("agents").join(format!("{name}.json"))
}

fn read_state(dir: &Path, name: &str) -> Option<(Vec<u8>, Value)> {
    let raw = std::fs::read(agent_state_path(dir, name)).ok()?;
    let value = serde_json::from_slice::<Value>(&raw).ok()?;
    Some((raw, value))
}

/// True if any message in the agent state's history contains `needle` in its
/// content. Checked on the parsed value, not the raw file bytes: the state
/// file is JSON, so quotes inside message text are escaped and a raw
/// substring search for the `<swarm-message from="…">` tag would never match.
fn history_contains(v: &Value, needle: &str) -> bool {
    v["history"]
        .as_array()
        .is_some_and(|h| {
            h.iter().any(|m| {
                m.get("content")
                    .and_then(Value::as_str)
                    .is_some_and(|c| c.contains(needle))
            })
        })
}

/// True if the agent has received a swarm message from `from`.
fn received_from(v: &Value, from: &str) -> bool {
    history_contains(v, &format!("<swarm-message from=\"{from}\""))
}

/// Poll the persisted state until both agents have received a message from
/// the other and at least one has been compacted.
async fn await_steady_state(dir: &Path) -> Option<(Value, Value)> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(STEADY_STATE_SECS);
    while tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(250)).await;
        if let (Some((_, a)), Some((_, b))) =
            (read_state(dir, "agent-0"), read_state(dir, "agent-1"))
        {
            let bidirectional = received_from(&a, "agent-1") && received_from(&b, "agent-0");
            let compacted = history_contains(&a, SUMMARY_PREFIX)
                || history_contains(&b, SUMMARY_PREFIX);
            if bidirectional && compacted {
                return Some((a, b));
            }
        }
    }
    None
}

#[tokio::test]
async fn full_swarm_roundtrip() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("swarm=debug".parse().expect("filter directive")),
        )
        .try_init();
    let base_url = start_mock_server().await;
    let dir = std::env::temp_dir().join(format!("swarm-itest-{}", std::process::id()));
    let cleanup_dir = dir.clone();
    let _ = tokio::fs::remove_dir_all(&dir).await;

    let cfg = Config {
        agents: 2,
        dir: dir.clone(),
        base_url: format!("{base_url}/v1"),
        api_key: "test-key".into(),
        goal: Some("test goal".into()),
        names: Some(ROSTER.iter().map(|s| s.to_string()).collect()),
        model: "mock".into(),
        context_window: 2000,
        compact_threshold_tokens: 1500,
        max_output_bytes: 6144,
        max_parallel_inference: None,
        sandbox_net: false,
        unsafe_no_sandbox: true,
        log_level: "info".into(),
    };

    let outcome = tokio::time::timeout(Duration::from_secs(180), async move {
        // Phase 1: fresh start; run until steady state, then stop.
        let sw = Swarm::start(cfg.clone()).await.expect("first swarm start");
        let first = await_steady_state(&dir)
            .await
            .expect("swarm did not reach steady state within 60s");
        sw.shutdown().await;

        // Phase 2: restart from the same directory and let it run a bit.
        let sw = Swarm::start(cfg.clone()).await.expect("swarm restart from state");
        tokio::time::sleep(Duration::from_secs(RESTART_OBSERVE_SECS)).await;
        sw.shutdown().await;

        let a2 = read_state(&dir, "agent-0").expect("agent-0 state after restart");
        let b2 = read_state(&dir, "agent-1").expect("agent-1 state after restart");
        (first, (a2.1, b2.1), (a2.0, b2.0))
    })
    .await
    .expect("integration test exceeded 180s");

    let ((a1, b1), (a2, b2), (a2_raw, b2_raw)) = outcome;

    // Post-restart state must be valid, non-empty JSON for both agents.
    for (name, v) in [("agent-0", &a2), ("agent-1", &b2)] {
        let len = v["history"].as_array().map(Vec::len).unwrap_or(0);
        assert!(len > 0, "{name} history is empty after restart");
    }

    // Continuity: either the pre-restart history is a prefix of the
    // post-restart one (no compaction in between) or a compaction marker
    // is present (a stop-compaction rewrote the history, as designed).
    let prefix_ok = |old: &Value, new: &Value| {
        match (old["history"].as_array(), new["history"].as_array()) {
            (Some(o), Some(n)) => n.starts_with(o),
            _ => false,
        }
    };
    let a2s = String::from_utf8_lossy(&a2_raw);
    let b2s = String::from_utf8_lossy(&b2_raw);
    let marker_ok = a2s.contains(SUMMARY_PREFIX) || b2s.contains(SUMMARY_PREFIX);
    assert!(
        prefix_ok(&a1, &a2) || prefix_ok(&b1, &b2) || marker_ok,
        "post-restart state shows no continuity with the pre-restart state"
    );

    let _ = tokio::fs::remove_dir_all(&cleanup_dir).await;
}

/// Ctrl-C semantics: with LLM requests in flight, `shutdown()` must return
/// fast (the in-flight requests are aborted, a lost response is
/// acceptable), and every agent must have saved its state and written its
/// activity log.
#[tokio::test]
async fn shutdown_is_fast_while_requests_in_flight() {
    let _ = tracing_subscriber::fmt().with_max_level(tracing::Level::ERROR).try_init();
    let base_url = start_slow_server().await;
    let dir = std::env::temp_dir().join(format!("swarm-itest-slow-{}", std::process::id()));
    let _ = tokio::fs::remove_dir_all(&dir).await;

    let cfg = Config {
        agents: 2,
        dir: dir.clone(),
        base_url: format!("{base_url}/v1"),
        api_key: "test-key".into(),
        goal: Some("test goal".into()),
        names: Some(ROSTER.iter().map(|s| s.to_string()).collect()),
        model: "mock".into(),
        context_window: 2000,
        compact_threshold_tokens: 1500,
        max_output_bytes: 6144,
        max_parallel_inference: None,
        sandbox_net: false,
        unsafe_no_sandbox: true,
        log_level: "error".into(),
    };

    let sw = Swarm::start(cfg).await.expect("slow swarm start");
    // Both agents are now inside a 120 s request.
    tokio::time::sleep(Duration::from_secs(3)).await;

    let t0 = tokio::time::Instant::now();
    sw.shutdown().await;
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_secs(10),
        "shutdown took {elapsed:?} (in-flight requests should be aborted)"
    );

    // State was saved and the per-agent activity logs exist and are non-empty.
    for name in ROSTER {
        let raw = std::fs::read(agent_state_path(&dir, name))
            .unwrap_or_else(|e| panic!("missing state file for {name}: {e}"));
        assert!(!raw.is_empty(), "{name} state file is empty");
        let log = std::fs::read_to_string(dir.join("logs").join(format!("{name}.md")))
            .unwrap_or_else(|e| panic!("missing activity log for {name}: {e}"));
        assert!(log.contains("run started"), "{name} log has no run-started section");
        assert!(log.contains("run stopped"), "{name} log has no run-stopped section");
        }

        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    /// A generation truncated mid-tool-call (invalid JSON arguments, llama.cpp
    /// style) must not poison the conversation: the agent sanitizes the call in
    /// its history, records why the command was not executed, and keeps working.
    #[tokio::test]
    async fn truncated_tool_call_recovers() {
        let _ = tracing_subscriber::fmt().with_max_level(tracing::Level::ERROR).try_init();
        let base_url = start_trunc_server().await;
        let dir = std::env::temp_dir().join(format!("swarm-itest-trunc-{}", std::process::id()));
        let _ = tokio::fs::remove_dir_all(&dir).await;

        let cfg = Config {
            agents: 1,
            dir: dir.clone(),
            base_url: format!("{base_url}/v1"),
            api_key: "test-key".into(),
            goal: Some("test goal".into()),
            names: Some(vec!["agent-0".to_string()]),
            model: "mock".into(),
            context_window: 2000,
            compact_threshold_tokens: 1500,
            max_output_bytes: 6144,
            max_parallel_inference: None,
            sandbox_net: false,
            unsafe_no_sandbox: true,
            log_level: "error".into(),
        };

        let sw = Swarm::start(cfg).await.expect("trunc swarm start");

        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        let recovered = loop {
            if tokio::time::Instant::now() > deadline {
                break false;
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
            if let Some((_, v)) = read_state(&dir, "agent-0") {
                let history = v["history"].as_array().cloned().unwrap_or_default();
                let sanitized = history.iter().any(|m| {
                    m.get("role").and_then(Value::as_str) == Some("assistant")
                        && m.get("tool_calls")
                            .and_then(Value::as_array)
                            .is_some_and(|calls| {
                                calls.iter().any(|c| {
                                    c.pointer("/function/arguments")
                                        .and_then(Value::as_str)
                                        == Some("{}")
                                })
                            })
                });
                let explained = history.iter().any(|m| {
                    m.get("role").and_then(Value::as_str) == Some("tool")
                        && m.get("content")
                            .and_then(Value::as_str)
                            .is_some_and(|c| c.contains("NOT executed"))
                });
                if sanitized && explained {
                    break true;
                }
            }
        };
        sw.shutdown().await;

        assert!(
            recovered,
            "agent did not recover from the truncated tool call within 30s"
        );

        // The activity log records the raw truncated arguments for the record.
        let log = std::fs::read_to_string(dir.join("logs").join("agent-0.md"))
            .unwrap_or_else(|e| panic!("missing activity log: {e}"));
        assert!(
            log.contains("python3 - <<'EOF'"),
            "log lacks the raw truncated arguments"
        );

        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

/// User channel end-to-end: a line written to `user/input.txt` is broadcast to
/// the agent (visible in its persisted history), the relay records it in
/// `user/output.md` and clears the input file; the agent's `send_message`
/// reply to `user` also lands in `user/output.md`.
#[tokio::test]
async fn user_channel_roundtrip() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("swarm=debug".parse().expect("filter directive")),
        )
        .try_init();
    let base_url = start_user_server().await;
    let dir = std::env::temp_dir().join(format!("swarm-itest-user-{}", std::process::id()));
    let cleanup_dir = dir.clone();
    let input_dir = dir.clone();
    let _ = tokio::fs::remove_dir_all(&dir).await;

    let cfg = Config {
        agents: 1,
        dir: dir.clone(),
        base_url: format!("{base_url}/v1"),
        api_key: "test-key".into(),
        goal: Some("user channel test".into()),
        names: Some(vec!["agent-0".into()]),
        model: "mock".into(),
        context_window: 2000,
        compact_threshold_tokens: 1500,
        max_output_bytes: 6144,
        max_parallel_inference: None,
        sandbox_net: false,
        unsafe_no_sandbox: true,
        log_level: "info".into(),
    };

    let outcome = tokio::time::timeout(Duration::from_secs(90), async move {
        let sw = Swarm::start(cfg).await.expect("swarm start");
        tokio::fs::write(dir.join("user").join("input.txt"), "user-probe\n")
            .await
            .expect("writing user input");

        // Poll until output.md holds both sides of the conversation.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
        let mut out = String::new();
        while tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(250)).await;
            out = tokio::fs::read_to_string(dir.join("user").join("output.md"))
                .await
                .unwrap_or_default();
            if out.contains("· user")
                && out.contains("user-probe")
                && out.contains("· agent-0")
                && out.contains("agent got it")
            {
                break;
            }
        }
        sw.shutdown().await;
        // The append-only activity log proves receipt even if a later
        // compaction has summarized the user message out of the history.
        let log = std::fs::read_to_string(dir.join("logs").join("agent-0.md"))
            .unwrap_or_else(|e| panic!("missing activity log: {e}"));
        (out, log)
    })
    .await
    .expect("user channel test exceeded 90s");

    let (out, log) = outcome;
    assert!(
        out.contains("· user") && out.contains("user-probe"),
        "output.md lacks the user's message: {out}"
    );
    assert!(
        out.contains("· agent-0") && out.contains("agent got it"),
        "output.md lacks the agent's reply: {out}"
    );
    assert!(
        log.contains("message received (broadcast from user)") && log.contains("> user-probe"),
        "agent-0's activity log shows it never received the user's broadcast: {log}"
    );
    let input = std::fs::read_to_string(input_dir.join("user").join("input.txt")).unwrap_or_default();
    assert_eq!(input, "", "user input file was not cleared");
    let _ = tokio::fs::remove_dir_all(&cleanup_dir).await;
}

/// Sub-agent lifecycle end-to-end: `create_subagent` spawns `agent-0-1`, the
/// sub bails with a plain-text report (delivered to the parent as
/// `<subagent-bail from="agent-0-1">…</subagent-bail>`, sub pauses), and the
/// parent's `send_message` wakes it. The hierarchy is recorded in
/// `swarm.json` (parent, depth).
#[tokio::test]
async fn subagent_spawn_bail_wake() {
    let _ = tracing_subscriber::fmt().with_max_level(tracing::Level::ERROR).try_init();
    let base_url = start_subagent_server().await;
    let dir = std::env::temp_dir().join(format!("swarm-itest-sub-{}", std::process::id()));
    let cleanup_dir = dir.clone();
    let _ = tokio::fs::remove_dir_all(&dir).await;

    let cfg = Config {
        agents: 1,
        dir: dir.clone(),
        base_url: format!("{base_url}/v1"),
        api_key: "test-key".into(),
        goal: Some("subagent test".into()),
        names: Some(vec!["agent-0".into()]),
        model: "mock".into(),
        context_window: 2000,
        compact_threshold_tokens: 1500,
        max_output_bytes: 6144,
        max_parallel_inference: None,
        sandbox_net: false,
        unsafe_no_sandbox: true,
        log_level: "error".into(),
    };

    let outcome = tokio::time::timeout(Duration::from_secs(90), async move {
        let sw = Swarm::start(cfg).await.expect("swarm start");
        let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
        let mut swarm_json = String::new();
        let mut sub = None;
        while tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(250)).await;
            swarm_json =
                std::fs::read_to_string(dir.join("state").join("swarm.json")).unwrap_or_default();
            sub = read_state(&dir, "agent-0-1").map(|(_, v)| v);
            if let Some(s) = &sub {
                let woken = history_contains(s, "<swarm-message from=\"agent-0\"");
                let created = history_contains(s, "You were created by agent-0");
                if woken && created {
                    break;
                }
            }
        }
        sw.shutdown().await;
        // The parent's append-only log proves the bail arrived even if a
        // later compaction summarized it out of the parent's history.
        let parent_log =
            std::fs::read_to_string(dir.join("logs").join("agent-0.md")).unwrap_or_default();
        let sub_log =
            std::fs::read_to_string(dir.join("logs").join("agent-0-1.md")).unwrap_or_default();
        (swarm_json, sub, parent_log, sub_log)
    })
    .await
    .expect("subagent test exceeded 90s");

    let (swarm_json, sub, parent_log, sub_log) = outcome;
    let sj: Value = serde_json::from_str(&swarm_json).expect("swarm.json parses");
    let agents = sj["agents"].as_array().expect("agents list");
    assert!(
        agents.iter().any(|a| a == "agent-0-1"),
        "sub-agent not registered in swarm.json: {swarm_json}"
    );
    let meta = &sj["agents_meta"]["agent-0-1"];
    assert_eq!(meta["parent"], "agent-0", "sub-agent parent not recorded");
    assert_eq!(meta["depth"], 1, "sub-agent depth not recorded");

    assert!(
        parent_log.contains("message received (personal from agent-0-1)")
            && parent_log.contains("<subagent-bail from=\"agent-0-1\">")
            && parent_log.contains("subtask done"),
        "parent log lacks the bail report: {parent_log}"
    );

    let sub = sub.expect("sub-agent state file missing");
    assert!(
        history_contains(&sub, "You were created by agent-0"),
        "sub history lacks its creation prompt"
    );
    assert!(
        history_contains(&sub, "<swarm-message from=\"agent-0\""),
        "sub was never woken by its parent"
    );
    assert!(
        sub_log.contains("bailed; report sent to agent-0"),
        "sub log lacks the bail event: {sub_log}"
    );

    let _ = tokio::fs::remove_dir_all(&cleanup_dir).await;
}

/// Restart notice: an agent that was mid-task (not paused) when the swarm
/// stopped is told on reload that it was restarted and its in-flight work
/// was likely killed. The notice is a plain history append: it must NOT
/// raise the agent's priority (tier stays `normal` in swarm.json).
#[tokio::test]
async fn restart_notice_reaches_running_agents() {
    let _ = tracing_subscriber::fmt().with_max_level(tracing::Level::ERROR).try_init();
    let base_url = start_busy_server().await;
    let dir = std::env::temp_dir().join(format!("swarm-itest-restart-{}", std::process::id()));
    let cleanup_dir = dir.clone();
    let _ = tokio::fs::remove_dir_all(&dir).await;

    let cfg = Config {
        agents: 1,
        dir: dir.clone(),
        base_url: format!("{base_url}/v1"),
        api_key: "test-key".into(),
        goal: Some("restart notice test".into()),
        names: Some(vec!["agent-0".into()]),
        model: "mock".into(),
        context_window: 2000,
        compact_threshold_tokens: 1500,
        max_output_bytes: 6144,
        max_parallel_inference: None,
        sandbox_net: false,
        unsafe_no_sandbox: true,
        log_level: "error".into(),
    };

    let outcome = tokio::time::timeout(Duration::from_secs(60), async move {
        // Phase 1: fresh start; let the agent get a few turns in, then stop.
        let sw = Swarm::start(cfg.clone()).await.expect("first swarm start");
        tokio::time::sleep(Duration::from_secs(3)).await;
        sw.shutdown().await;

        // Phase 2: restart; the notice must be appended while the agent is
        // not paused.
        let sw = Swarm::start(cfg).await.expect("swarm restart");
        tokio::time::sleep(Duration::from_secs(3)).await;
        sw.shutdown().await;

        let state = read_state(&dir, "agent-0").map(|(_, v)| v).expect("agent-0 state");
        let swarm_json =
            std::fs::read_to_string(dir.join("state").join("swarm.json")).expect("swarm.json");
        (state, swarm_json)
    })
    .await
    .expect("restart-notice test exceeded 60s");

    let (state, swarm_json) = outcome;
    assert!(
        history_contains(&state, "<swarm-restarted>"),
        "restarted running agent was not told about the restart"
    );
    let sj: Value = serde_json::from_str(&swarm_json).expect("swarm.json parses");
    assert_eq!(
        sj["tiers"]["agent-0"], "normal",
        "the restart notice must not raise the agent's priority: {swarm_json}"
    );

    let _ = tokio::fs::remove_dir_all(&cleanup_dir).await;
}

fn append_reasoning_chunk(
    out: &mut String,
    message: Option<&Value>,
    chunk: &dyn Fn(Value) -> Value,
) {
    if let Some(r) = message
        .and_then(|m| m.get("reasoning_content"))
        .and_then(Value::as_str)
    {
        out.push_str(&format!("data: {}\n\n", chunk(json!({ "reasoning_content": r }))));
    }
}

fn append_content_chunks(
    out: &mut String,
    message: Option<&Value>,
    chunk: &dyn Fn(Value) -> Value,
) {
    if let Some(c) = message
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
    {
        for piece in split_chunks(c) {
            out.push_str(&format!("data: {}\n\n", chunk(json!({ "content": piece }))));
        }
    }
}

fn append_tool_call_chunks(
    out: &mut String,
    message: Option<&Value>,
    chunk: &dyn Fn(Value) -> Value,
) {
    let Some(tcs) = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
    else {
        return;
    };
    for (i, tc) in tcs.iter().enumerate() {
        let delta = json!({
            "tool_calls": [{
                "index": i,
                "id": tc.get("id").cloned().unwrap_or(json!(format!("call_{i}"))),
                "type": "function",
                "function": {
                    "name": tc.pointer("/function/name").cloned().unwrap_or(json!("")),
                    "arguments": tc.pointer("/function/arguments").cloned().unwrap_or(json!("{}"))
                }
            }]
        });
        out.push_str(&format!("data: {}\n\n", chunk(delta)));
    }
}

fn append_final_chunk(out: &mut String, finish: &Value, resp: &Value) {
    let final_chunk = json!({
        "id": "mock",
        "choices": [{ "index": 0, "delta": {}, "finish_reason": finish }],
        "usage": resp.get("usage").cloned().unwrap_or(Value::Null)
    });
    out.push_str(&format!("data: {}\n\n", final_chunk));
}

fn sse_http_response(out: String) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, "text/event-stream")
        .body(Body::from(out))
        .expect("static SSE response")
}

/// Split into ~8-char pieces on char boundaries so the client's delta
/// accumulation is actually exercised.
fn split_chunks(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut n = 0;
    for ch in s.chars() {
        cur.push(ch);
        n += 1;
        if n >= 8 {
            out.push(std::mem::take(&mut cur));
            n = 0;
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

use swarm::llm::{LlmClient, StreamSink};

/// A sink that records every callback, to assert deltas are forwarded per
/// chunk (not once at the end of the turn).
#[derive(Default)]
struct RecordingSink {
    events: Vec<(&'static str, String)>,
    finished: bool,
}

impl StreamSink for RecordingSink {
    fn started(&mut self, _attempt: u32) {}
    fn reasoning(&mut self, delta: &str) {
        self.events.push(("reasoning", delta.to_string()));
    }
    fn content(&mut self, delta: &str) {
        self.events.push(("content", delta.to_string()));
    }
    fn finished(&mut self, _finish_reason: Option<&str>, _prompt_tokens: Option<usize>) {
        self.finished = true;
    }
    fn failed(&mut self, _error: &str) {}
}

/// The client must forward each SSE delta to the sink as it arrives — the
/// per-agent log streams token-per-token. Regression: `chat_stream` used to
/// accumulate silently and never call the sink, so response text only
/// reached the log (if at all) when the turn ended.
#[tokio::test]
async fn streaming_forwards_deltas_to_sink() {
    let base = start_mock_server().await;
    let client = LlmClient::new(&format!("{base}/v1"), "key", "model");
    let mut sink = RecordingSink::default();
    let resp = client
        .chat(
            vec![json!({"role": "user", "content": "hi"})],
            None,
            Some(&mut sink),
        )
        .await
        .expect("streamed chat succeeds");
    assert!(sink.finished, "sink must see finished()");
    let content: Vec<String> = sink
        .events
        .iter()
        .filter(|(kind, _)| *kind == "content")
        .map(|(_, s)| s.clone())
        .collect();
    assert!(
        content.len() >= 2,
        "content must arrive as multiple deltas, got {content:?}"
    );
    assert_eq!(content.concat(), resp.content.as_deref().unwrap());
}
