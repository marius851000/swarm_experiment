//! async-openai wrapper: BYOT chat calls (streaming for agent turns, plain
//! for compaction) with retries, exponential backoff, and context-length
//! error classification.

use std::collections::BTreeMap;
use std::time::Duration;

use async_openai::config::OpenAIConfig;
use async_openai::error::OpenAIError;
use async_openai::Client;
use futures::StreamExt;
use serde_json::{json, Value};

/// A parsed chat-completion response.
#[derive(Debug, Clone)]
pub struct ChatResponse {
    pub content: Option<String>,
    /// Raw `tool_calls` array (absent for plain text responses).
    pub tool_calls: Option<Value>,
    /// `reasoning_content` echoed by the server (e.g. qwen3 via llama.cpp).
    /// Must be passed back on subsequent requests — the server is stateless.
    pub reasoning: Option<String>,
    /// `usage.prompt_tokens` from the response, when present.
    pub prompt_tokens: Option<usize>,
    /// `choices[0].finish_reason` (e.g. `"stop"`, `"tool_calls"`, `"length"`).
    /// `"length"` means the generation was cut off by the output limit —
    /// tool calls in the same response may have truncated arguments.
    pub finish_reason: Option<String>,
}

/// Errors that carry meaning for the agent loop.
#[derive(Debug, thiserror::Error)]
pub enum LlmError {
    /// The request exceeded the model's context length. Not retryable as-is;
    /// the agent must compact/prune.
    #[error("context length exceeded: {0}")]
    ContextExceeded(String),
    /// 429/5xx/transport/timeout. Retried with backoff inside `chat`.
    #[error("transient LLM error: {0}")]
    Transient(String),
    /// Anything else: bad arguments, auth errors, malformed responses.
    #[error("fatal LLM error: {0}")]
    Fatal(String),
    /// The server rejected the request because the history contains
    /// assistant tool calls with invalid JSON arguments (llama.cpp returns
    /// this as a 500). Not retryable as-is: the agent must sanitize its
    /// history (see `types::sanitize_tool_args`) and retry.
    #[error("server rejected malformed tool-call arguments: {0}")]
    MalformedToolArgs(String),
    /// The call was aborted because the swarm is shutting down. Not an
    /// error to report to the model — the agent loop stops instead.
    #[error("aborted by shutdown")]
    Aborted,
}

const MAX_RETRIES: u32 = 8;
const MAX_BACKOFF: Duration = Duration::from_secs(30);
/// Hard ceiling for a single request (a 100k-context generation can take a
/// while on a 27B model).
const REQUEST_TIMEOUT: Duration = Duration::from_secs(1800);
/// Idle ceiling between SSE chunks: a healthy generation emits tokens
/// continuously, so a longer silence means the connection is wedged.
const CHUNK_TIMEOUT: Duration = Duration::from_secs(600);

/// Receives streaming deltas as they arrive. Called synchronously between
/// awaits; implementations must stay cheap (a small append each).
pub trait StreamSink: Send {
    /// A new HTTP attempt begins. The client retries transient failures
    /// internally, so this can fire several times per `chat` call.
    fn started(&mut self, attempt: u32);
    fn reasoning(&mut self, delta: &str);
    fn content(&mut self, delta: &str);
    /// The stream completed normally.
    fn finished(&mut self, finish_reason: Option<&str>, prompt_tokens: Option<usize>);
    /// The attempt failed; the client may retry after this.
    fn failed(&mut self, error: &str);
}

/// Substrings (lowercased) that mark a response as a context-length error.
const CONTEXT_KEYWORDS: &[&str] = &[
    "context length",
    "context_length",
    "context size",
    "maximum context",
    "exceeds the maximum",
    "exceeds the model",
    "prompt is too long",
    "too many tokens",
    "token count",
    "longer than the model",
    "reduce the length",
];

pub fn is_context_error(message: &str) -> bool {
    let lower = message.to_lowercase();
    CONTEXT_KEYWORDS.iter().any(|k| lower.contains(k))
}

/// Marker (lowercased) for llama.cpp's rejection of requests whose history
/// contains tool calls with unparseable JSON arguments. llama.cpp raises it
/// as a 500 — retrying the same request is guaranteed to fail, so the
/// agent must repair its history instead.
const MALFORMED_TOOL_ARGS_MARKER: &str = "failed to parse tool call arguments";

pub fn is_malformed_tool_args_error(message: &str) -> bool {
    message.to_lowercase().contains(MALFORMED_TOOL_ARGS_MARKER)
}

pub struct LlmClient {
    client: Client<OpenAIConfig>,
    model: String,
}

impl LlmClient {
    /// Always explicit base URL + API key so `OPENAI_*` env fallbacks can
    /// never leak in (the swarm is configured via CLI only).
    pub fn new(base_url: &str, api_key: &str, model: &str) -> Self {
        let config = OpenAIConfig::new()
            .with_api_base(base_url.to_string())
            .with_api_key(api_key.to_string());
        Self {
            client: Client::with_config(config),
            model: model.to_string(),
        }
    }

    /// One chat completion. `tools` is omitted for tool-less calls (e.g.
    /// compaction summaries). When `sink` is given, the request is streamed
    /// and deltas are forwarded as they arrive; otherwise a plain
    /// non-streaming request is made. Transient errors are retried
    /// internally; `ContextExceeded` and `Fatal` are returned immediately.
    /// A failed streaming attempt discards its partial output and retries
    /// from scratch — nothing partial is ever returned.
    pub async fn chat(
        &self,
        messages: Vec<Value>,
        tools: Option<&Value>,
        mut sink: Option<&mut dyn StreamSink>,
    ) -> Result<ChatResponse, LlmError> {
        let mut attempt = 0u32;
        let mut backoff = Duration::from_secs(1);
        loop {
            attempt += 1;
            let mut body = json!({ "model": self.model, "messages": messages });
            if let Some(t) = tools {
                body["tools"] = t.clone();
            }
            if sink.is_some() {
                body["stream"] = json!(true);
                // Usage only arrives in a final chunk when this is set.
                body["stream_options"] = json!({ "include_usage": true });
            }

            let err = match sink.as_deref_mut() {
                Some(sink) => {
                    sink.started(attempt);
                    match self.chat_stream(&body, Some(sink)).await {
                        Ok(resp) => {
                            sink.finished(resp.finish_reason.as_deref(), resp.prompt_tokens);
                            return Ok(resp);
                        }
                        Err(e) => {
                            sink.failed(&e.to_string());
                            e
                        }
                    }
                }
                None => match self.chat_once(&body).await {
                    Ok(resp) => return Ok(resp),
                    Err(e) => e,
                },
            };

            let retryable = matches!(err, LlmError::Transient(_));
            if !retryable || attempt >= MAX_RETRIES {
                return Err(err);
            }
            tracing::warn!(
                attempt,
                error = %err,
                "LLM request failed (transient), retrying in {}s",
                backoff.as_secs()
            );
            tokio::time::sleep(backoff).await;
            backoff = (backoff * 2).min(MAX_BACKOFF);
        }
    }

    /// Plain (non-streaming) request, used for compaction summaries.
    async fn chat_once(&self, body: &Value) -> Result<ChatResponse, LlmError> {
        let value_result = tokio::time::timeout(
            REQUEST_TIMEOUT,
            self.client.chat().create_byot::<Value, Value>(body.clone()),
        )
        .await;
        match value_result {
            Ok(Ok(value)) => parse_response(value),
            Ok(Err(e)) => Err(classify(e)),
            Err(_) => Err(LlmError::Transient(format!(
                "request timed out after {}s",
                REQUEST_TIMEOUT.as_secs()
            ))),
        }
    }

    /// Streaming request: consume the SSE chunks, forward deltas to the
    /// sink, and assemble the final `ChatResponse`. A stream that ends
    /// without a `finish_reason` (connection dropped mid-generation) is a
    /// transient error — the partial output is discarded, never returned.
    async fn chat_stream(
        &self,
        body: &Value,
        mut sink: Option<&mut dyn StreamSink>,
    ) -> Result<ChatResponse, LlmError> {
        let stream_result = tokio::time::timeout(
            REQUEST_TIMEOUT,
            self.client
                .chat()
                .create_stream_byot::<Value, Value>(body.clone()),
        )
        .await;
        let mut stream = match stream_result {
            Ok(Ok(s)) => s,
            Ok(Err(e)) => return Err(classify(e)),
            Err(_) => {
                return Err(LlmError::Transient(format!(
                    "stream setup timed out after {}s",
                    REQUEST_TIMEOUT.as_secs()
                )))
            }
        };

        let mut acc = StreamAccumulator::default();
        loop {
            match tokio::time::timeout(CHUNK_TIMEOUT, stream.next()).await {
                Ok(Some(Ok(chunk))) => {
                    let deltas = acc.ingest(&chunk);
                    if let Some(sink) = sink.as_deref_mut() {
                        if let Some(r) = deltas.reasoning {
                            sink.reasoning(r);
                        }
                        if let Some(c) = deltas.content {
                            sink.content(c);
                        }
                    }
                }
                Ok(Some(Err(e))) => return Err(classify(e)),
                Ok(None) => {
                    return if acc.finish_reason.is_some() {
                        Ok(acc.finish())
                    } else {
                        Err(LlmError::Transient(
                            "stream ended without a finish_reason".into(),
                        ))
                    };
                }
                Err(_) => {
                    return Err(LlmError::Transient(format!(
                        "no SSE chunk for {}s",
                        CHUNK_TIMEOUT.as_secs()
                    )))
                }
            }
        }
    }
}

/// Classify an API error from its status code + message text. Pure, so the
/// exact llama.cpp bodies can be unit-tested without a server.
fn classify_api(status: u16, message: &str) -> LlmError {
    if is_context_error(message) {
        return LlmError::ContextExceeded(message.to_string());
    }
    if is_malformed_tool_args_error(message) {
        return LlmError::MalformedToolArgs(message.to_string());
    }
    if status == 429 || (500..600).contains(&status) {
        return LlmError::Transient(message.to_string());
    }
    LlmError::Fatal(message.to_string())
}

fn classify(e: OpenAIError) -> LlmError {
    match e {
        OpenAIError::Reqwest(req_err) => LlmError::Transient(req_err.to_string()),
        OpenAIError::ApiError(resp) => {
            let status = resp.status_code.as_u16();
            let message = format!("{}: {}", resp.status_code, resp.api_error.message);
            classify_api(status, &message)
        }
        // async-openai fails to parse some error envelopes (llama.cpp's
        // uses an integer `code`, where a string is expected) and hands us
        // the raw body. The body still carries the meaning, so classify
        // it directly: a context-size 400 must reach the compaction
        // protocol, a malformed-arguments 500 must reach history
        // sanitization — neither may be treated as a blind retry.
        OpenAIError::JSONDeserialize(err, body) => {
            if is_context_error(&body) {
                LlmError::ContextExceeded(format!(
                    "unparsable response: {err} (body: {})",
                    truncate_str(&body, 500)
                ))
            } else if is_malformed_tool_args_error(&body) {
                LlmError::MalformedToolArgs(format!(
                    "unparsable response: {err} (body: {})",
                    truncate_str(&body, 500)
                ))
            } else {
                LlmError::Transient(format!(
                    "unparsable response: {err} (body: {})",
                    truncate_str(&body, 500)
                ))
            }
        }
        OpenAIError::InvalidArgument(message) => LlmError::Fatal(message),
        other => LlmError::Transient(other.to_string()),
    }
}

fn truncate_str(s: &str, max: usize) -> &str {
    s.get(..max).unwrap_or(s)
}

fn parse_response(value: Value) -> Result<ChatResponse, LlmError> {
    let first = value
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|c| c.first())
        .ok_or_else(|| LlmError::Fatal("response has no choices".into()))?;
    let message = first
        .get("message")
        .ok_or_else(|| LlmError::Fatal("choice has no message".into()))?;

    let content = message
        .get("content")
        .and_then(|c| c.as_str())
        .map(str::to_string);
    let tool_calls = message
        .get("tool_calls")
        .filter(|t| !t.is_null())
        .cloned();
    let reasoning = message
        .get("reasoning_content")
        .and_then(|r| r.as_str())
        .map(str::to_string);
    let prompt_tokens = value
        .pointer("/usage/prompt_tokens")
        .and_then(|t| t.as_u64())
        .map(|t| t as usize);
    let finish_reason = first
        .get("finish_reason")
        .and_then(|f| f.as_str())
        .map(str::to_string);

    Ok(ChatResponse {
        content,
        tool_calls,
        reasoning,
        prompt_tokens,
        finish_reason,
    })
}

/// Assembles a `ChatResponse` from SSE chunks. Deltas accumulate: content
/// and reasoning are concatenated, tool calls are merged by their `index`
/// (id/name arrive in the first fragment, arguments in fragments).
#[derive(Default)]
struct StreamAccumulator {
    content: String,
    reasoning: String,
    tool_calls: BTreeMap<u64, ToolCallBuilder>,
    finish_reason: Option<String>,
    prompt_tokens: Option<usize>,
}

#[derive(Default)]
struct ToolCallBuilder {
    id: String,
    name: String,
    arguments: String,
}

/// The text deltas one SSE chunk contributed, for forwarding to the stream
/// sink. Both borrow from the chunk, not from the accumulator.
struct TextDeltas<'a> {
    reasoning: Option<&'a str>,
    content: Option<&'a str>,
}

impl StreamAccumulator {
    /// Ingest one SSE chunk, returning the text deltas it contributed so the
    /// caller can forward them to the stream sink. Tool-call argument deltas
    /// are accumulated silently — they are only meaningful once complete.
    fn ingest<'a>(&mut self, chunk: &'a Value) -> TextDeltas<'a> {
        if let Some(t) = chunk.pointer("/usage/prompt_tokens").and_then(Value::as_u64) {
            self.prompt_tokens = Some(t as usize);
        }
        let none = TextDeltas { reasoning: None, content: None };
        let Some(choice) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
        else {
            // Usage-only final chunks carry an empty `choices` array.
            return none;
        };
        if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish_reason = Some(fr.to_string());
        }
        let Some(delta) = choice.get("delta") else {
            return none;
        };
        let reasoning = delta.get("reasoning_content").and_then(Value::as_str);
        let content = delta.get("content").and_then(Value::as_str);
        if let Some(c) = content {
            self.content.push_str(c);
        }
        if let Some(r) = reasoning {
            self.reasoning.push_str(r);
        }
        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0);
                let entry = self.tool_calls.entry(idx).or_default();
                if let Some(id) = tc.get("id").and_then(Value::as_str) {
                    entry.id.push_str(id);
                }
                if let Some(name) = tc.pointer("/function/name").and_then(Value::as_str) {
                    entry.name.push_str(name);
                }
                if let Some(args) = tc.pointer("/function/arguments").and_then(Value::as_str) {
                    entry.arguments.push_str(args);
                }
            }
        }
        TextDeltas { reasoning, content }
    }

    fn finish(self) -> ChatResponse {
        let tool_calls = if self.tool_calls.is_empty() {
            None
        } else {
            Some(Value::Array(
                self.tool_calls
                    .into_iter()
                    .map(|(idx, tc)| {
                        let id = if tc.id.is_empty() {
                            json!(format!("call_{idx}"))
                        } else {
                            json!(tc.id)
                        };
                        json!({
                            "id": id,
                            "type": "function",
                            "function": { "name": tc.name, "arguments": tc.arguments }
                        })
                    })
                    .collect(),
            ))
        };
        ChatResponse {
            content: (!self.content.is_empty()).then_some(self.content),
            tool_calls,
            reasoning: (!self.reasoning.is_empty()).then_some(self.reasoning),
            prompt_tokens: self.prompt_tokens,
            finish_reason: self.finish_reason,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn context_error_keywords_match() {
        assert!(is_context_error(
            "Requested token count 150000 exceeds the model's context size of 100000"
        ));
        assert!(is_context_error("This model's maximum context length is 8192"));
        assert!(is_context_error("prompt is too long: 120000 tokens > 100000 maximum"));
        assert!(is_context_error(
            "maximum context length exceeded (context_length=32768)"
        ));
        assert!(!is_context_error("invalid api key"));
        assert!(!is_context_error("internal server error"));
    }

    #[test]
    fn parse_response_full_shape() {
        let v = json!({
            "id": "x",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "hello",
                    "reasoning_content": "thinking...",
                    "tool_calls": [
                        {"id": "c1", "type": "function",
                         "function": {"name": "run_command", "arguments": "{}"}}
                    ]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 1234, "completion_tokens": 5}
        });
        let r = parse_response(v).unwrap();
        assert_eq!(r.content.as_deref(), Some("hello"));
        assert_eq!(r.reasoning.as_deref(), Some("thinking..."));
        assert!(r.tool_calls.is_some());
        assert_eq!(r.prompt_tokens, Some(1234));
        assert_eq!(r.finish_reason.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn parse_response_null_content_and_no_usage() {
        let v = json!({
            "choices": [{ "message": { "role": "assistant", "content": null } }]
        });
        let r = parse_response(v).unwrap();
        assert!(r.content.is_none());
        assert!(r.tool_calls.is_none());
        assert!(r.reasoning.is_none());
        assert!(r.prompt_tokens.is_none());
    }

    #[test]
    fn parse_response_missing_choices_is_fatal() {
        let r = parse_response(json!({}));
        assert!(matches!(r, Err(LlmError::Fatal(_))));
    }

    /// The exact body llama.cpp returns (400) when a request exceeds the
    /// context. async-openai cannot parse it (integer `code`), so it arrives
    /// as a `JSONDeserialize` error with this body — it must classify as
    /// `ContextExceeded`, not `Transient`.
    const LLAMA_CTX_400_BODY: &str = r#"{"error":{"code":400,"message":"request (24312 tokens) exceeds the available context size (23808 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":24312,"n_ctx":23808}}"#;

    /// The exact body llama.cpp returns (500) when a request carries a tool
    /// call whose arguments are not valid JSON (a truncated generation).
    const LLAMA_TOOLARGS_500_BODY: &str = r#"{"error":{"code":500,"message":"Failed to parse tool call arguments as JSON: [json.exception.parse_error.101] parse error at line 1, column 144: syntax error while parsing value - invalid string: missing closing quote","type":"server_error"}}"#;

    #[test]
    fn classify_api_llama_context_body_is_context_error() {
        assert!(is_context_error(LLAMA_CTX_400_BODY));
        let e = classify_api(400, &format!("400 Bad Request: {LLAMA_CTX_400_BODY}"));
        assert!(matches!(e, LlmError::ContextExceeded(_)), "got {e:?}");
    }

    #[test]
    fn classify_api_llama_toolargs_body_is_malformed() {
        let e = classify_api(500, &format!("500 Internal Server Error: {LLAMA_TOOLARGS_500_BODY}"));
        assert!(matches!(e, LlmError::MalformedToolArgs(_)), "got {e:?}");
    }

    #[test]
    fn classify_api_generic_rules() {
        assert!(matches!(
            classify_api(429, "rate limited"),
            LlmError::Transient(_)
        ));
        assert!(matches!(
            classify_api(503, "service unavailable"),
            LlmError::Transient(_)
        ));
        assert!(matches!(
            classify_api(401, "invalid api key"),
            LlmError::Fatal(_)
        ));
        // A context error wins over the status-based rules.
        assert!(matches!(
            classify_api(500, "request exceeds the model's context size"),
            LlmError::ContextExceeded(_)
        ));
    }

    #[test]
    fn is_malformed_tool_args_marker_matches() {
        assert!(is_malformed_tool_args_error(LLAMA_TOOLARGS_500_BODY));
        assert!(!is_malformed_tool_args_error(LLAMA_CTX_400_BODY));
        assert!(!is_malformed_tool_args_error("internal server error"));
    }

    fn stream_chunk(delta: Value, finish: Option<&str>) -> Value {
        json!({
            "id": "c",
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish
            }]
        })
    }

    #[test]
    fn accumulator_assembles_split_deltas() {
        let mut acc = StreamAccumulator::default();
        acc.ingest(&stream_chunk(json!({"role": "assistant"}), None));
        acc.ingest(&stream_chunk(json!({"reasoning_content": "think"}), None));
        acc.ingest(&stream_chunk(json!({"reasoning_content": "ing..."}), None));
        acc.ingest(&stream_chunk(json!({"content": "hel"}), None));
        acc.ingest(&stream_chunk(json!({"content": "lo wor"}), None));
        acc.ingest(&stream_chunk(json!({"content": "ld"}), None));
        acc.ingest(&stream_chunk(
            json!({"tool_calls": [{
                "index": 0, "id": "c1", "type": "function",
                "function": {"name": "run_command", "arguments": "{\"comm"}
            }]}),
            None,
        ));
        acc.ingest(&stream_chunk(
            json!({"tool_calls": [{
                "index": 0,
                "function": {"arguments": "and\":\"ls\"}"}
            }]}),
            None,
        ));
        // Usage-only final chunk (empty choices array).
        acc.ingest(&json!({
            "id": "c",
            "choices": [],
            "usage": {"prompt_tokens": 4321, "completion_tokens": 9}
        }));
        acc.ingest(&stream_chunk(json!({}), Some("tool_calls")));

        let r = acc.finish();
        assert_eq!(r.content.as_deref(), Some("hello world"));
        assert_eq!(r.reasoning.as_deref(), Some("thinking..."));
        assert_eq!(r.prompt_tokens, Some(4321));
        assert_eq!(r.finish_reason.as_deref(), Some("tool_calls"));
        let calls = r.tool_calls.unwrap();
        assert_eq!(calls[0]["id"], "c1");
        assert_eq!(calls[0]["function"]["name"], "run_command");
        assert_eq!(calls[0]["function"]["arguments"], "{\"command\":\"ls\"}");
    }

    #[test]
    fn accumulator_empty_fields_are_none_and_ids_get_fallback() {
        let mut acc = StreamAccumulator::default();
        acc.ingest(&stream_chunk(
            json!({"tool_calls": [{
                "index": 2, "type": "function",
                "function": {"name": "broadcast", "arguments": "{}"}
            }]}),
            Some("tool_calls"),
        ));
        let r = acc.finish();
        assert!(r.content.is_none());
        assert!(r.reasoning.is_none());
        let calls = r.tool_calls.unwrap();
        assert_eq!(calls[0]["id"], "call_2");
    }

    #[test]
    fn accumulator_without_finish_reason_is_incomplete() {
        let mut acc = StreamAccumulator::default();
        acc.ingest(&stream_chunk(json!({"content": "partial"}), None));
        assert!(acc.finish_reason.is_none());
    }
}
