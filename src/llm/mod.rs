//! LLM client module: raw-JSON message helpers and the async-openai wrapper.

pub mod client;
pub mod types;

pub use client::{is_context_error, is_malformed_tool_args_error, ChatResponse, LlmClient, LlmError, StreamSink};
pub use types::{
    assistant_msg, content_str, estimate_tokens, has_tool_calls, role, sanitize_tool_args,
    system_msg, tool_result, tools_schema, user_msg,
};
