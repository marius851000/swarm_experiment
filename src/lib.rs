//! swarm: a single executable running a swarm of parallel LLM agents on any
//! OpenAI-compatible endpoint. The binary (`main.rs`) is a thin entry point;
//! all logic lives here so integration tests can drive the swarm.

pub mod agent;
pub mod config;
pub mod core;
pub mod llm;
pub mod scheduler;
pub mod messages;
pub mod persistence;
pub mod sandbox;
pub mod swarm;
pub mod time;
pub mod user;
