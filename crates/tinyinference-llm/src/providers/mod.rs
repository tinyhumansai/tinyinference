//! Model provider integrations — the leaves of the recursion.
//!
//! Every recursive call in the runtime — an agent, a sub-agent, a graph node, a
//! `.ragsh` step — ultimately bottoms out in a concrete model invocation, and
//! that invocation goes through a provider adapter here. Adapters translate
//! between TinyAgents' provider-neutral request/response types
//! ([`ModelRequest`]/[`ModelResponse`]) and a provider's own wire API, so the
//! recursive machinery above stays provider-agnostic and no provider-specific
//! JSON leaks into core harness code.
//!
//! # Available providers
//!
//! | Provider | Status |
//! |---|---|
//! | [`MockModel`] | Implemented — deterministic, no network |
//! | [`openai`] (and OpenAI-compatible endpoints) | Implemented |
//! | [`anthropic`] (Messages API, including prompt caching) | Implemented |
//! | [`oci`] (OCI Generative AI: OpenAI-compatible and native chat) | Implemented |
//!
//! [`MockModel`] is always compiled and needs no network, keeping the default
//! build offline and deterministic. The [`openai`] module is always compiled
//! too (it pulls no extra dependencies) and additionally serves every
//! OpenAI-compatible endpoint (Ollama, DeepSeek, Groq, xAI, OpenRouter,
//! Fireworks, TinyHumans, Together, and Mistral) through the same
//! Chat Completions wire format. The default build stays offline anyway: the
//! adapter only touches the network when invoked, and the live tests
//! early-return without `OPENAI_API_KEY`.
//!
//! To add a provider with a different wire protocol, gate it behind a new
//! Cargo feature and add the corresponding module declaration:
//!
//! ```text
//! pub mod openai;                          // always compiled
//! pub mod anthropic;                       // always compiled
//! // #[cfg(feature = "ollama")]    pub mod ollama;
//! ```

mod media;
pub mod registry;
pub mod response;
mod types;

// --- real provider integrations ---
// The OpenAI Chat Completions adapter is always compiled; it also serves every
// OpenAI-compatible endpoint. Providers with a different wire protocol would be
// added behind their own Cargo feature.
pub mod anthropic;
pub mod http;
pub mod oci;
pub mod omission;
pub mod openai;
pub mod overrides;
pub mod tinyhumans;
// #[cfg(feature = "ollama")]    pub mod ollama;

pub use types::*;

use async_trait::async_trait;
use serde_json::Value;

use crate::Error;
use crate::Result;

/// Runs [`RequestSigner::sign`] on the blocking thread pool and returns the
/// signed request.
///
/// Signing is synchronous and may first renew a credential over HTTP (an OCI
/// instance or workload principal does), which would otherwise stall the
/// async worker sending the request.
pub(crate) async fn sign_off_thread(
    signer: std::sync::Arc<dyn RequestSigner>,
    mut request: reqwest::Request,
) -> Result<reqwest::Request> {
    tokio::task::spawn_blocking(move || signer.sign(&mut request).map(|()| request))
        .await
        .map_err(|error| Error::Model(format!("request signing task failed: {error}")))?
}

/// Highest wire index a streaming adapter accepts for a content block or a
/// tool-call slot. Providers number these densely from zero; this generous
/// bound keeps one malicious or corrupt event from turning a wire index into an
/// unbounded allocation while staying far above practical response sizes.
pub(crate) const MAX_STREAM_INDEX: usize = 1023;
use crate::message::{AssistantMessage, ContentBlock, Message, MessageDelta};
use crate::model::{
    ChatModel, ModelProfile, ModelRequest, ModelResponse, ModelStream, ModelStreamItem,
};
use crate::tool::ToolCall;
use crate::usage::Usage;

mod mock;

#[cfg(test)]
#[path = "mod_tests.rs"]
mod test;

#[cfg(test)]
#[path = "media_tests.rs"]
mod media_tests;
