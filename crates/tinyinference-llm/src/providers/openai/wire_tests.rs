//! Request-body and header tests for the OpenAI-compatible provider.
//!
//! Ported from OpenHuman's `tests/inference_provider_e2e.rs`, which drove
//! `OpenAiModel` against a wiremock server and no OpenHuman code. The
//! translation tests assert on the JSON body directly; the wire tests use a
//! one-shot local socket to check what is actually sent over HTTP.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;

use serde_json::{Value, json};

use super::*;
use crate::message::Message;
use crate::model::{ChatModel, ModelRequest};

fn body_for(model: &OpenAiModel, request: &ModelRequest) -> Value {
    serde_json::to_value(model.translate_request(request).unwrap()).unwrap()
}

fn request(model: &str, temperature: f64) -> ModelRequest {
    ModelRequest::new(vec![Message::user("hi")])
        .with_model(model)
        .with_temperature(temperature)
}

#[tokio::test]
async fn configured_http_client_is_used_by_built_model() {
    for responses_api_primary in [false, true] {
        let response = if responses_api_primary {
            r#"{"output":[]}"#.to_string()
        } else {
            completion_body()
        };
        let (base, server) = serve_sequence(vec![(200, response)]);
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("x-host-client", "configured".parse().unwrap());
        let http = reqwest::Client::builder()
            .default_headers(headers)
            .build()
            .unwrap();
        let model = super::build_openai_model_with_http(
            super::OpenAiConfig {
                provider_name: "custom",
                endpoint: &base,
                api_key: "key",
                auth_style: super::AuthStyle::Bearer,
                model: "fixture",
                temperature_unsupported_models: &[],
                temperature_override: None,
                merge_system_into_user: false,
                extra_headers: &[],
                native_tool_calling: None,
                vision: None,
                default_provider_options: None,
                responses_api_primary,
                responses_omit_max_output_tokens: false,
                extra_query_params: &[],
                user_agent: None,
                explicit_cache_control: false,
            },
            http,
        );
        model.invoke(&(), request("fixture", 0.7)).await.unwrap();
        let requests = server.join().unwrap();
        assert!(
            requests[0]
                .to_ascii_lowercase()
                .contains("x-host-client: configured"),
            "responses_api_primary={responses_api_primary}"
        );
    }
}

#[tokio::test]
async fn configured_http_client_is_used_for_model_listing() {
    let (base, server) = serve_sequence(vec![(200, r#"{"data":[]}"#.into())]);
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert("x-host-client", "configured".parse().unwrap());
    let http = reqwest::Client::builder()
        .default_headers(headers)
        .build()
        .unwrap();
    let model = OpenAiModel::new("key")
        .with_base_url(&base)
        .with_request_options(crate::providers::ProviderRequestOptions {
            http: Some(http),
            ..Default::default()
        });
    model.list_models().await.unwrap();
    let requests = server.join().unwrap();
    assert!(
        requests[0]
            .to_ascii_lowercase()
            .contains("x-host-client: configured")
    );
}

fn split_system_request() -> ModelRequest {
    ModelRequest::new(vec![
        Message::system("Stable."),
        Message::system("Volatile."),
        Message::user("hi"),
        Message::assistant("hello"),
        Message::system("Patch."),
        Message::user("again"),
    ])
}

#[test]
fn local_runtimes_send_exactly_one_leading_system_message() {
    // tinyhumansai/openhuman#7440: Qwen-family templates on LM Studio /
    // llama.cpp reject any `system` turn after the first.
    let lm_studio =
        OpenAiModel::compatible_provider("lmstudio", "", "http://127.0.0.1:1234/v1", "qwen3")
            .with_single_system_message();
    let llama_cpp = OpenAiModel::llama_cpp("http://127.0.0.1:8080", "qwen3").unwrap();
    for model in [lm_studio, llama_cpp] {
        let body = body_for(&model, &split_system_request());
        assert_eq!(
            wire_roles(&body),
            ["system", "user", "assistant", "user"],
            "body={body}"
        );
        assert_eq!(
            body["messages"][0]["content"].as_str(),
            Some("Stable.\n\nVolatile.\n\nPatch."),
            "body={body}"
        );
    }
}

#[test]
fn hosted_openai_compatible_keeps_system_messages_in_place() {
    let model = OpenAiModel::new("k");
    let body = body_for(&model, &split_system_request());
    assert_eq!(
        wire_roles(&body),
        ["system", "system", "user", "assistant", "system", "user"],
        "body={body}"
    );
}

fn unsupported_patterns() -> Vec<String> {
    ["o1*", "o3*", "o4*", "gpt-5*"]
        .into_iter()
        .map(String::from)
        .collect()
}

#[test]
fn temperature_is_sent_for_models_that_support_it() {
    let model = OpenAiModel::new("k").with_temperature_unsupported_models(unsupported_patterns());
    let body = body_for(&model, &request("gpt-4o-mini", 0.7));
    assert_eq!(body["temperature"].as_f64(), Some(0.7), "body={body}");
}

#[test]
fn temperature_is_omitted_for_unsupported_model_families() {
    let model = OpenAiModel::new("k").with_temperature_unsupported_models(unsupported_patterns());
    for name in [
        "o1-preview",
        "o3-mini",
        "o4-preview",
        "gpt-5",
        "gpt-5-turbo",
    ] {
        let body = body_for(&model, &request(name, 0.7));
        assert!(
            body.get("temperature").is_none(),
            "temperature must be absent for model={name}; body={body}"
        );
        assert_eq!(body["model"], json!(name));
    }
}

#[test]
fn temperature_is_kept_when_no_unsupported_patterns_are_configured() {
    let model = OpenAiModel::new("k");
    let body = body_for(&model, &request("o1-preview", 0.4));
    assert_eq!(body["temperature"].as_f64(), Some(0.4), "body={body}");
}

#[test]
fn request_model_overrides_the_configured_default_model() {
    let model = OpenAiModel::new("k").with_model("gpt-4.1-mini");
    let body = body_for(&model, &request("claude-3-sonnet", 0.5));
    assert_eq!(body["model"], json!("claude-3-sonnet"));

    let no_override = ModelRequest::new(vec![Message::user("hi")]);
    assert_eq!(
        body_for(&model, &no_override)["model"],
        json!("gpt-4.1-mini")
    );
}

fn budgeted_request(effort: Option<crate::model::ReasoningEffort>) -> ModelRequest {
    ModelRequest::new(vec![Message::user("hi")])
        .with_model("deepseek/deepseek-v4")
        .with_reasoning(crate::model::ReasoningConfig {
            effort,
            budget_tokens: Some(4505),
            summary: None,
        })
}

#[test]
fn openrouter_receives_the_reasoning_budget_as_reasoning_max_tokens() {
    let model = OpenAiModel::new("k").with_base_url("https://openrouter.ai/api/v1");
    let body = body_for(
        &model,
        &budgeted_request(Some(crate::model::ReasoningEffort::High)),
    );
    assert_eq!(
        body["reasoning"],
        json!({ "max_tokens": 4505 }),
        "body={body}"
    );
    // OpenRouter takes one of `effort` / `max_tokens`; the explicit budget wins.
    assert!(body.get("reasoning_effort").is_none(), "body={body}");
}

#[test]
fn non_openrouter_endpoints_never_receive_a_reasoning_object() {
    for base in ["https://api.openai.com/v1", "https://api.deepseek.com/v1"] {
        let model = OpenAiModel::new("k").with_base_url(base);
        let body = body_for(
            &model,
            &budgeted_request(Some(crate::model::ReasoningEffort::High)),
        );
        assert!(body.get("reasoning").is_none(), "base={base} body={body}");
        assert_eq!(body["reasoning_effort"], json!("high"), "base={base}");
    }
}

#[test]
fn explicit_reasoning_provider_option_wins_over_the_budget_on_openrouter() {
    let model = OpenAiModel::new("k").with_base_url("https://openrouter.ai/api/v1");
    let request =
        budgeted_request(None).with_provider_options(json!({ "reasoning": { "effort": "low" } }));
    let body = body_for(&model, &request);
    assert_eq!(body["reasoning"], json!({ "effort": "low" }), "body={body}");
}

/// Reads one HTTP/1.1 request (head plus a `content-length` body) off `sock`.
fn read_request(sock: &mut std::net::TcpStream) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        let n = sock.read(&mut tmp).unwrap();
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        let Some(split) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
            continue;
        };
        let head = String::from_utf8_lossy(&buf[..split]).to_ascii_lowercase();
        let len = head
            .lines()
            .find_map(|l| {
                l.strip_prefix("content-length:")?
                    .trim()
                    .parse::<usize>()
                    .ok()
            })
            .unwrap_or(0);
        if buf.len() >= split + 4 + len {
            break;
        }
    }
    buf
}

/// Serves one canned chat completion and returns the raw request it received.
fn serve_once() -> (String, std::thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let handle = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        let buf = read_request(&mut sock);
        let payload = json!({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": "m",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "Hello!" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15 }
        })
        .to_string();
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
            payload.len()
        );
        sock.write_all(response.as_bytes()).unwrap();
        String::from_utf8_lossy(&buf).into_owned()
    });
    (base, handle)
}

fn header_value(raw: &str, name: &str) -> Option<String> {
    raw.split("\r\n\r\n").next()?.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim()
            .eq_ignore_ascii_case(name)
            .then(|| value.trim().to_string())
    })
}

#[tokio::test]
async fn bearer_auth_is_sent_as_authorization_header_and_body_carries_the_model() {
    let (base, server) = serve_once();
    let model = OpenAiModel::new("secret-key")
        .with_base_url(&base)
        .with_auth_style(AuthStyle::Bearer);

    let response = model.invoke(&(), request("gpt-4o", 0.7)).await.unwrap();
    assert_eq!(response.text(), "Hello!");

    let raw = server.join().unwrap();
    assert!(raw.starts_with("POST /v1/chat/completions "), "{raw}");
    assert_eq!(
        header_value(&raw, "authorization").as_deref(),
        Some("Bearer secret-key")
    );
    let body: Value = serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(body["model"], json!("gpt-4o"));
}

#[tokio::test]
async fn anthropic_auth_sends_key_and_version_but_no_authorization_header() {
    let (base, server) = serve_once();
    let model = OpenAiModel::new("sk-ant-test")
        .with_base_url(&base)
        .with_auth_style(AuthStyle::Anthropic);

    model
        .invoke(&(), request("claude-3-haiku", 0.5))
        .await
        .unwrap();

    let raw = server.join().unwrap();
    assert_eq!(
        header_value(&raw, "x-api-key").as_deref(),
        Some("sk-ant-test")
    );
    assert_eq!(
        header_value(&raw, "anthropic-version").as_deref(),
        Some("2023-06-01")
    );
    assert_eq!(header_value(&raw, "authorization"), None, "{raw}");
}

#[tokio::test]
async fn no_auth_style_sends_no_credentials() {
    let (base, server) = serve_once();
    let model = OpenAiModel::new("")
        .with_provider("ollama")
        .with_base_url(&base)
        .with_auth_style(AuthStyle::None);

    let response = model.invoke(&(), request("llama3", 0.7)).await.unwrap();
    assert_eq!(response.text(), "Hello!");

    let raw = server.join().unwrap();
    assert_eq!(header_value(&raw, "authorization"), None, "{raw}");
    assert_eq!(header_value(&raw, "x-api-key"), None, "{raw}");
}

fn transcript_with_record_only_patch() -> ModelRequest {
    let patch = crate::message::SystemMessage {
        content: Vec::new(),
        sections: [(
            "tool_changes".to_string(),
            Some("Tools now available: x.".to_string()),
        )]
        .into_iter()
        .collect(),
        tools_added: Vec::new(),
        tools_removed: Vec::new(),
    };
    ModelRequest::new(vec![
        Message::system("You are helpful."),
        Message::user("hi"),
        Message::System(patch),
        Message::system("a real mid-turn instruction"),
    ])
}

fn wire_roles(body: &Value) -> Vec<String> {
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| message["role"].as_str().unwrap().to_string())
        .collect()
}

#[test]
fn deepseek_still_drops_record_only_system_messages() {
    // A record-only patch (sections / tool deltas, no content) renders as an
    // empty `role: system` message. A route that hoists system content to the
    // front of the prompt would still rewrite its cached prefix for it (#6962).
    let model = OpenAiModel::new("k").with_model("deepseek/deepseek-v4.1-flash");
    let body = body_for(&model, &transcript_with_record_only_patch());
    assert_eq!(
        wire_roles(&body),
        ["system", "user", "system"],
        "body={body}"
    );
    assert_eq!(
        body["messages"][2]["content"],
        json!("a real mid-turn instruction")
    );
}

#[test]
fn claude_on_a_relay_drops_system_messages_that_render_no_text() {
    // The relay joins every system message into Anthropic's one `system`, so
    // even an empty one would rewrite the cached prefix.
    let model = OpenAiModel::new("k").with_model("anthropic/claude-haiku-4.5");
    let body = body_for(&model, &transcript_with_record_only_patch());
    assert_eq!(
        wire_roles(&body),
        ["system", "user", "system"],
        "body={body}"
    );
}

#[test]
fn record_only_system_messages_never_reach_the_wire() {
    let model = OpenAiModel::new("k").with_model("gpt-4.1-mini");
    let request = transcript_with_record_only_patch();
    let body = body_for(&model, &request);
    assert_eq!(
        wire_roles(&body),
        ["system", "user", "system"],
        "body={body}"
    );
    let system_contents = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "system")
        .map(|message| message["content"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        system_contents,
        ["You are helpful.", "a real mid-turn instruction"]
    );
    assert!(
        matches!(request.messages.get(2), Some(Message::System(system)) if system.content.is_empty())
    );
}

#[test]
fn system_messages_with_text_are_kept_in_order() {
    let model = OpenAiModel::new("k").with_model("gpt-4.1-mini");
    let body = body_for(&model, &transcript_with_record_only_patch());
    let contents = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| message["content"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        contents,
        ["You are helpful.", "hi", "a real mid-turn instruction"]
    );
}

#[test]
fn request_model_override_controls_record_only_system_filtering() {
    let model = OpenAiModel::new("k").with_model("gpt-4.1-mini");
    let request = transcript_with_record_only_patch().with_model("deepseek-chat");
    assert_eq!(
        wire_roles(&body_for(&model, &request)),
        ["system", "user", "system"]
    );

    let model = OpenAiModel::new("k").with_model("deepseek-chat");
    let request = transcript_with_record_only_patch().with_model("gpt-4.1-mini");
    assert_eq!(
        wire_roles(&body_for(&model, &request)),
        ["system", "user", "system"]
    );
}

/// Serves one canned error response and returns the base URL (unique port, so
/// the process-wide limits cache key never collides across tests).
fn serve_error_once(status: u16, body: &'static str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        read_request(&mut sock);
        let response = format!(
            "HTTP/1.1 {status} Error\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = sock.write_all(response.as_bytes());
    });
    base
}

const OVERFLOW_BODY: &str = r#"{"error":{"message":"This model's maximum context length is 131072 tokens. However, you requested 200000 tokens.","type":"invalid_request_error"}}"#;

#[tokio::test]
async fn chat_overflow_error_records_the_stated_window() {
    let base = serve_error_once(400, OVERFLOW_BODY);
    let model = OpenAiModel::new("k").with_base_url(&base);
    assert!(
        model
            .invoke(&(), request("overflow-chat-model", 0.5))
            .await
            .is_err()
    );
    let learned = crate::model::discover::cached_model_limits(&base, "overflow-chat-model")
        .expect("overflow window recorded");
    assert_eq!(learned.context_window, Some(131_072));
}

#[tokio::test]
async fn responses_overflow_error_records_the_stated_window() {
    let base = serve_error_once(400, OVERFLOW_BODY);
    let model = OpenAiModel::new("k")
        .with_base_url(&base)
        .with_responses_api_primary();
    assert!(
        model
            .invoke(&(), request("overflow-responses-model", 0.5))
            .await
            .is_err()
    );
    let learned = crate::model::discover::cached_model_limits(&base, "overflow-responses-model")
        .expect("overflow window recorded on the Responses path");
    assert_eq!(learned.context_window, Some(131_072));
}

#[tokio::test]
async fn non_overflow_error_records_nothing() {
    let base = serve_error_once(400, r#"{"error":{"message":"bad request"}}"#);
    let model = OpenAiModel::new("k").with_base_url(&base);
    assert!(
        model
            .invoke(&(), request("no-overflow-model", 0.5))
            .await
            .is_err()
    );
    assert_eq!(
        crate::model::discover::cached_model_limits(&base, "no-overflow-model"),
        None
    );
}

#[tokio::test]
async fn overflow_without_stamped_code_still_records_the_window() {
    // vLLM phrasing that `is_context_overflow` does not stamp with the code.
    let base = serve_error_once(
        400,
        r#"{"error":{"message":"input is longer than the maximum model length of 32768"}}"#,
    );
    let model = OpenAiModel::new("k").with_base_url(&base);
    assert!(
        model
            .invoke(&(), request("vllm-unstamped-model", 0.5))
            .await
            .is_err()
    );
    let learned = crate::model::discover::cached_model_limits(&base, "vllm-unstamped-model")
        .expect("window learned from the message itself");
    assert_eq!(learned.context_window, Some(32_768));
}

// ---------------------------------------------------------------------------
// Adaptive parameter omission (a 400 that names a parameter we sent)
// ---------------------------------------------------------------------------

/// A canned chat completion body, shared by the multi-response server tests.
fn completion_body() -> String {
    json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "m",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "Hello!" },
            "finish_reason": "stop"
        }]
    })
    .to_string()
}

/// Serves `responses` in order, one connection each, and returns the raw
/// requests received. The listener closes after the last one, so an extra
/// attempt surfaces as a transport error rather than a canned answer.
fn serve_sequence(responses: Vec<(u16, String)>) -> (String, std::thread::JoinHandle<Vec<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let handle = std::thread::spawn(move || {
        let mut received = Vec::new();
        for (status, body) in responses {
            let (mut sock, _) = listener.accept().unwrap();
            received.push(String::from_utf8_lossy(&read_request(&mut sock)).into_owned());
            let response = format!(
                "HTTP/1.1 {status} Canned\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = sock.write_all(response.as_bytes());
        }
        received
    });
    (base, handle)
}

fn request_body(raw: &str) -> Value {
    serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap()
}

fn unsupported(parameter: &str) -> String {
    json!({
        "error": {
            "message": format!("Unsupported parameter: '{parameter}' is not supported with this model."),
            "type": "invalid_request_error",
            "param": parameter,
            "code": "unsupported_parameter"
        }
    })
    .to_string()
}

/// Over the wire, a non-streaming completion whose `content` is a list of
/// thinking and text parts (as a thinking model behind Surplus returns it)
/// is read rather than failing the call: the answer is the text parts, the
/// thinking parts are reasoning.
#[tokio::test]
async fn a_list_content_completion_is_read_as_reasoning_then_text() {
    let body = json!({
        "id": "chatcmpl-list",
        "object": "chat.completion",
        "model": "glm-5.3-flash",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": [
                    { "type": "thinking", "thinking": [{ "type": "text", "text": "." }], "closed": true },
                    { "type": "text", "text": "ALPHA BRAVO CHARLIE" }
                ]
            },
            "finish_reason": "stop"
        }]
    })
    .to_string();
    let (base, server) = serve_sequence(vec![(200, body)]);
    let model = OpenAiModel::new("k").with_base_url(&base);

    let response = model
        .invoke(&(), request("list-content-model", 0.2))
        .await
        .unwrap();
    server.join().unwrap();

    assert_eq!(response.text(), "ALPHA BRAVO CHARLIE");
    assert_eq!(
        response
            .message
            .content
            .first()
            .and_then(|block| block.as_thinking()),
        Some((".", None))
    );
}

/// The full answer as a thinking model streams it through Surplus
/// (`glm-5.3-flash`), captured live: list-shaped thinking, a transition chunk
/// carrying the first letters, plain string chunks, then usage.
const THINKING_SSE: &str = concat!(
    r#"data: {"id":"c1","model":"glm-5.3-flash","choices":[{"index":0,"delta":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"Reply verbatim"}],"closed":false}]}}]}"#,
    "\n\n",
    r#"data: {"id":"c1","model":"glm-5.3-flash","choices":[{"index":0,"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":", or formatting."}],"closed":true},{"type":"text","text":"AL"}]}}]}"#,
    "\n\n",
    r#"data: {"id":"c1","model":"glm-5.3-flash","choices":[{"index":0,"delta":{"content":"PHA BRAVO CHARLIE"}}]}"#,
    "\n\n",
    r#"data: {"id":"c1","model":"glm-5.3-flash","choices":[{"index":0,"delta":{"content":" DELTA ECHO"},"finish_reason":"stop"}]}"#,
    "\n\n",
    r#"data: {"id":"c1","choices":[],"usage":{"prompt_tokens":31,"completion_tokens":40,"total_tokens":71}}"#,
    "\n\n",
    "data: [DONE]\n\n",
);

/// The same request answered without streaming, as the same sellers return it
/// (captured live): the opening of the answer and all reasoning are gone.
fn clipped_completion_body() -> String {
    json!({
        "id": "c2",
        "object": "chat.completion",
        "model": "glm-5.3-flash",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "VO CHARLIE DELTA ECHO" },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 31, "completion_tokens": 40, "total_tokens": 71 }
    })
    .to_string()
}

/// Serves `connections` requests, answering each by its `stream` flag:
/// `sse` as `text/event-stream` to a streaming request, `unary` as JSON to any
/// other. Returns the raw requests received.
fn serve_by_stream_flag(
    connections: usize,
    sse: &'static str,
    unary: String,
) -> (String, std::thread::JoinHandle<Vec<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let handle = std::thread::spawn(move || {
        let mut received = Vec::new();
        for _ in 0..connections {
            let (mut sock, _) = listener.accept().unwrap();
            let raw = String::from_utf8_lossy(&read_request(&mut sock)).into_owned();
            let (content_type, body) = if request_body(&raw)["stream"] == json!(true) {
                ("text/event-stream", sse.to_string())
            } else {
                ("application/json", unary.clone())
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = sock.write_all(response.as_bytes());
            received.push(raw);
        }
        received
    });
    (base, handle)
}

fn local_runtime_model(provider: &str, base: &str) -> Arc<dyn ChatModel<()>> {
    build_local_runtime_chat_model(
        provider,
        base,
        "k",
        AuthStyle::Bearer,
        "glm-5.3-flash",
        &[],
        None,
        None,
    )
}

/// Some OpenAI-compatible sellers clip a non-streaming reply (the opening of
/// the answer and all reasoning are lost) while the same reply streams whole.
/// A `local-openai` model therefore fulfils `invoke` by streaming and
/// collecting, and returns exactly what the stream carried: full text,
/// reasoning, usage, finish reason, and the chat-completions origin.
#[tokio::test]
async fn local_openai_invoke_streams_and_returns_the_whole_answer() {
    let (base, server) = serve_by_stream_flag(1, THINKING_SSE, clipped_completion_body());
    let model = local_runtime_model("local-openai", &base);

    let response = model
        .invoke(&(), ModelRequest::new(vec![Message::user("say it")]))
        .await
        .unwrap();
    let raw = server.join().unwrap();

    assert_eq!(request_body(&raw[0])["stream"], json!(true));
    assert_eq!(response.text(), "ALPHA BRAVO CHARLIE DELTA ECHO");
    assert_eq!(
        response
            .message
            .content
            .first()
            .and_then(|block| block.as_thinking()),
        Some(("Reply verbatim, or formatting.", None))
    );
    assert_eq!(response.finish_reason.as_deref(), Some("stop"));
    assert_eq!(response.usage.map(|usage| usage.total_tokens), Some(71));
    let origin = response.message.origin.expect("origin stamped");
    assert_eq!(origin.api, "chat_completions");
    assert_eq!(origin.model, "glm-5.3-flash");
}

/// An invoke fulfilled by streaming still reports its success to the
/// `on_response` observer, with a Chat Completions body assembled from the
/// stream that parses back to the same answer.
#[tokio::test]
async fn streamed_invoke_reports_an_assembled_body_to_the_response_observer() {
    let (base, server) = serve_by_stream_flag(1, THINKING_SSE, clipped_completion_body());
    let observed: Arc<std::sync::Mutex<Vec<Value>>> = Arc::default();
    let sink = Arc::clone(&observed);
    let model = OpenAiModel::compatible_provider("local-openai", "k", &base, "glm-5.3-flash")
        .with_invoke_via_stream(true)
        .with_request_options(crate::providers::ProviderRequestOptions {
            on_response: Some(Arc::new(move |body: &Value| {
                sink.lock().unwrap().push(body.clone());
            })),
            ..Default::default()
        });

    let response = ChatModel::<()>::invoke(
        &model,
        &(),
        ModelRequest::new(vec![Message::user("say it")]),
    )
    .await
    .unwrap();
    server.join().unwrap();

    let observed = observed.lock().unwrap();
    assert_eq!(
        observed.len(),
        1,
        "observer called once per successful invoke"
    );
    let body = &observed[0];
    assert_eq!(body["object"], json!("chat.completion"));
    assert_eq!(
        body["choices"][0]["message"]["content"],
        json!("ALPHA BRAVO CHARLIE DELTA ECHO")
    );
    let reparsed = parse_chat_response(body.clone(), None).unwrap();
    assert_eq!(reparsed.text(), response.text());
    assert_eq!(reparsed.message.content, response.message.content);
    assert_eq!(reparsed.finish_reason, response.finish_reason);
    assert_eq!(
        reparsed.usage.map(|usage| usage.total_tokens),
        response.usage.map(|usage| usage.total_tokens)
    );
}

/// A streamed invoke returns the assembled completion body on `raw`, as the
/// unary path returns its body there, naming the request's effective model.
#[tokio::test]
async fn streamed_invoke_returns_the_assembled_body_on_raw() {
    let (base, server) = serve_by_stream_flag(1, THINKING_SSE, clipped_completion_body());
    let model = local_runtime_model("local-openai", &base);

    let response = model
        .invoke(
            &(),
            ModelRequest::new(vec![Message::user("say it")]).with_model("glm-override"),
        )
        .await
        .unwrap();
    server.join().unwrap();

    let raw = response
        .raw
        .as_ref()
        .expect("raw body on a streamed invoke");
    assert_eq!(
        raw["choices"][0]["message"]["content"],
        json!("ALPHA BRAVO CHARLIE DELTA ECHO")
    );
    assert_eq!(raw["usage"]["total_tokens"], json!(71));
    assert_eq!(raw["model"], json!("glm-override"));
}

/// A gateway that refuses `stream: true` still answers: the invoke falls back
/// to one non-streaming request.
#[tokio::test]
async fn local_openai_invoke_falls_back_when_streaming_is_refused() {
    let refused = json!({
        "error": { "message": "streaming is not supported", "type": "invalid_request_error" }
    })
    .to_string();
    let (base, server) = serve_sequence(vec![(400, refused), (200, completion_body())]);
    let model = local_runtime_model("local-openai", &base);

    let response = model
        .invoke(&(), ModelRequest::new(vec![Message::user("say it")]))
        .await
        .unwrap();
    let raw = server.join().unwrap();

    assert_eq!(response.text(), "Hello!");
    assert_eq!(raw.len(), 2, "one refused stream, one unary retry");
    assert_eq!(request_body(&raw[0])["stream"], json!(true));
    assert_ne!(request_body(&raw[1])["stream"], json!(true));
}

/// A prompt-guided tool call split across streamed chunks.
const TOOL_CALL_SSE: &str = concat!(
    r#"data: {"id":"c3","choices":[{"index":0,"delta":{"content":"looking <tool_call>{\"name\":\"lookup\","}}]}"#,
    "\n\n",
    r#"data: {"id":"c3","choices":[{"index":0,"delta":{"content":"\"arguments\":{\"q\":\"hi\"}}</tool_call>"},"finish_reason":"stop"}]}"#,
    "\n\n",
    "data: [DONE]\n\n",
);

/// A `local-openai` invoke that streams recovers prompt-guided tool calls
/// exactly as a non-streaming invoke recovers them from the same reply.
#[tokio::test]
async fn local_openai_streamed_invoke_recovers_tool_calls_like_a_unary_invoke() {
    let request = || {
        ModelRequest::new(vec![Message::user("look it up")]).with_tools(vec![
            crate::tool::ToolSchema::new("lookup", "look something up", json!({"type": "object"})),
        ])
    };
    let unary = json!({
        "id": "c3",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": r#"looking <tool_call>{"name":"lookup","arguments":{"q":"hi"}}</tool_call>"#
            },
            "finish_reason": "stop"
        }]
    })
    .to_string();

    let (base, server) = serve_by_stream_flag(1, TOOL_CALL_SSE, unary.clone());
    let streamed = local_runtime_model("local-openai", &base)
        .invoke(&(), request())
        .await
        .unwrap();
    server.join().unwrap();
    let (base, server) = serve_by_stream_flag(1, TOOL_CALL_SSE, unary);
    let plain = local_runtime_model("ollama", &base)
        .invoke(&(), request())
        .await
        .unwrap();
    server.join().unwrap();

    let calls = streamed.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "lookup");
    assert_eq!(calls[0].arguments, json!({ "q": "hi" }));
    // Recovered ids are minted from a process-wide sequence, so they differ
    // by design; everything else must match.
    let without_id = |calls: &[crate::tool::ToolCall]| {
        calls
            .iter()
            .map(|call| {
                (
                    call.name.clone(),
                    call.arguments.clone(),
                    call.invalid.clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert!(calls[0].id.starts_with("text-"), "{}", calls[0].id);
    assert_eq!(without_id(calls), without_id(plain.tool_calls()));
    assert_eq!(streamed.text(), plain.text());
    assert_eq!(streamed.finish_reason, plain.finish_reason);
}

/// Other local runtimes keep the plain non-streaming invoke.
#[tokio::test]
async fn other_local_runtimes_invoke_without_streaming() {
    let (base, server) = serve_sequence(vec![(200, completion_body())]);
    let model = local_runtime_model("ollama", &base);

    let response = model
        .invoke(&(), ModelRequest::new(vec![Message::user("say it")]))
        .await
        .unwrap();
    let raw = server.join().unwrap();

    assert_eq!(response.text(), "Hello!");
    assert_ne!(request_body(&raw[0])["stream"], json!(true));
}

#[tokio::test]
async fn a_rejected_parameter_is_dropped_and_the_request_retried_once() {
    let (base, server) = serve_sequence(vec![
        (400, unsupported("temperature")),
        (200, completion_body()),
    ]);
    let model = OpenAiModel::new("k").with_base_url(&base);

    let response = model
        .invoke(&(), request("omission-retry-model", 0.7))
        .await
        .unwrap();
    assert_eq!(response.text(), "Hello!");

    let raw = server.join().unwrap();
    assert_eq!(raw.len(), 2, "one rejection, one retry");
    let first = request_body(&raw[0]);
    let retry = request_body(&raw[1]);
    assert_eq!(first["temperature"], json!(0.7));
    assert!(retry.get("temperature").is_none(), "retry={retry}");
    // Only the blamed parameter goes: the question asked is unchanged.
    assert_eq!(retry["model"], first["model"]);
    assert_eq!(retry["messages"], first["messages"]);
    assert!(super::super::omission::is_omitted(
        &base,
        "omission-retry-model",
        "temperature"
    ));
}

#[tokio::test]
async fn omission_retry_preserves_host_injected_parameters() {
    let (base, server) = serve_sequence(vec![
        (400, unsupported("temperature")),
        (200, completion_body()),
    ]);
    let options = crate::providers::ProviderRequestOptions {
        on_payload: Some(Arc::new(|payload| {
            payload["temperature"] = json!(0.25);
        })),
        ..Default::default()
    };
    let model = OpenAiModel::new("k")
        .with_base_url(&base)
        .with_request_options(options);

    model
        .invoke(
            &(),
            ModelRequest::new(vec![Message::user("hi")]).with_model("hook-retry-model"),
        )
        .await
        .unwrap();

    let requests = server.join().unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(request_body(&requests[0])["temperature"], json!(0.25));
    assert_eq!(request_body(&requests[1])["temperature"], json!(0.25));
}

#[tokio::test]
async fn a_learned_omission_is_applied_up_front_on_the_next_request() {
    let (base, server) = serve_sequence(vec![
        (400, unsupported("max_tokens")),
        (200, completion_body()),
        (200, completion_body()),
    ]);
    let request = || request("omission-learned-model", 0.5).with_max_tokens(64);

    let first = OpenAiModel::new("k").with_base_url(&base);
    first.invoke(&(), request()).await.unwrap();
    // A separate instance: what was learnt belongs to the endpoint and model,
    // not to one adapter value.
    let second = OpenAiModel::new("k").with_base_url(&base);
    second.invoke(&(), request()).await.unwrap();

    let raw = server.join().unwrap();
    assert_eq!(raw.len(), 3, "no round-trip is spent re-learning");
    let later = request_body(&raw[2]);
    assert!(later.get("max_tokens").is_none(), "later={later}");
    assert_eq!(later["temperature"], json!(0.5), "nothing else is dropped");
}

#[tokio::test]
async fn only_one_omission_retry_is_spent() {
    let (base, server) = serve_sequence(vec![
        (400, unsupported("temperature")),
        (400, unsupported("seed")),
    ]);
    let model = OpenAiModel::new("k").with_base_url(&base);
    let error = model
        .invoke(
            &(),
            request("omission-single-retry-model", 0.3).with_seed(7),
        )
        .await
        .unwrap_err();

    // The second rejection is what surfaces: had a third attempt been made it
    // would have failed on the closed listener instead.
    match error {
        Error::Provider(error) => {
            assert_eq!(error.status, Some(400));
            assert!(error.message.contains("'seed'"), "{}", error.message);
        }
        other => panic!("expected a provider error, got {other:?}"),
    }
    assert_eq!(server.join().unwrap().len(), 2);
}

#[tokio::test]
async fn a_rejection_naming_nothing_we_sent_is_not_retried() {
    let (base, server) = serve_sequence(vec![(400, unsupported("logit_bias"))]);
    let model = OpenAiModel::new("k").with_base_url(&base);
    assert!(
        model
            .invoke(&(), request("omission-unrelated-model", 0.3))
            .await
            .is_err()
    );
    assert_eq!(server.join().unwrap().len(), 1);
    assert!(!super::super::omission::is_omitted(
        &base,
        "omission-unrelated-model",
        "temperature"
    ));
}

#[tokio::test]
async fn a_context_overflow_never_drops_the_output_cap() {
    // Overflow messages routinely name `max_tokens`; dropping (and
    // remembering) the cap over one would uncap every later request.
    let overflow = json!({
        "error": {
            "message": "This model's maximum context length is 4096 tokens. 'max_tokens' is unsupported at 9000.",
            "type": "invalid_request_error"
        }
    })
    .to_string();
    let (base, server) = serve_sequence(vec![(400, overflow)]);
    let model = OpenAiModel::new("k").with_base_url(&base);
    assert!(
        model
            .invoke(
                &(),
                request("omission-overflow-model", 0.3).with_max_tokens(9000)
            )
            .await
            .is_err()
    );
    assert_eq!(server.join().unwrap().len(), 1);
    assert!(!super::super::omission::is_omitted(
        &base,
        "omission-overflow-model",
        "max_tokens"
    ));
}

#[tokio::test]
async fn the_streaming_path_retries_a_rejected_parameter_too() {
    let (base, server) =
        serve_sequence(vec![(400, unsupported("top_p")), (200, completion_body())]);
    let model = OpenAiModel::new("k").with_base_url(&base);
    let mut stream = model
        .stream(&(), request("omission-stream-model", 0.3).with_top_p(0.9))
        .await
        .unwrap();
    let mut completed = None;
    while let Some(item) = stream.next().await {
        if let crate::model::ModelStreamItem::Completed(response) = item {
            completed = Some(response);
        }
    }
    assert_eq!(completed.unwrap().text(), "Hello!");

    let raw = server.join().unwrap();
    assert_eq!(raw.len(), 2);
    assert!(request_body(&raw[1]).get("top_p").is_none());
}

// ---------------------------------------------------------------------------
// Per-request credentials (BearerSource)
// ---------------------------------------------------------------------------

/// A rotating credential: yields `token-1`, `token-2`, ... and counts how
/// often it was told its value was rejected.
#[derive(Default)]
struct RotatingToken {
    reads: std::sync::atomic::AtomicUsize,
    invalidations: std::sync::atomic::AtomicUsize,
}

#[async_trait::async_trait]
impl crate::providers::BearerSource for RotatingToken {
    async fn current(&self) -> crate::Result<Option<String>> {
        let n = self.reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        Ok(Some(format!("token-{n}")))
    }

    fn invalidate(&self) {
        self.invalidations
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// A source that has nothing to present (a keyless endpoint).
struct NoToken;

#[async_trait::async_trait]
impl crate::providers::BearerSource for NoToken {
    async fn current(&self) -> crate::Result<Option<String>> {
        Ok(None)
    }
}

/// A source that cannot produce a credential at all.
struct BrokenToken;

#[async_trait::async_trait]
impl crate::providers::BearerSource for BrokenToken {
    async fn current(&self) -> crate::Result<Option<String>> {
        Err(Error::Model("token file unreadable".to_string()))
    }
}

#[tokio::test]
async fn a_bearer_source_is_read_on_every_request() {
    let (base, server) = serve_sequence(vec![(200, completion_body()), (200, completion_body())]);
    let model = OpenAiModel::new("static-key")
        .with_base_url(&base)
        .with_bearer_source(std::sync::Arc::new(RotatingToken::default()));

    model.invoke(&(), request("gpt-4o", 0.2)).await.unwrap();
    model.invoke(&(), request("gpt-4o", 0.2)).await.unwrap();

    let raw = server.join().unwrap();
    assert_eq!(
        header_value(&raw[0], "authorization").as_deref(),
        Some("Bearer token-1")
    );
    assert_eq!(
        header_value(&raw[1], "authorization").as_deref(),
        Some("Bearer token-2"),
        "a rotated credential is picked up without rebuilding the model"
    );
}

#[tokio::test]
async fn a_bearer_source_is_sent_in_the_configured_auth_style() {
    let (base, server) = serve_sequence(vec![(200, completion_body())]);
    let model = OpenAiModel::new("static-key")
        .with_base_url(&base)
        .with_auth_style(AuthStyle::XApiKey)
        .with_header("x-extra", "kept")
        .with_bearer_source(std::sync::Arc::new(RotatingToken::default()));

    model.invoke(&(), request("gpt-4o", 0.2)).await.unwrap();

    let raw = server.join().unwrap();
    assert_eq!(
        header_value(&raw[0], "x-api-key").as_deref(),
        Some("token-1")
    );
    assert_eq!(header_value(&raw[0], "authorization"), None);
    assert_eq!(header_value(&raw[0], "x-extra").as_deref(), Some("kept"));
}

#[tokio::test]
async fn a_bearer_source_with_nothing_to_present_sends_no_credentials() {
    let (base, server) = serve_sequence(vec![(200, completion_body())]);
    let model = OpenAiModel::new("static-key")
        .with_base_url(&base)
        .with_bearer_source(std::sync::Arc::new(NoToken));

    model.invoke(&(), request("llama3", 0.2)).await.unwrap();

    let raw = server.join().unwrap();
    assert_eq!(header_value(&raw[0], "authorization"), None, "{}", raw[0]);
}

#[tokio::test]
async fn a_rejected_bearer_is_invalidated_at_its_source() {
    let (base, server) = serve_sequence(vec![(
        401,
        r#"{"error":{"message":"invalid token"}}"#.to_string(),
    )]);
    let source = std::sync::Arc::new(RotatingToken::default());
    let model = OpenAiModel::new("")
        .with_base_url(&base)
        .with_bearer_source(source.clone());

    assert!(model.invoke(&(), request("gpt-4o", 0.2)).await.is_err());
    server.join().unwrap();
    assert_eq!(
        source
            .invalidations
            .load(std::sync::atomic::Ordering::SeqCst),
        1,
        "the next request must re-read rather than re-present a refused token"
    );
}

#[tokio::test]
async fn a_failing_bearer_source_fails_the_call() {
    let model = OpenAiModel::new("static-key")
        .with_base_url("http://127.0.0.1:9/v1")
        .with_bearer_source(std::sync::Arc::new(BrokenToken));
    let error = model.invoke(&(), request("gpt-4o", 0.2)).await.unwrap_err();
    assert!(
        error.to_string().contains("token file unreadable"),
        "{error}"
    );
}

#[test]
fn debug_output_reports_a_bearer_source_without_reading_it() {
    let model = OpenAiModel::new("static-key")
        .with_bearer_source(std::sync::Arc::new(RotatingToken::default()));
    let debug = format!("{model:?}");
    assert!(debug.contains("bearer_source: true"), "{debug}");
    assert!(!debug.contains("static-key"), "{debug}");
}

#[tokio::test]
async fn responses_http_sends_native_image_and_opted_in_pdf_in_order() {
    use crate::message::{ContentBlock, ImageRef, MediaRef, UserMessage};
    let (base, server) = serve_sequence(vec![(200, json!({"output_text":"accepted"}).to_string())]);
    let model = OpenAiModel::new("k")
        .with_base_url(&base)
        .with_responses_api_primary()
        .with_responses_document_input(true);
    let request = ModelRequest::new(vec![Message::User(UserMessage {
        content: vec![
            ContentBlock::Text("inspect".into()),
            ContentBlock::Image(ImageRef {
                url: "data:image/png;base64,QQ==".into(),
                mime_type: Some("image/png".into()),
            }),
            ContentBlock::Document(MediaRef::base64("QQ==", "application/pdf")),
        ],
    })]);
    assert_eq!(model.invoke(&(), request).await.unwrap().text(), "accepted");
    let requests = server.join().unwrap();
    assert!(requests[0].starts_with("POST /v1/responses "));
    let body = request_body(&requests[0]);
    assert_eq!(
        body["input"][0]["content"],
        json!([
            {"type":"input_text","text":"inspect"},
            {"type":"input_image","image_url":"data:image/png;base64,QQ=="},
            {"type":"input_file","filename":"document.pdf","file_data":"data:application/pdf;base64,QQ=="}
        ])
    );
}

#[test]
fn valid_native_image_audio_and_assistant_history_serialize_without_io() {
    use crate::message::{ContentBlock, ImageRef, MediaRef, UserMessage};
    use crate::tool::ToolCall;
    let model = OpenAiModel::new("k").with_model("gpt-4.1");
    let user = Message::User(UserMessage {
        content: vec![
            ContentBlock::Image(ImageRef {
                url: "data:image/png;base64,QQ==".into(),
                mime_type: None,
            }),
            ContentBlock::Audio(MediaRef::base64("QQ==", "audio/wav")),
        ],
    });
    let mut text = Message::assistant("visible text");
    let mut tools = Message::assistant("");
    if let Message::Assistant(assistant) = &mut text {
        assistant
            .content
            .push(ContentBlock::thinking("private reasoning"));
        assistant.content.push(ContentBlock::RedactedThinking {
            data: "opaque".into(),
        });
    }
    if let Message::Assistant(assistant) = &mut tools {
        assistant
            .tool_calls
            .push(ToolCall::new("call-1", "lookup", json!({"key":"value"})));
    }
    let body = body_for(&model, &ModelRequest::new(vec![user, text, tools]));
    assert_eq!(
        body["messages"][0]["content"][0]["image_url"]["url"],
        "data:image/png;base64,QQ=="
    );
    assert_eq!(
        body["messages"][0]["content"][1]["input_audio"]["data"],
        "QQ=="
    );
    assert_eq!(body["messages"][1]["content"], "visible text");
    assert!(body["messages"][2]["content"].is_null());
    assert_eq!(body["messages"][2]["tool_calls"][0]["id"], "call-1");
    assert_eq!(
        body["messages"][2]["tool_calls"][0]["function"]["name"],
        "lookup"
    );
    assert_eq!(
        body["messages"][2]["tool_calls"][0]["function"]["arguments"],
        r#"{"key":"value"}"#
    );
}

#[tokio::test]
async fn unserved_model_error_omits_endpoint_credentials() {
    let (base, server) = serve_sequence(vec![(
        200,
        json!({"object": "list", "data": [{"id": "other", "object": "model"}]}).to_string(),
    )]);
    let base = base.replace("http://", "http://operator:hunter2@");
    let model = OpenAiModel::compatible("key", &base, "wanted");
    let error = model.validate_model().await.unwrap_err().to_string();
    server.join().unwrap();
    assert!(!error.contains("hunter2"), "{error}");
    assert!(error.contains("does not serve model `wanted`"), "{error}");
}
