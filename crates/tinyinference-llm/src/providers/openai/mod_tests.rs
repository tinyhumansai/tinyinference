//! Serde-mapping unit tests for the OpenAI provider.
//!
//! These tests exercise the request/response translation in isolation and never
//! touch the network: the request side asserts the JSON shape produced for a
//! representative [`ModelRequest`], and the response side feeds hand-written
//! OpenAI-shaped JSON through [`parse_response`].

use serde_json::json;

use super::*;
use crate::message::{ContentBlock, Message};
use crate::model::{
    BlockDelta, BlockKind, ChatModel, ModelRequest, ModelStreamItem, ProviderError,
    ReasoningEffort, ResponseFormat, StreamAccumulator, ToolChoice,
};
use crate::providers::{ProviderKind, ProviderSpec};
use crate::tool::ToolSchema;

/// Builds a model with a fixed key/model so translation output is deterministic.
fn model() -> OpenAiModel {
    OpenAiModel::new("test-key").with_model("gpt-4.1-mini")
}

#[test]
fn translates_request_to_openai_json_shape() {
    let request = ModelRequest::new(vec![
        Message::system("You are a sentiment classifier."),
        Message::user("I love this product!"),
    ])
    .with_tools(vec![ToolSchema::new(
        "get_weather",
        "Look up the weather for a city.",
        json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"]
        }),
    )])
    .with_tool_choice(ToolChoice::Required)
    .with_response_format(ResponseFormat::json_schema(
        "sentiment",
        json!({
            "type": "object",
            "properties": {
                "sentiment": { "type": "string" },
                "score": { "type": "number" }
            },
            "required": ["sentiment", "score"]
        }),
    ))
    .with_temperature(0.2)
    .with_top_p(0.8)
    .with_stop_sequences(["END"])
    .with_seed(7)
    .with_max_tokens(256);

    let body = model().translate_request(&request).unwrap();
    let value = serde_json::to_value(&body).unwrap();

    assert_eq!(value["model"], json!("gpt-4.1-mini"));

    // Messages: roles and content map straight through.
    assert_eq!(value["messages"][0]["role"], json!("system"));
    assert_eq!(
        value["messages"][0]["content"],
        json!("You are a sentiment classifier.")
    );
    assert_eq!(value["messages"][1]["role"], json!("user"));
    assert_eq!(
        value["messages"][1]["content"],
        json!("I love this product!")
    );

    // Tools: ToolSchema -> {type:"function", function:{...}}.
    assert_eq!(value["tools"][0]["type"], json!("function"));
    assert_eq!(value["tools"][0]["function"]["name"], json!("get_weather"));
    assert_eq!(
        value["tools"][0]["function"]["description"],
        json!("Look up the weather for a city.")
    );
    assert_eq!(
        value["tools"][0]["function"]["parameters"]["properties"]["city"]["type"],
        json!("string")
    );

    // tool_choice: Required -> "required".
    assert_eq!(value["tool_choice"], json!("required"));

    // response_format: JsonSchema -> json_schema with strict:true.
    assert_eq!(value["response_format"]["type"], json!("json_schema"));
    assert_eq!(
        value["response_format"]["json_schema"]["name"],
        json!("sentiment")
    );
    assert_eq!(
        value["response_format"]["json_schema"]["strict"],
        json!(true)
    );
    assert_eq!(
        value["response_format"]["json_schema"]["schema"]["properties"]["score"]["type"],
        json!("number")
    );

    // Sampling params.
    assert_eq!(value["temperature"], json!(0.2));
    assert_eq!(value["top_p"], json!(0.8));
    assert_eq!(value["max_tokens"], json!(256));
    assert_eq!(value["stop"], json!(["END"]));
    assert_eq!(value["seed"], json!(7));
}

#[test]
fn translates_maximum_reasoning_effort() {
    let request = ModelRequest::new(vec![Message::user("solve")])
        .with_model("o3")
        .with_reasoning_effort(ReasoningEffort::XHigh);
    let body = model().translate_request(&request).unwrap();
    let value = serde_json::to_value(body).unwrap();
    assert_eq!(value["reasoning_effort"], "xhigh");
}

#[test]
fn custom_messages_are_never_sent_to_the_provider() {
    let request = ModelRequest::new(vec![
        Message::system("sys"),
        Message::Custom(crate::message::CustomMessage {
            kind: "compaction".into(),
            payload: json!({"summary": "..."}),
            display: Some("Compacted 12 turns".into()),
        }),
        Message::user("hi"),
    ]);
    let body = model().translate_request(&request).unwrap();
    let value = serde_json::to_value(&body).unwrap();
    let messages = value["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["role"], json!("system"));
    assert_eq!(messages[1]["role"], json!("user"));
}

#[test]
fn translates_provider_options_for_local_openai_compatible_models() {
    let request = ModelRequest::new(vec![Message::user("hi")])
        .with_temperature(0.1)
        .with_provider_options(json!({
            "temperature": 9.9,
            "stream": true,
            "hotness": "spicy",
            "reasoning": { "effort": "high" },
            "options": {
                "num_ctx": 8192,
                "top_k": 40,
                "repeat_penalty": 1.1,
                "mirostat": 2
            },
            "keep_alive": "10m"
        }));

    let value = serde_json::to_value(
        OpenAiModel::ollama()
            .with_model("qwen2.5")
            .translate_request(&request)
            .unwrap(),
    )
    .unwrap();

    assert_eq!(value["model"], json!("qwen2.5"));
    assert_eq!(value["temperature"], json!(0.1));
    assert!(value.get("stream").is_none());
    assert_eq!(value["hotness"], json!("spicy"));
    assert_eq!(value["reasoning"]["effort"], json!("high"));
    assert_eq!(value["options"]["num_ctx"], json!(8192));
    assert_eq!(value["options"]["top_k"], json!(40));
    assert_eq!(value["options"]["repeat_penalty"], json!(1.1));
    assert_eq!(value["options"]["mirostat"], json!(2));
    assert_eq!(value["keep_alive"], json!("10m"));
}

#[test]
fn rejects_non_object_provider_options_for_openai_compatible_models() {
    let request =
        ModelRequest::new(vec![Message::user("hi")]).with_provider_options(json!(["top_k", 40]));

    let error = model().translate_request(&request).unwrap_err();

    assert!(matches!(error, Error::Validation(_)));
    assert!(
        error
            .to_string()
            .contains("provider_options for OpenAI-compatible providers must be a JSON object")
    );
}

#[test]
fn translates_named_tool_choice_and_omits_when_no_tools() {
    // Named tool -> structured object.
    let with_tool = ModelRequest::new(vec![Message::user("hi")])
        .with_tools(vec![ToolSchema::new("t", "d", json!({}))])
        .with_tool_choice(ToolChoice::Tool("t".to_string()));
    let value = serde_json::to_value(model().translate_request(&with_tool).unwrap()).unwrap();
    assert_eq!(
        value["tool_choice"],
        json!({ "type": "function", "function": { "name": "t" } })
    );

    // No declared tools -> tool_choice (and tools) omitted entirely.
    let no_tools = ModelRequest::new(vec![Message::user("hi")]);
    let value = serde_json::to_value(model().translate_request(&no_tools).unwrap()).unwrap();
    assert!(value.get("tool_choice").is_none());
    assert!(value.get("tools").is_none());
    assert!(value.get("response_format").is_none());
}

#[test]
fn translates_assistant_tool_calls_to_stringified_arguments() {
    let request = ModelRequest::new(vec![
        Message::user("What is the weather in Paris?"),
        Message::Assistant(AssistantMessage {
            id: Some("msg-1".to_string()),
            content: Vec::new(),
            tool_calls: vec![ToolCall {
                id: "call-1".to_string(),
                name: "get_weather".to_string(),
                arguments: json!({ "city": "Paris" }),
                invalid: None,
            }],
            usage: None,
            origin: None,
        }),
        Message::tool("call-1", "sunny, 21C"),
    ]);

    let value = serde_json::to_value(model().translate_request(&request).unwrap()).unwrap();

    // Assistant message: no content, one tool call with stringified arguments.
    let assistant = &value["messages"][1];
    assert_eq!(assistant["role"], json!("assistant"));
    assert!(assistant.get("content").is_none());
    assert_eq!(assistant["tool_calls"][0]["id"], json!("call-1"));
    assert_eq!(assistant["tool_calls"][0]["type"], json!("function"));
    assert_eq!(
        assistant["tool_calls"][0]["function"]["name"],
        json!("get_weather")
    );
    // Arguments are a JSON *string*.
    assert_eq!(
        assistant["tool_calls"][0]["function"]["arguments"],
        json!("{\"city\":\"Paris\"}")
    );

    // Tool result message carries the correlation id.
    let tool = &value["messages"][2];
    assert_eq!(tool["role"], json!("tool"));
    assert_eq!(tool["tool_call_id"], json!("call-1"));
    assert_eq!(tool["content"], json!("sunny, 21C"));
}

#[test]
fn translates_structured_tool_result_content() {
    let request = ModelRequest::new(vec![Message::Tool(crate::message::ToolMessage {
        tool_call_id: "call-1".into(),
        content: vec![ContentBlock::Json(json!({"temperature": 21}))],
        trusted_verbatim: false,
        artifact: None,
    })]);
    let value = serde_json::to_value(model().translate_request(&request).unwrap()).unwrap();
    assert_eq!(
        value["messages"][0]["content"],
        json!("{\"temperature\":21}")
    );
}

#[test]
fn translates_structured_system_content_and_rejects_images() {
    let request = ModelRequest::new(vec![Message::System(crate::message::SystemMessage {
        content: vec![ContentBlock::Json(json!({"policy": "strict"}))],
        ..Default::default()
    })]);
    let value = serde_json::to_value(model().translate_request(&request).unwrap()).unwrap();
    assert_eq!(
        value["messages"][0]["content"],
        json!("{\"policy\":\"strict\"}")
    );

    let invalid = ModelRequest::new(vec![Message::System(crate::message::SystemMessage {
        content: vec![ContentBlock::Image(crate::message::ImageRef {
            url: "https://example.test/image.png".into(),
            mime_type: None,
        })],
        ..Default::default()
    })]);
    assert!(model().translate_request(&invalid).is_err());
}

#[test]
fn parses_openai_response_with_content_tool_call_and_usage() {
    // Hand-written OpenAI-shaped response JSON.
    let body = json!({
        "id": "chatcmpl-abc123",
        "object": "chat.completion",
        "model": "gpt-4.1-mini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Let me check the weather for you.",
                    "tool_calls": [
                        {
                            "id": "call-99",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": "{\"city\":\"Paris\"}"
                            }
                        }
                    ]
                },
                "finish_reason": "tool_calls"
            }
        ],
        "usage": {
            "prompt_tokens": 42,
            "completion_tokens": 8,
            "total_tokens": 50,
            "prompt_tokens_details": { "cached_tokens": 30 },
            "completion_tokens_details": { "reasoning_tokens": 6 }
        }
    });

    let response = parse_response(body.clone()).unwrap();

    // Message id + text content.
    assert_eq!(response.message.id.as_deref(), Some("chatcmpl-abc123"));
    assert_eq!(response.text(), "Let me check the weather for you.");

    // Tool call parsed back into structured arguments.
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call-99");
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, json!({ "city": "Paris" }));

    // Finish reason.
    assert_eq!(response.finish_reason.as_deref(), Some("tool_calls"));

    // Usage mapping, including cached -> cache_read_tokens.
    let usage = response.usage.expect("usage present");
    assert_eq!(usage.input_tokens, 42);
    assert_eq!(usage.output_tokens, 8);
    assert_eq!(usage.total_tokens, 50);
    assert_eq!(usage.cache_read_tokens, 30);
    assert_eq!(usage.reasoning_tokens, 6);

    // Raw JSON preserved verbatim.
    assert_eq!(response.raw, Some(body));
}

#[test]
fn parse_response_marks_invalid_tool_argument_json_instead_of_failing() {
    // Malformed argument JSON must not fail the whole model call (which made
    // small local models appear "broken"). Instead the call is surfaced as an
    // `invalid` ToolCall with the raw arguments preserved so the agent loop can
    // feed the error back to the model.
    let body = json!({
        "id": "chatcmpl-badargs",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-bad",
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "arguments": "{\"q\":"
                            }
                        }
                    ]
                },
                "finish_reason": "tool_calls"
            }
        ]
    });

    let response = parse_response(body).expect("malformed args must not fail the call");
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call-bad");
    assert_eq!(calls[0].name, "lookup");
    // Raw arguments preserved verbatim as a JSON string value.
    assert_eq!(calls[0].arguments, json!("{\"q\":"));
    let reason = calls[0].invalid.as_deref().expect("call marked invalid");
    assert!(reason.contains("call-bad"), "{reason}");
    assert!(reason.contains("lookup"), "{reason}");
    assert!(reason.contains("raw arguments"), "{reason}");
}

#[test]
fn parses_id_less_tool_call_with_synthesized_fallback_id() {
    // Ollama's /v1 endpoint omitted the tool-call `id` entirely until v0.12.11,
    // and some servers omit `type`. Neither may fail deserialization; a
    // missing/empty id gets the same `tool-{index}` fallback the streaming path
    // uses so the agent loop can still correlate the result.
    let body = json!({
        "id": "chatcmpl-noid",
        "choices": [{
            "message": {
                "role": "assistant",
                "tool_calls": [
                    // No `id`, no `type`.
                    { "function": { "name": "ping", "arguments": "{}" } },
                    // Explicit empty id is treated as absent.
                    { "id": "", "type": "function", "function": { "name": "pong", "arguments": "{\"n\":1}" } }
                ]
            },
            "finish_reason": "tool_calls"
        }]
    });

    let response = parse_response(body).unwrap();
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 2);
    assert!(calls[0].id.starts_with("tacall-"));
    assert_eq!(calls[0].name, "ping");
    assert_eq!(calls[0].arguments, json!({}));
    assert!(calls[1].id.starts_with("tacall-"));
    assert_ne!(calls[0].id, calls[1].id);
    assert_eq!(calls[1].name, "pong");
    assert_eq!(calls[1].arguments, json!({ "n": 1 }));
}

#[test]
fn parses_object_form_tool_arguments() {
    // Some OpenAI-compatible servers send `function.arguments` as a JSON object
    // instead of the OpenAI-standard stringified JSON. It must normalize to the
    // same parsed arguments, not fail the response.
    let body = json!({
        "id": "chatcmpl-obj",
        "choices": [{
            "message": {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call-obj",
                    "type": "function",
                    "function": { "name": "get_weather", "arguments": { "city": "Paris" } }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });

    let response = parse_response(body).unwrap();
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, json!({ "city": "Paris" }));
    assert!(
        calls[0].invalid.is_none(),
        "object args are valid, not invalid"
    );
}

#[test]
fn parses_text_only_response_without_usage_details() {
    let body = json!({
        "id": "chatcmpl-xyz",
        "choices": [
            {
                "message": { "role": "assistant", "content": "Hello!" },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "total_tokens": 7
        }
    });

    let response = parse_response(body).unwrap();
    assert_eq!(response.text(), "Hello!");
    assert!(response.tool_calls().is_empty());
    assert_eq!(response.finish_reason.as_deref(), Some("stop"));
    let usage = response.usage.unwrap();
    assert_eq!(usage.input_tokens, 5);
    assert_eq!(usage.cache_read_tokens, 0);
}

#[test]
fn an_output_limit_stop_is_reported_as_length_whatever_the_gateway_calls_it() {
    // Gemini behind an OpenAI-compatible gateway spells the output cap
    // `MAX_TOKENS`; the response carries the canonical `length` and keeps the
    // wire value on `raw`.
    let body = json!({
        "id": "chatcmpl-cut",
        "choices": [
            { "message": { "role": "assistant", "content": "cut" }, "finish_reason": "MAX_TOKENS" }
        ],
        "usage": { "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7 }
    });
    let response = parse_response(body).unwrap();
    assert_eq!(response.finish_reason.as_deref(), Some("length"));
    assert_eq!(
        response.raw.as_ref().unwrap()["choices"][0]["finish_reason"],
        json!("MAX_TOKENS")
    );
}

#[test]
fn total_tokens_falls_back_to_prompt_plus_completion_when_omitted() {
    // Some OpenAI-compatible backends omit `total_tokens` entirely; it must
    // not silently deserialize to a misleading `0` when prompt/completion
    // tokens were clearly reported.
    let body = json!({
        "id": "chatcmpl-omit",
        "choices": [
            {
                "message": { "role": "assistant", "content": "Hi!" },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 2
        }
    });

    let response = parse_response(body).unwrap();
    let usage = response.usage.unwrap();
    assert_eq!(usage.input_tokens, 5);
    assert_eq!(usage.output_tokens, 2);
    assert_eq!(usage.total_tokens, 7);
}

#[test]
fn parses_empty_tool_arguments_as_empty_object() {
    // Some compat backends send an empty arguments string for a zero-argument
    // tool call; it must map to `{}`, not fail as malformed JSON.
    let body = json!({
        "id": "chatcmpl-noargs",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-empty",
                            "type": "function",
                            "function": { "name": "ping", "arguments": "" }
                        }
                    ]
                },
                "finish_reason": "tool_calls"
            }
        ]
    });

    let response = parse_response(body).unwrap();
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "ping");
    assert_eq!(calls[0].arguments, json!({}));
}

#[tokio::test]
async fn sse_stream_empty_tool_arguments_reconstruct_as_empty_object() {
    // A streamed tool call whose only arguments fragment is empty. The merged
    // call must carry `{}` rather than fail terminally.
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-x\",\"function\":{\"name\":\"ping\",\"arguments\":\"\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];

    let items = collect_sse(raw).await;
    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let response = merged.finish().unwrap();
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "ping");
    assert_eq!(calls[0].arguments, json!({}));
}

#[test]
fn parse_response_errors_on_empty_choices() {
    let body = json!({ "id": "x", "choices": [] });
    let err = parse_response(body).unwrap_err();
    assert!(matches!(err, Error::Model(_)));
}

#[test]
fn parse_error_body_classifies_retryability_by_http_status() {
    // Regression test: retry used to see every provider failure flattened
    // into `Error::Model(String)`, so it could not distinguish a
    // retryable 429 from a non-retryable 401 and retried both. The status
    // code alone must fully determine `ProviderError::retryable`.
    let m = model();

    let unauthorized = m.parse_error_body(
        401,
        r#"{"error":{"message":"Incorrect API key provided","type":"invalid_request_error","code":"invalid_api_key"}}"#,
        None,
    );
    assert_eq!(unauthorized.status, Some(401));
    assert!(!unauthorized.retryable, "401 must not be retryable");

    let rate_limited = m.parse_error_body(
        429,
        r#"{"error":{"message":"Rate limit reached","type":"requests","code":"rate_limit_exceeded"}}"#,
        None,
    );
    assert_eq!(rate_limited.status, Some(429));
    assert!(rate_limited.retryable, "429 must be retryable");

    let server_error = m.parse_error_body(500, r#"{"error":{"message":"internal error"}}"#, None);
    assert!(server_error.retryable, "5xx must be retryable");
}

#[test]
fn parse_error_body_carries_retry_after_into_the_structured_error() {
    // A 429 usually says how long to wait. The retry layer prefers
    // `retry_after_ms` over its own backoff curve, and the Anthropic
    // transport already fills it from the same header; this transport used
    // to hardcode `None`, so a server-supplied wait was never honoured on
    // OpenAI-compatible endpoints (including the managed backend).
    let m = model();
    let body = r#"{"error":{"message":"Upstream rate limit exceeded for model 'x'. Please retry shortly.","type":"rate_limit_error"}}"#;

    let with_header = m.parse_error_body(429, body, Some("7"));
    assert_eq!(with_header.status, Some(429));
    assert!(with_header.retryable);
    assert_eq!(with_header.retry_after_ms, Some(7_000));

    // Without the header there is still no number in the message to fall
    // back on, so the field stays empty rather than guessing.
    let without_header = m.parse_error_body(429, body, None);
    assert_eq!(without_header.retry_after_ms, None);

    let unparseable = m.parse_error_body(429, body, Some("soon"));
    assert_eq!(unparseable.retry_after_ms, None);
}

#[test]
fn reasoning_tag_extraction_defaults_off_for_hosted_openai_only() {
    // Hosted OpenAI never emits inline `<think>` reasoning; unconditional
    // extraction there would silently strip legitimate content mentioning a
    // literal tag. The built-in default therefore only takes effect for
    // non-hosted base URLs, while an explicit override always wins.
    let hosted = OpenAiModel::new("k");
    assert!(
        hosted.effective_reasoning_tags().is_none(),
        "hosted default must not extract inline tags"
    );

    let local = OpenAiModel::compatible("k", "http://localhost:1234/v1", "m");
    assert!(
        local.effective_reasoning_tags().is_some(),
        "compat endpoints get extraction by default"
    );
    assert!(OpenAiModel::ollama().effective_reasoning_tags().is_some());

    let forced = OpenAiModel::new("k")
        .with_reasoning_tag_extraction(Some(ReasoningTagExtraction::default()));
    assert!(
        forced.effective_reasoning_tags().is_some(),
        "explicit override forces extraction on for the hosted base URL"
    );

    let disabled = OpenAiModel::ollama().with_reasoning_tag_extraction(None);
    assert!(
        disabled.effective_reasoning_tags().is_none(),
        "explicit None disables extraction everywhere"
    );
}

#[test]
fn compatible_presets_set_base_url_and_default_model() {
    let deepseek = OpenAiModel::deepseek("k");
    assert_eq!(deepseek.provider(), "deepseek");
    assert_eq!(deepseek.base_url(), "https://api.deepseek.com/v1");
    assert_eq!(deepseek.model(), "deepseek-chat");

    let anthropic = OpenAiModel::anthropic("k");
    assert_eq!(anthropic.provider(), "anthropic");
    assert_eq!(anthropic.base_url(), "https://api.anthropic.com/v1");
    assert_eq!(anthropic.model(), "claude-3-5-sonnet-latest");

    let ollama = OpenAiModel::ollama();
    assert_eq!(ollama.provider(), "ollama");
    assert_eq!(ollama.base_url(), "http://localhost:11434/v1");
    assert_eq!(ollama.model(), "llama3.2");

    // A custom model override still wins over the preset default.
    let custom = OpenAiModel::groq("k").with_model("mixtral-8x7b");
    assert_eq!(custom.base_url(), "https://api.groq.com/openai/v1");
    assert_eq!(custom.model(), "mixtral-8x7b");

    // Fully generic compatible endpoint.
    let generic = OpenAiModel::compatible("k", "https://example.test/v1/", "my-model");
    assert_eq!(generic.provider(), "openai");
    assert_eq!(generic.base_url(), "https://example.test/v1");
    assert_eq!(generic.model(), "my-model");

    let named = OpenAiModel::compatible_provider(
        "custom",
        "k",
        "https://custom.example/v1/",
        "custom-model",
    );
    assert_eq!(named.provider(), "custom");
    assert_eq!(named.base_url(), "https://custom.example/v1");
    assert_eq!(named.model(), "custom-model");
}

#[test]
fn provider_spec_builds_compatible_model() {
    let spec = ProviderSpec::for_kind(ProviderKind::Ollama).with_model("qwen2.5");
    let model = OpenAiModel::from_spec(spec, "ignored").unwrap();

    assert_eq!(model.provider(), "ollama");
    assert_eq!(model.base_url(), "http://localhost:11434/v1");
    assert_eq!(model.model(), "qwen2.5");
    assert_eq!(
        <OpenAiModel as ChatModel<()>>::profile(&model)
            .unwrap()
            .provider
            .as_deref(),
        Some("ollama")
    );
}

#[test]
fn provider_failed_stream_item_finishes_as_provider_error() {
    // A streamed `ProviderFailed` must finish as `Error::Provider` with
    // the structured error preserved (status/code/`retryable`), so the retry
    // layer classifies it from `retryable` instead of the old behavior that
    // stringified it into `Model` and always retried it as transient.
    let mut accumulator = StreamAccumulator::new();
    accumulator.push(&ModelStreamItem::ProviderFailed(ProviderError {
        provider: "groq".to_string(),
        model: Some("llama-3.3-70b-versatile".to_string()),
        status: Some(429),
        code: Some("rate_limit".to_string()),
        message: "too many requests".to_string(),
        retryable: true,
        retry_after_ms: None,
        raw: None,
        partial_message: None,
        stop_reason: None,
    }));

    match accumulator.finish().unwrap_err() {
        Error::Provider(error) => {
            assert_eq!(error.provider, "groq");
            assert_eq!(error.status, Some(429));
            assert_eq!(error.code.as_deref(), Some("rate_limit"));
            assert_eq!(error.message, "too many requests");
            assert!(error.retryable);
        }
        other => panic!("expected Provider error, got {other:?}"),
    }
}

#[tokio::test]
async fn sse_stream_parses_text_tool_calls_and_usage() {
    use futures::StreamExt;

    // Two text fragments, a tool-call split across chunks, then usage + [DONE].
    // Chunk boundaries deliberately split a `data:` line so the buffer-join path
    // is exercised.
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-1\",\"function\":{\"name\":\"lookup\",\"arg".to_vec(),
        b"uments\":\"{\\\"q\\\":\"}}]}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"42}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n".to_vec(),
        b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3,\"total_tokens\":8}}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];
    let bytes = futures::stream::iter(
        raw.into_iter()
            .map(|v| Ok::<bytes::Bytes, Error>(bytes::Bytes::from(v))),
    );

    let state = SseState {
        bytes: Box::pin(bytes),
        buf: Vec::new(),
        pending: std::collections::VecDeque::new(),
        acc: OpenAiStreamAcc::default(),
        provider: "openai".to_string(),
        model: "gpt-4.1-mini".to_string(),
        started: false,
        finished: false,
        completion_seen: false,
        terminal_emitted: false,
    };
    let items: Vec<ModelStreamItem> = futures::stream::unfold(state, sse_next).collect().await;

    // First item is Started; last is Completed.
    assert!(matches!(items.first(), Some(ModelStreamItem::Started)));
    assert!(matches!(items.last(), Some(ModelStreamItem::Completed(_))));

    // Two text message deltas reconstruct "Hello".
    let text: String = items
        .iter()
        .filter_map(|item| match item {
            ModelStreamItem::MessageDelta(delta) => Some(delta.text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "Hello");

    // Tool-call argument fragments streamed as ToolCallDelta items.
    let tool_deltas = items
        .iter()
        .filter(|item| matches!(item, ModelStreamItem::ToolCallDelta(_)))
        .count();
    assert_eq!(tool_deltas, 2);
    assert!(
        items
            .iter()
            .filter_map(|item| match item {
                ModelStreamItem::ToolCallDelta(delta) => Some(delta.call_id.as_str()),
                _ => None,
            })
            .all(|call_id| call_id == "call-1")
    );

    // A usage delta was emitted.
    assert!(
        items
            .iter()
            .any(|item| matches!(item, ModelStreamItem::UsageDelta(_)))
    );

    // The merged final response carries the reassembled tool call and usage.
    let merged = StreamAccumulator::new();
    let mut merged = merged;
    for item in &items {
        merged.push(item);
    }
    let response = merged.finish().unwrap();
    assert_eq!(response.text(), "Hello");
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call-1");
    assert_eq!(calls[0].name, "lookup");
    assert_eq!(calls[0].arguments, json!({ "q": 42 }));
    assert_eq!(response.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(response.usage.unwrap().total_tokens, 8);
}

#[tokio::test]
async fn sse_stream_preserves_reasoning_content_as_side_channel() {
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think \"}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"reasoning\":\"carefully\"}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"content\":\"answer\"},\"finish_reason\":\"stop\"}]}\n\n"
            .to_vec(),
        b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":7,\"total_tokens\":12,\"completion_tokens_details\":{\"reasoning_tokens\":4}}}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];

    let items = collect_sse(raw).await;

    let reasoning: String = items
        .iter()
        .filter_map(|item| match item {
            ModelStreamItem::MessageDelta(delta) => Some(delta.reasoning.clone()),
            _ => None,
        })
        .collect();
    let text: String = items
        .iter()
        .filter_map(|item| match item {
            ModelStreamItem::MessageDelta(delta) => Some(delta.text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning, "think carefully");
    assert_eq!(text, "answer");

    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    assert_eq!(merged.reasoning(), "think carefully");
    let response = merged.finish().unwrap();
    assert_eq!(response.text(), "answer");
    // The merged response leads with the preserved (unsigned) thinking block.
    assert_eq!(
        response.message.content.first(),
        Some(&crate::message::ContentBlock::Thinking {
            text: "think carefully".into(),
            signature: None,
        })
    );
    let usage = response.usage.unwrap();
    assert_eq!(usage.reasoning_tokens, 4);
}

#[tokio::test]
async fn sse_stream_invalid_tool_argument_json_reconstructs_as_invalid_call() {
    // A streamed tool call whose reassembled arguments are malformed must not
    // fail the stream terminally: it reconstructs as an `invalid` ToolCall (raw
    // arguments preserved) so the agent loop can feed the error back to the
    // model and the call still resolves instead of stalling the loop.
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-bad\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":\"}}]}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];

    let items = collect_sse(raw).await;

    // No terminal failure is emitted; the stream completes normally.
    assert!(
        !items
            .iter()
            .any(|item| matches!(item, ModelStreamItem::ProviderFailed(_))),
        "malformed args must not emit ProviderFailed"
    );
    assert!(matches!(items.last(), Some(ModelStreamItem::Completed(_))));

    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let response = merged
        .finish()
        .expect("stream must reconstruct an invalid call, not fail");
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call-bad");
    assert_eq!(calls[0].name, "lookup");
    assert_eq!(calls[0].arguments, json!("{\"q\":"));
    let reason = calls[0].invalid.as_deref().expect("call marked invalid");
    assert!(reason.contains("call-bad"), "{reason}");
    assert!(reason.contains("lookup"), "{reason}");
}

/// Drives an SSE byte stream through the parser and returns every item.
async fn collect_sse(raw: Vec<Vec<u8>>) -> Vec<ModelStreamItem> {
    use futures::StreamExt;

    let bytes = futures::stream::iter(
        raw.into_iter()
            .map(|v| Ok::<bytes::Bytes, Error>(bytes::Bytes::from(v))),
    );
    let state = SseState {
        bytes: Box::pin(bytes),
        buf: Vec::new(),
        pending: std::collections::VecDeque::new(),
        acc: OpenAiStreamAcc::default(),
        provider: "openai".to_string(),
        model: "gpt-4.1-mini".to_string(),
        started: false,
        finished: false,
        completion_seen: false,
        terminal_emitted: false,
    };
    futures::stream::unfold(state, sse_next).collect().await
}

/// Like [`collect_sse`], but with a specific inline reasoning-tag extraction
/// config (`None` disables inline extraction).
async fn collect_sse_with(
    raw: Vec<Vec<u8>>,
    reasoning_tags: Option<ReasoningTagExtraction>,
) -> Vec<ModelStreamItem> {
    use futures::StreamExt;

    let bytes = futures::stream::iter(
        raw.into_iter()
            .map(|v| Ok::<bytes::Bytes, Error>(bytes::Bytes::from(v))),
    );
    let state = SseState {
        bytes: Box::pin(bytes),
        buf: Vec::new(),
        pending: std::collections::VecDeque::new(),
        acc: OpenAiStreamAcc::new(reasoning_tags),
        provider: "openai".to_string(),
        model: "gpt-4.1-mini".to_string(),
        started: false,
        finished: false,
        completion_seen: false,
        terminal_emitted: false,
    };
    futures::stream::unfold(state, sse_next).collect().await
}

/// Concatenates the reasoning fragments across every streamed `MessageDelta`.
fn stream_reasoning(items: &[ModelStreamItem]) -> String {
    items
        .iter()
        .filter_map(|item| match item {
            ModelStreamItem::MessageDelta(delta) => Some(delta.reasoning.clone()),
            _ => None,
        })
        .collect()
}

/// Concatenates the text of every leading `Thinking` block on a response.
fn response_reasoning(response: &ModelResponse) -> String {
    response
        .message
        .content
        .iter()
        .filter_map(|block| block.as_thinking().map(|(text, _)| text.to_string()))
        .collect()
}

/// Concatenates the visible-text fragments across every streamed `MessageDelta`.
fn stream_text(items: &[ModelStreamItem]) -> String {
    items
        .iter()
        .filter_map(|item| match item {
            ModelStreamItem::MessageDelta(delta) => Some(delta.text.clone()),
            _ => None,
        })
        .collect()
}

/// Builds a one-content-delta SSE body carrying `content`, then a stop chunk.
fn content_chunks(deltas: &[&str]) -> Vec<Vec<u8>> {
    let mut raw: Vec<Vec<u8>> = deltas
        .iter()
        .map(|d| {
            format!(
                "data: {}\n\n",
                json!({ "choices": [{ "delta": { "content": d } }] })
            )
            .into_bytes()
        })
        .collect();
    raw.push(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n".to_vec());
    raw.push(b"data: [DONE]\n\n".to_vec());
    raw
}

#[tokio::test]
async fn sse_stream_extracts_inline_think_tags() {
    let items = collect_sse_with(
        content_chunks(&["<think>reasoning here</think>", "the answer"]),
        Some(ReasoningTagExtraction::default()),
    )
    .await;

    // Live deltas keep chain-of-thought off the visible channel.
    assert_eq!(stream_reasoning(&items), "reasoning here");
    assert_eq!(stream_text(&items), "the answer");

    // The terminal response carries a leading Thinking block + clean text.
    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let response = merged.finish().unwrap();
    assert_eq!(response.text(), "the answer");
    assert_eq!(response_reasoning(&response), "reasoning here");
    assert_eq!(
        response.message.content.first(),
        Some(&crate::message::ContentBlock::Thinking {
            text: "reasoning here".into(),
            signature: None,
        })
    );
}

#[tokio::test]
async fn sse_stream_inline_think_tag_split_across_deltas() {
    // The opening tag is split across three network chunks: `<th`, `ink`, `>`.
    let items = collect_sse_with(
        content_chunks(&["before<th", "ink", ">secret</think>after"]),
        Some(ReasoningTagExtraction::default()),
    )
    .await;

    assert_eq!(stream_reasoning(&items), "secret");
    assert_eq!(stream_text(&items), "beforeafter");

    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let response = merged.finish().unwrap();
    assert_eq!(response.text(), "beforeafter");
    assert_eq!(response_reasoning(&response), "secret");
}

#[tokio::test]
async fn sse_stream_disabled_extraction_leaks_think_tags() {
    // With extraction disabled the inline tags pass straight through — the
    // documented opt-out behavior.
    let items = collect_sse_with(content_chunks(&["<think>cot</think>answer"]), None).await;

    assert_eq!(stream_text(&items), "<think>cot</think>answer");
    assert_eq!(stream_reasoning(&items), "");
}

#[tokio::test]
async fn sse_stream_side_channel_and_inline_reasoning_combine() {
    // A response carrying BOTH a side-channel reasoning fragment and an inline
    // <think> section: side-channel leads, inline follows, joined by the
    // configured separator.
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"side\"}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"content\":\"<think>inline</think>done\"},\"finish_reason\":\"stop\"}]}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];
    let items = collect_sse_with(raw, Some(ReasoningTagExtraction::default())).await;

    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let response = merged.finish().unwrap();
    assert_eq!(response.text(), "done");
    assert_eq!(response_reasoning(&response), "side\ninline");
}

#[tokio::test]
async fn sse_stream_start_with_reasoning_deepseek_template() {
    // DeepSeek-R1 template: output begins mid-reasoning, only a closing tag.
    let items = collect_sse_with(
        content_chunks(&["chain of thought", "</think>final"]),
        Some(ReasoningTagExtraction::default().with_start_with_reasoning(true)),
    )
    .await;

    assert_eq!(stream_reasoning(&items), "chain of thought");
    assert_eq!(stream_text(&items), "final");

    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let response = merged.finish().unwrap();
    assert_eq!(response.text(), "final");
    assert_eq!(response_reasoning(&response), "chain of thought");
}

#[test]
fn parse_chat_response_extracts_inline_think_and_side_channel() {
    let body = json!({
        "id": "chatcmpl-think",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "reasoning_content": "side",
                    "content": "<think>inline</think>\n\nThe answer is 42."
                },
                "finish_reason": "stop"
            }
        ]
    });

    let cfg = ReasoningTagExtraction::default();
    let response = parse_chat_response(body, Some(&cfg)).unwrap();
    assert_eq!(response.text(), "The answer is 42.");
    // Side-channel leads, inline follows, separator-joined.
    assert_eq!(response_reasoning(&response), "side\ninline");
}

#[test]
fn parse_chat_response_without_config_leaves_inline_tags_in_text() {
    let body = json!({
        "id": "chatcmpl-plain",
        "choices": [
            { "message": { "role": "assistant", "content": "<think>x</think>y" }, "finish_reason": "stop" }
        ]
    });

    let response = parse_chat_response(body, None).unwrap();
    assert_eq!(response.text(), "<think>x</think>y");
    assert_eq!(response_reasoning(&response), "");
}

/// A thinking model behind an OpenAI-compatible gateway returns the message
/// `content` as a list of typed parts. Text parts are the answer; thinking
/// parts are reasoning, after any side-channel reasoning, and never visible.
#[test]
fn parse_chat_response_reads_list_content_parts() {
    let body = json!({
        "id": "chatcmpl-list",
        "choices": [{
            "message": {
                "role": "assistant",
                "reasoning_content": "side ",
                "content": [
                    { "type": "thinking", "thinking": [{ "type": "text", "text": "plan" }], "closed": true },
                    { "type": "text", "text": "{\"reason\":" },
                    { "type": "unknown_part", "data": 1 },
                    { "type": "text", "text": "\"ok\"}" }
                ]
            },
            "finish_reason": "stop"
        }]
    });

    let response = parse_chat_response(body, None).unwrap();
    assert_eq!(response.text(), "{\"reason\":\"ok\"}");
    assert_eq!(response_reasoning(&response), "side plan");
    assert!(matches!(
        response.message.content.as_slice(),
        [ContentBlock::Thinking { .. }, ContentBlock::Text(_)]
    ));
}

/// The body a response observer sees for a streamed invoke parses back to the
/// same usage the collected stream reports, every counter included.
#[tokio::test]
async fn an_assembled_completion_body_keeps_the_streamed_usage() {
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"reasoning_content\":\"hm\"}}]}\n\n".to_vec(),
        b"data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n".to_vec(),
        b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":40,\"completion_tokens\":9,\"total_tokens\":49,\"prompt_tokens_details\":{\"cached_tokens\":11,\"cache_write_tokens\":7},\"completion_tokens_details\":{\"reasoning_tokens\":3}}}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];
    let response = collect_sse(raw)
        .await
        .into_iter()
        .find_map(|item| match item {
            ModelStreamItem::Completed(response) => Some(response),
            _ => None,
        })
        .expect("stream ends with Completed");
    let usage = response.usage.expect("streamed usage");
    assert_eq!(usage.cache_creation_tokens, 7);

    let reparsed = parse_chat_response(assembled_completion_body(&response, "m"), None).unwrap();
    assert_eq!(reparsed.usage, Some(usage));
    assert_eq!(reparsed.message.content, response.message.content);
}

/// A streamed tool call whose arguments cannot be parsed stays invalid when
/// the assembled body is parsed back: its original text is not re-encoded
/// into a valid JSON string.
#[tokio::test]
async fn an_assembled_completion_body_keeps_invalid_tool_arguments_invalid() {
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-1\",\"function\":{\"name\":\"lookup\",\"arguments\":\"not json\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];
    let response = collect_sse(raw)
        .await
        .into_iter()
        .find_map(|item| match item {
            ModelStreamItem::Completed(response) => Some(response),
            _ => None,
        })
        .expect("stream ends with Completed");
    assert!(response.tool_calls()[0].invalid.is_some());

    let reparsed = parse_chat_response(assembled_completion_body(&response, "m"), None).unwrap();
    let call = &reparsed.tool_calls()[0];
    assert!(
        call.invalid.is_some(),
        "re-parsed call lost its invalid marker: {call:?}"
    );
    assert_eq!(call.arguments, response.tool_calls()[0].arguments);
}

/// The assembled body names the model the request used.
#[test]
fn an_assembled_completion_body_names_the_model() {
    let response = parse_chat_response(
        json!({ "choices": [{ "message": { "role": "assistant", "content": "hi" }, "finish_reason": "stop" }] }),
        None,
    )
    .unwrap();
    assert_eq!(
        assembled_completion_body(&response, "glm-5.3-flash")["model"],
        json!("glm-5.3-flash")
    );
}

/// A non-streaming retry after a refused stream gets only what is left of the
/// call's time budget, and none once it is spent.
#[test]
fn remaining_budget_subtracts_elapsed_time() {
    use std::time::Duration;
    let ms = Duration::from_millis;
    assert_eq!(
        super::transport::remaining_budget(ms(1000), ms(400)),
        Some(ms(600))
    );
    assert_eq!(super::transport::remaining_budget(ms(1000), ms(1000)), None);
    assert_eq!(super::transport::remaining_budget(ms(1000), ms(1500)), None);
}

#[tokio::test]
async fn sse_stream_reassembles_multibyte_char_split_across_chunks() {
    // A 4-byte emoji in the content payload, split down the middle across two
    // network chunks. A lossy per-chunk decode would corrupt it into U+FFFD
    // replacement characters; the byte buffer must reassemble it first.
    let line = "data: {\"choices\":[{\"delta\":{\"content\":\"hi😀\"}}]}\n\n";
    let bytes = line.as_bytes();
    let split = line.find('😀').unwrap() + 2; // inside the 4-byte sequence
    let raw: Vec<Vec<u8>> = vec![
        bytes[..split].to_vec(),
        bytes[split..].to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];

    let items = collect_sse(raw).await;

    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let response = merged.finish().unwrap();
    assert_eq!(response.text(), "hi😀");
}

#[tokio::test]
async fn sse_stream_processes_many_lines_in_one_chunk() {
    // A single network chunk carrying several complete `data:` lines exercises
    // the batched multi-line drain: every line is parsed in order and the buffer
    // is consumed exactly once. Each line contributes one content fragment.
    let mut chunk = Vec::new();
    for frag in ["a", "b", "c", "d", "e"] {
        chunk.extend_from_slice(
            format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{frag}\"}}}}]}}\n\n")
                .as_bytes(),
        );
    }
    let raw: Vec<Vec<u8>> = vec![chunk, b"data: [DONE]\n\n".to_vec()];

    let items = collect_sse(raw).await;

    let text: String = items
        .iter()
        .filter_map(|item| match item {
            ModelStreamItem::MessageDelta(delta) => Some(delta.text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "abcde", "all five lines in one chunk parsed in order");

    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    assert_eq!(merged.finish().unwrap().text(), "abcde");
}

#[tokio::test]
async fn sse_stream_drains_final_line_without_trailing_newline() {
    // The provider ends the stream with a final `data:` event that has no
    // trailing newline and no `[DONE]` sentinel. The leftover buffer must be
    // drained at EOF so the last fragment is not dropped.
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"choices\":[{\"delta\":{\"content\":\"tail\"},\"finish_reason\":\"stop\"}]}"
            .to_vec(),
    ];

    let items = collect_sse(raw).await;

    assert!(matches!(items.last(), Some(ModelStreamItem::Completed(_))));
    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let response = merged.finish().unwrap();
    assert_eq!(response.text(), "tail");
}

#[tokio::test]
async fn sse_stream_rejects_eof_before_completion_signal() {
    let items = collect_sse(vec![
        b"data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n".to_vec(),
    ])
    .await;
    assert!(matches!(
        items.last(),
        Some(ModelStreamItem::ProviderFailed(error))
            if error.message.contains("before a completion signal")
    ));
}

#[tokio::test]
async fn sse_stream_surfaces_mid_stream_error_payload() {
    // The provider streams a text delta, then an `{"error": ...}` payload
    // instead of a chunk. It must surface as a terminal ProviderFailed rather
    // than be swallowed as an empty chunk.
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n".to_vec(),
        b"data: {\"error\":{\"message\":\"upstream exploded\",\"code\":\"server_error\"}}\n\n"
            .to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];

    let items = collect_sse(raw).await;

    let failed = items
        .iter()
        .find_map(|item| match item {
            ModelStreamItem::ProviderFailed(error) => Some(error),
            _ => None,
        })
        .expect("mid-stream error should emit ProviderFailed");
    assert_eq!(failed.code.as_deref(), Some("server_error"));
    assert!(failed.message.contains("upstream exploded"));
    // No terminal Completed is emitted after the failure.
    assert!(matches!(
        items.last(),
        Some(ModelStreamItem::ProviderFailed(_))
    ));

    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let err = merged
        .finish()
        .expect_err("stream error must reach accumulator");
    assert!(err.to_string().contains("upstream exploded"));
}

#[tokio::test]
async fn sse_stream_stops_after_terminal_error_in_same_chunk() {
    let raw = vec![b"data: {\"error\":{\"message\":\"boom\"}}\n\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"late\"}}]}\n\n".to_vec()];
    let items = collect_sse(raw).await;
    assert!(matches!(
        items.last(),
        Some(ModelStreamItem::ProviderFailed(_))
    ));
    assert!(!items.iter().any(|item| matches!(
        item,
        ModelStreamItem::MessageDelta(delta) if delta.text == "late"
    )));
}

#[tokio::test]
async fn sse_stream_rejects_malformed_json_event() {
    let items = collect_sse(vec![b"data: {\"choices\":[broken}\n\n".to_vec()]).await;
    assert!(matches!(
        items.last(),
        Some(ModelStreamItem::ProviderFailed(error))
            if error.message.contains("malformed SSE JSON")
    ));
}

#[tokio::test]
async fn sse_stream_consumes_only_choice_zero() {
    let raw = vec![
        b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"first\"}},{\"index\":1,\"delta\":{\"content\":\"second\"}}]}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];
    let items = collect_sse(raw).await;
    let mut accumulator = StreamAccumulator::new();
    for item in &items {
        accumulator.push(item);
    }
    assert_eq!(accumulator.finish().unwrap().text(), "first");
}

#[tokio::test]
async fn sse_stream_correlates_indexless_parallel_tool_calls_by_id() {
    // A compat backend that omits `index` entirely and interleaves two parallel
    // tool calls, correlating fragments only by `id`. Without id-based slotting
    // both would collapse onto slot 0; the streamed delta ids must also match the
    // final reconstructed call ids.
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call-a\",\"function\":{\"name\":\"alpha\",\"arguments\":\"{\\\"x\\\":\"}}]}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call-b\",\"function\":{\"name\":\"beta\",\"arguments\":\"{\\\"y\\\":\"}}]}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call-a\",\"function\":{\"arguments\":\"1}\"}}]}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call-b\",\"function\":{\"arguments\":\"2}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];

    let items = collect_sse(raw).await;

    // Every streamed tool-call delta id must be a real call id, never a slot-0
    // collapse.
    let delta_ids: Vec<String> = items
        .iter()
        .filter_map(|item| match item {
            ModelStreamItem::ToolCallDelta(delta) => Some(delta.call_id.clone()),
            _ => None,
        })
        .collect();
    assert!(delta_ids.contains(&"call-a".to_string()));
    assert!(delta_ids.contains(&"call-b".to_string()));

    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let response = merged.finish().unwrap();
    let calls = response.tool_calls();
    assert_eq!(
        calls.len(),
        2,
        "parallel calls must not collapse: {calls:?}"
    );
    assert_eq!(calls[0].id, "call-a");
    assert_eq!(calls[0].name, "alpha");
    assert_eq!(calls[0].arguments, json!({ "x": 1 }));
    assert_eq!(calls[1].id, "call-b");
    assert_eq!(calls[1].name, "beta");
    assert_eq!(calls[1].arguments, json!({ "y": 2 }));
}

#[tokio::test]
async fn sse_stream_index_zero_parallel_tool_calls_do_not_merge() {
    // Ollama's /v1 endpoint emitted parallel tool calls all carrying `index: 0`
    // (ollama/ollama#15457). Two distinct ids at the same index must open two
    // separate slots instead of silently merging into one. Interleaved
    // continuation fragments (still `index: 0`, carrying the id) must route back
    // to the correct already-open slot rather than the occupant of slot 0.
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-a\",\"function\":{\"name\":\"alpha\",\"arguments\":\"{\\\"x\\\":\"}}]}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-b\",\"function\":{\"name\":\"beta\",\"arguments\":\"{\\\"y\\\":\"}}]}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-a\",\"function\":{\"arguments\":\"1}\"}}]}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-b\",\"function\":{\"arguments\":\"2}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];

    let items = collect_sse(raw).await;
    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let response = merged.finish().unwrap();
    let calls = response.tool_calls();
    assert_eq!(
        calls.len(),
        2,
        "index-0 parallel calls must not merge: {calls:?}"
    );
    assert_eq!(calls[0].id, "call-a");
    assert_eq!(calls[0].name, "alpha");
    assert_eq!(calls[0].arguments, json!({ "x": 1 }));
    assert_eq!(calls[1].id, "call-b");
    assert_eq!(calls[1].name, "beta");
    assert_eq!(calls[1].arguments, json!({ "y": 2 }));
}

#[tokio::test]
async fn sse_stream_index_zero_id_less_continuations_follow_latest_call() {
    // Worst-case combination of two local-server defects: parallel calls all
    // reuse `index: 0` (ollama/ollama#15457) AND continuation fragments carry
    // no id (the standard OpenAI streaming shape). An id-less continuation
    // under a reused index must follow the call most recently opened at that
    // index — not the original occupant of slot 0.
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-a\",\"function\":{\"name\":\"alpha\",\"arguments\":\"{\\\"x\\\":1}\"}}]}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-b\",\"function\":{\"name\":\"beta\",\"arguments\":\"{\\\"y\\\":\"}}]}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"2}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];

    let items = collect_sse(raw).await;
    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let response = merged.finish().unwrap();
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 2, "expected two distinct calls: {calls:?}");
    assert_eq!(calls[0].id, "call-a");
    assert_eq!(calls[0].arguments, json!({ "x": 1 }));
    assert!(calls[0].invalid.is_none(), "call-a must stay valid");
    assert_eq!(calls[1].id, "call-b");
    assert_eq!(
        calls[1].arguments,
        json!({ "y": 2 }),
        "id-less continuation must land on call-b, the latest call at index 0"
    );
    assert!(calls[1].invalid.is_none(), "call-b must stay valid");
}

#[tokio::test]
async fn sse_stream_empty_name_continuation_never_overwrites_recorded_name() {
    // LM Studio (lmstudio-bug-tracker#649) can send a later tool-call fragment
    // whose `function.name` is an empty string. It must never clobber the name
    // already recorded from the call-opening fragment.
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-1\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":\"}}]}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"\",\"arguments\":\"1}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];

    let items = collect_sse(raw).await;
    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let response = merged.finish().unwrap();
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].name, "lookup",
        "an empty-name continuation must not overwrite the recorded name"
    );
    assert_eq!(calls[0].arguments, json!({ "q": 1 }));
}

#[tokio::test]
async fn sse_stream_indexless_fallback_ids_match_between_delta_and_final() {
    // No `index` and no `id` at all (arguments-only continuation on the same
    // slot). The synthetic fallback id streamed in the delta must equal the id on
    // the final reconstructed call.
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"name\":\"solo\",\"arguments\":\"{\\\"n\\\":\"}}]}}]}\n\n".to_vec(),
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\"7}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];

    let items = collect_sse(raw).await;

    let delta_id = items
        .iter()
        .find_map(|item| match item {
            ModelStreamItem::ToolCallDelta(delta) => Some(delta.call_id.clone()),
            _ => None,
        })
        .expect("a tool-call delta is emitted");

    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let response = merged.finish().unwrap();
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, delta_id, "delta id must match final call id");
    assert_eq!(calls[0].name, "solo");
    assert_eq!(calls[0].arguments, json!({ "n": 7 }));
}

#[test]
fn user_image_blocks_render_as_content_parts() {
    use crate::message::{ContentBlock, ImageRef, UserMessage};

    let request = ModelRequest::new(vec![Message::User(UserMessage {
        content: vec![
            ContentBlock::Text("What is in this image?".to_string()),
            ContentBlock::Image(ImageRef {
                url: "https://example.test/cat.png".to_string(),
                mime_type: Some("image/png".to_string()),
            }),
        ],
    })]);

    let value = serde_json::to_value(model().translate_request(&request).unwrap()).unwrap();
    let content = &value["messages"][0]["content"];

    // Content is an array of parts, not a dropped/plain string.
    assert!(content.is_array(), "expected content parts, got {content}");
    assert_eq!(content[0]["type"], json!("text"));
    assert_eq!(content[0]["text"], json!("What is in this image?"));
    assert_eq!(content[1]["type"], json!("image_url"));
    assert_eq!(
        content[1]["image_url"]["url"],
        json!("https://example.test/cat.png")
    );
}

#[test]
fn user_audio_blocks_render_as_input_audio_parts() {
    use crate::message::{ContentBlock, MediaRef, UserMessage};

    let request = ModelRequest::new(vec![Message::User(UserMessage {
        content: vec![
            ContentBlock::Text("transcribe this".to_string()),
            ContentBlock::Audio(MediaRef::base64("AAAA", "audio/wav")),
        ],
    })]);

    let value = serde_json::to_value(model().translate_request(&request).unwrap()).unwrap();
    let content = &value["messages"][0]["content"];
    assert!(content.is_array(), "expected content parts, got {content}");
    assert_eq!(content[1]["type"], json!("input_audio"));
    assert_eq!(content[1]["input_audio"]["data"], json!("AAAA"));
    assert_eq!(content[1]["input_audio"]["format"], json!("wav"));
}

#[test]
fn user_audio_block_by_url_fails_closed() {
    use crate::message::{ContentBlock, MediaRef, UserMessage};

    let request = ModelRequest::new(vec![Message::User(UserMessage {
        content: vec![ContentBlock::Audio(MediaRef::url(
            "https://example.test/a.wav",
        ))],
    })]);

    let error = model().translate_request(&request).unwrap_err();
    assert!(matches!(error, Error::Validation(_)));
}

#[test]
fn user_document_block_fails_closed() {
    use crate::message::{ContentBlock, MediaRef, UserMessage};

    let request = ModelRequest::new(vec![Message::User(UserMessage {
        content: vec![ContentBlock::Document(MediaRef::base64(
            "QQ==",
            "application/pdf",
        ))],
    })]);

    let error = model().translate_request(&request).unwrap_err();
    assert!(matches!(error, Error::Validation(_)));
}

#[test]
fn text_only_user_message_stays_a_plain_string() {
    // The common text-only case keeps its historical plain-string wire shape.
    let request = ModelRequest::new(vec![Message::user("hi")]);
    let value = serde_json::to_value(model().translate_request(&request).unwrap()).unwrap();
    assert_eq!(value["messages"][0]["content"], json!("hi"));
}

#[test]
fn provider_extension_block_fails_closed_instead_of_dropping() {
    use crate::message::{ContentBlock, UserMessage};

    let request = ModelRequest::new(vec![Message::User(UserMessage {
        content: vec![ContentBlock::ProviderExtension(json!({ "opaque": true }))],
    })]);

    let error = model().translate_request(&request).unwrap_err();
    assert!(matches!(error, Error::Validation(_)));
    assert!(error.to_string().contains("provider-extension"));
}

#[test]
fn routes_max_tokens_to_max_completion_tokens_for_o_series() {
    // o-series reasoning models reject `max_tokens` and require
    // `max_completion_tokens`.
    let request = ModelRequest::new(vec![Message::user("hi")]).with_max_tokens(128);
    let model = OpenAiModel::new("k").with_model("o3-mini");
    let value = serde_json::to_value(model.translate_request(&request).unwrap()).unwrap();

    assert!(value.get("max_tokens").is_none());
    assert_eq!(value["max_completion_tokens"], json!(128));
}

#[test]
fn oci_vendor_prefixed_reasoning_models_use_max_completion_tokens() {
    // OCI Generative AI names OpenAI models `openai.<id>`.
    assert!(is_reasoning_model("openai.gpt-5.5"));
    assert!(is_reasoning_model("OpenAI.o4-mini"));
    assert!(!is_reasoning_model("openai.gpt-4o"));
    assert!(!is_reasoning_model("openai.gpt-oss-120b"));
    let request = ModelRequest::new(vec![Message::user("hi")]).with_max_tokens(128);
    let model = OpenAiModel::new("k").with_model("openai.gpt-5.5");
    let value = serde_json::to_value(model.translate_request(&request).unwrap()).unwrap();
    assert!(value.get("max_tokens").is_none());
    assert_eq!(value["max_completion_tokens"], json!(128));
}

#[test]
fn keeps_max_tokens_for_classic_models() {
    let request = ModelRequest::new(vec![Message::user("hi")]).with_max_tokens(128);
    let value = serde_json::to_value(model().translate_request(&request).unwrap()).unwrap();

    assert_eq!(value["max_tokens"], json!(128));
    assert!(value.get("max_completion_tokens").is_none());
}

#[test]
fn request_timeout_prefers_explicit_override() {
    // An explicit per-request timeout wins for both unary and streaming calls.
    assert_eq!(
        request_timeout(Some(1_500), false),
        Some(Duration::from_millis(1_500))
    );
    assert_eq!(
        request_timeout(Some(1_500), true),
        Some(Duration::from_millis(1_500))
    );
}

#[test]
fn request_timeout_defaults_by_call_kind() {
    // Unary calls fall back to a sane overall default; streaming calls get no
    // overall cap so a long stream is not truncated.
    assert_eq!(
        request_timeout(None, false),
        Some(Duration::from_secs(DEFAULT_REQUEST_TIMEOUT_SECS))
    );
    assert_eq!(request_timeout(None, true), None);
}

#[test]
fn from_env_errors_when_api_key_missing() {
    let result = OpenAiModel::api_key_from_env("TINYINFERENCE_TEST_KEY_THAT_MUST_NOT_EXIST");
    assert!(matches!(result, Err(Error::Validation(_))));
}

#[test]
fn parses_model_listing_envelope() {
    // The `GET /models` shape shared by OpenAI and OpenAI-compatible providers.
    let body = json!({
        "object": "list",
        "data": [
            { "id": "gpt-4o", "object": "model", "created": 1715367049, "owned_by": "openai" },
            { "id": "llama3.1", "object": "model" }
        ]
    });
    let listing: ModelListWire = serde_json::from_value(body).unwrap();
    assert_eq!(listing.data.len(), 2);
    assert_eq!(listing.data[0].id, "gpt-4o");
    assert_eq!(listing.data[0].created, Some(1715367049));
    assert_eq!(listing.data[0].owned_by.as_deref(), Some("openai"));
    // Providers that omit optional fields still parse (id only).
    assert_eq!(listing.data[1].id, "llama3.1");
    assert_eq!(listing.data[1].created, None);
    assert_eq!(listing.data[1].owned_by, None);
}

// ── Auth styles ───────────────────────────────────────────────────────

#[test]
fn auth_headers_bearer_is_the_default() {
    // A freshly-constructed model authenticates with a bearer token.
    let headers = auth_headers(&AuthStyle::default(), "secret");
    assert_eq!(
        headers,
        vec![("Authorization".to_string(), "Bearer secret".to_string())]
    );
    assert_eq!(AuthStyle::default(), AuthStyle::Bearer);
}

#[test]
fn auth_headers_x_api_key_sends_bare_key_without_authorization() {
    let headers = auth_headers(&AuthStyle::XApiKey, "secret");
    assert_eq!(
        headers,
        vec![("x-api-key".to_string(), "secret".to_string())]
    );
    // No bearer `Authorization` header for this style.
    assert!(!headers.iter().any(|(name, _)| name == "Authorization"));
}

#[test]
fn auth_headers_anthropic_pairs_key_with_version() {
    let headers = auth_headers(&AuthStyle::Anthropic, "secret");
    assert_eq!(
        headers,
        vec![
            ("x-api-key".to_string(), "secret".to_string()),
            ("anthropic-version".to_string(), "2023-06-01".to_string()),
        ]
    );
}

#[test]
fn auth_headers_custom_uses_the_named_header() {
    let headers = auth_headers(&AuthStyle::Custom("api-key".to_string()), "secret");
    assert_eq!(headers, vec![("api-key".to_string(), "secret".to_string())]);
}

#[test]
fn auth_headers_none_sends_nothing() {
    assert!(auth_headers(&AuthStyle::None, "secret").is_empty());
}

#[test]
fn with_auth_style_and_with_header_build_without_panicking() {
    // The builders compose; a non-bearer style + a static attribution header is a
    // valid model (the field mapping is covered by `auth_headers_*` above).
    let _model = OpenAiModel::new("secret")
        .with_base_url("https://example.test/v1")
        .with_model("some-model")
        .with_auth_style(AuthStyle::XApiKey)
        .with_header("HTTP-Referer", "https://openhuman.example")
        .with_header("X-Title", "OpenHuman");
}

#[test]
fn debug_redacts_credentials_and_header_values() {
    let model = OpenAiModel::new("primary-secret")
        .with_header("Authorization", "secondary-secret")
        .with_header("X-Title", "public-but-still-redacted");
    let output = format!("{model:?}");
    assert!(output.contains("Authorization"));
    assert!(output.contains("X-Title"));
    assert!(!output.contains("primary-secret"));
    assert!(!output.contains("secondary-secret"));
    assert!(!output.contains("public-but-still-redacted"));
}
#[test]
fn derive_profile_populates_known_context_windows() {
    // A recognized id gets its context window from the shared provider-neutral
    // hint table, so context-window-aware compaction has a real window to gate
    // on instead of falling back to a fixed threshold.
    assert_eq!(
        super::transport::derive_profile("openai", "gpt-4o-mini").max_input_tokens,
        Some(128_000)
    );
    assert_eq!(
        super::transport::derive_profile("openai", "gpt-4.1").max_input_tokens,
        Some(1_047_576)
    );
    // An unrecognized id stays `None` rather than guessing a window.
    assert_eq!(
        super::transport::derive_profile("openai", "totally-unknown-model").max_input_tokens,
        None
    );
}

#[test]
fn derive_profile_flags_deepseek_ids_as_hoisting_system_messages() {
    // DeepSeek's chat template moves every system message to the front of the
    // prompt, so new mid-turn system text rewrites the cached prefix (#6962).
    for id in [
        "deepseek-chat",
        "deepseek-reasoner",
        "deepseek/deepseek-v4.1-flash",
        "DeepSeek-V3",
    ] {
        assert!(
            super::transport::derive_profile("openrouter", id).hoists_system_messages,
            "{id} should hoist system messages"
        );
    }
    for id in ["gpt-4o-mini", "qwen/qwen3-coder", "z-ai/glm-5.3-flash"] {
        assert!(
            !super::transport::derive_profile("openrouter", id).hoists_system_messages,
            "{id} should not hoist system messages"
        );
    }
}

#[test]
fn derive_profile_flags_claude_ids_as_hoisting_system_messages() {
    // A relay serving Claude over Chat Completions folds every system message
    // into Anthropic's one top-level `system`, so a mid-turn note rewrites the
    // cached prefix just as DeepSeek's template does.
    for id in [
        "anthropic/claude-haiku-4.5",
        "openrouter/anthropic/claude-haiku-4.5",
        "claude-sonnet-4-6",
        "Anthropic/Claude-Opus-4.1",
    ] {
        assert!(
            super::transport::derive_profile("openrouter", id).hoists_system_messages,
            "{id} should hoist system messages"
        );
    }
}

#[test]
fn responses_profile_advertises_system_hoisting_after_builder_overrides() {
    let model = OpenAiModel::new("k")
        .with_responses_api_primary()
        .with_model("gpt-4.1-mini")
        .with_provider("openai");
    assert!(profile_of(&model).hoists_system_messages);
}

// ── Temperature suppression / override ────────────────────────────────

#[test]
fn glob_match_handles_prefix_suffix_infix_and_exact() {
    use crate::model::model_id_glob_match;
    assert!(model_id_glob_match("o1*", "o1-mini"));
    assert!(model_id_glob_match("o3*", "o3"));
    assert!(model_id_glob_match("gpt-5*", "GPT-5-Turbo")); // case-insensitive
    assert!(model_id_glob_match("*turbo", "gpt-4-turbo"));
    assert!(model_id_glob_match("*mid*", "a-middle-b"));
    assert!(model_id_glob_match("gpt-4o", "gpt-4o")); // no wildcard → exact
    assert!(!model_id_glob_match("o1*", "gpt-4o"));
    assert!(!model_id_glob_match("gpt-4o", "gpt-4o-mini")); // exact, not prefix
    assert!(!model_id_glob_match("*turbo", "turbo-x"));
}

#[test]
fn effective_temperature_omits_for_unsupported_models() {
    let unsupported = vec!["o1*".to_string(), "gpt-5*".to_string()];
    // Matching model → temperature omitted regardless of request/override.
    assert_eq!(
        effective_temperature("o1-mini", Some(0.7), Some(0.2), &unsupported),
        None
    );
    // Non-matching model → request temperature passes through.
    assert_eq!(
        effective_temperature("gpt-4o", Some(0.7), None, &unsupported),
        Some(0.7)
    );
}

#[test]
fn effective_temperature_override_wins_over_request() {
    // Override applies when the model supports temperature.
    assert_eq!(
        effective_temperature("gpt-4o", Some(0.7), Some(0.2), &[]),
        Some(0.2)
    );
    // No override, no request → None.
    assert_eq!(effective_temperature("gpt-4o", None, None, &[]), None);
}

#[test]
fn temperature_builders_compose() {
    let _model = OpenAiModel::new("k")
        .with_model("o1-mini")
        .with_temperature_unsupported_models(["o1*", "o3*"])
        .with_temperature_override(Some(0.0));
}

// ── single_system_message ─────────────────────────────────────────────

#[test]
fn single_system_joins_leading_and_mid_transcript_system_messages() {
    let merged = single_system_message(&[
        Message::system("Stable."),
        Message::system("Volatile."),
        Message::user("Hi"),
        Message::assistant("Hello"),
        Message::system("Tool patch."),
        Message::user("Bye"),
    ]);
    assert_eq!(merged.len(), 4);
    assert!(matches!(merged[0], Message::System(_)));
    assert_eq!(merged[0].text(), "Stable.\n\nVolatile.\n\nTool patch.");
    assert_eq!(merged[1].text(), "Hi");
    assert!(matches!(merged[2], Message::Assistant(_)));
    assert_eq!(merged[3].text(), "Bye");
    let systems = merged
        .iter()
        .filter(|m| matches!(m, Message::System(_)))
        .count();
    assert_eq!(systems, 1);
}

#[test]
fn single_system_is_noop_for_one_leading_system_message() {
    let input = vec![Message::system("sys"), Message::user("hi")];
    assert_eq!(single_system_message(&input), input);
    let input = vec![Message::user("hi")];
    assert_eq!(single_system_message(&input), input);
}

#[test]
fn single_system_hoists_a_lone_late_system_message_and_drops_empty_ones() {
    let merged = single_system_message(&[
        Message::user("hi"),
        Message::system(""),
        Message::system("late"),
    ]);
    assert_eq!(merged.len(), 2);
    assert!(matches!(merged[0], Message::System(_)));
    assert_eq!(merged[0].text(), "late");
    assert_eq!(merged[1].text(), "hi");

    let merged = single_system_message(&[Message::user("hi"), Message::system("")]);
    assert_eq!(merged, vec![Message::user("hi")]);
}

#[test]
fn single_system_mode_clears_mid_conversation_and_survives_model_change() {
    let model = OpenAiModel::compatible_provider("lmstudio", "", "http://127.0.0.1:1234/v1", "a")
        .with_single_system_message()
        .with_model("b");
    assert!(!profile_of(&model).mid_conversation_system_messages);
    assert!(profile_of(&model).hoists_system_messages);
    let plain = OpenAiModel::compatible_provider("lmstudio", "", "http://127.0.0.1:1234/v1", "a");
    assert!(profile_of(&plain).mid_conversation_system_messages);
}

// ── merge_system_into_user ────────────────────────────────────────────

#[test]
fn merge_system_folds_into_first_user_and_drops_system_role() {
    let merged = merge_system_into_user(&[
        Message::system("You are terse."),
        Message::user("Hi"),
        Message::assistant("Hello"),
        Message::user("Bye"),
    ]);
    // System dropped; its text prefixes the FIRST user turn only.
    assert_eq!(merged.len(), 3);
    assert!(matches!(merged[0], Message::User(_)));
    assert_eq!(merged[0].text(), "You are terse.\n\nHi");
    assert!(matches!(merged[1], Message::Assistant(_)));
    assert_eq!(merged[2].text(), "Bye");
    assert!(!merged.iter().any(|m| matches!(m, Message::System(_))));
}

#[test]
fn merge_system_concatenates_multiple_system_messages() {
    let merged = merge_system_into_user(&[
        Message::system("Rule 1."),
        Message::system("Rule 2."),
        Message::user("Go"),
    ]);
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].text(), "Rule 1.\n\nRule 2.\n\nGo");
}

#[test]
fn merge_system_promotes_to_user_when_no_user_message() {
    let merged = merge_system_into_user(&[Message::system("Only system.")]);
    assert_eq!(merged.len(), 1);
    assert!(matches!(merged[0], Message::User(_)));
    assert_eq!(merged[0].text(), "Only system.");
}

#[test]
fn merge_system_preserves_user_image_blocks() {
    use crate::message::{ImageRef, UserMessage};
    let user_with_image = Message::User(UserMessage {
        content: vec![
            ContentBlock::Text("caption".to_string()),
            ContentBlock::Image(ImageRef {
                url: "https://example.test/x.png".to_string(),
                mime_type: None,
            }),
        ],
    });
    let merged = merge_system_into_user(&[Message::system("sys"), user_with_image]);
    assert_eq!(merged.len(), 1);
    if let Message::User(u) = &merged[0] {
        assert_eq!(u.content.len(), 2); // text (merged) + image preserved
        assert!(matches!(u.content[0], ContentBlock::Text(ref t) if t == "sys\n\ncaption"));
        assert!(matches!(u.content[1], ContentBlock::Image(_)));
    } else {
        panic!("expected a user message");
    }
}

#[test]
fn folded_system_messages_keep_their_json_blocks_as_sent_unfolded() {
    // A system message's JSON block is serialized on the pass-through path;
    // hoisting or merging it into the user turn must not drop it, and its
    // blocks join exactly as the pass-through path joins them.
    use crate::message::SystemMessage;
    let structured = Message::System(SystemMessage {
        content: vec![
            ContentBlock::Text("Context: ".to_string()),
            ContentBlock::Json(serde_json::json!({"tenant": "acme"})),
        ],
        ..Default::default()
    });
    let sent_as_is = r#"Context: {"tenant":"acme"}"#;

    let hoisted = single_system_message(&[Message::user("hi"), structured.clone()]);
    assert_eq!(hoisted[0].text(), sent_as_is);

    let merged = merge_system_into_user(&[structured, Message::user("hi")]);
    assert_eq!(merged[0].text(), format!("{sent_as_is}\n\nhi"));
}

#[test]
fn merge_system_is_noop_without_system_messages() {
    let input = vec![Message::user("just user")];
    assert_eq!(merge_system_into_user(&input), input);
}

/// Builds an OpenAI-shaped non-streaming response body carrying a single tool
/// call whose `function.arguments` string is `raw` (verbatim, including any
/// corruption). Used to exercise `parse_tool_arguments` recovery/fail-fast.
fn tool_call_body(raw: &str) -> serde_json::Value {
    json!({
        "id": "chatcmpl-toolargs",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": { "name": "composio_execute", "arguments": raw }
                        }
                    ]
                },
                "finish_reason": "tool_calls"
            }
        ]
    })
}

#[test]
fn recovers_tool_args_with_leaked_trailing_template_marker() {
    // Regression (openhuman#4766): an OpenAI-compatible gateway leaked a
    // model's trailing `<tool_call|>` chat-template delimiter into
    // `function.arguments`. The JSON is otherwise valid, so stripping the
    // marker must recover the call instead of failing the turn.
    let response = parse_response(tool_call_body(
        r#"{"tool":"GMAIL_CREATE_EMAIL_DRAFT","x":1}<tool_call|>"#,
    ))
    .expect("leaked marker must be recovered");
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].arguments,
        json!({ "tool": "GMAIL_CREATE_EMAIL_DRAFT", "x": 1 })
    );
}

#[test]
fn recovers_tool_args_wrapped_in_tool_call_tags() {
    // Some templates wrap the whole call in `<tool_call>…</tool_call>`; both
    // delimiters must be stripped before parsing.
    let response = parse_response(tool_call_body(r#"<tool_call>{"q":"hi"}</tool_call>"#))
        .expect("wrapped args must be recovered");
    assert_eq!(response.tool_calls()[0].arguments, json!({ "q": "hi" }));
}

#[test]
fn recovers_first_call_when_fragments_are_concatenated() {
    // A leaked delimiter can also sit *between* two concatenated argument
    // objects (e.g. an accumulator over-merge). After stripping the marker the
    // string is `{...}{...}`; recovery keeps the first complete object.
    let response = parse_response(tool_call_body(
        r#"{"tool":"gmail"}<tool_call|>{"tool":"other"}"#,
    ))
    .expect("leading call must be recovered");
    assert_eq!(
        response.tool_calls()[0].arguments,
        json!({ "tool": "gmail" })
    );
}

#[test]
fn marks_genuinely_malformed_tool_args_invalid_instead_of_hanging() {
    // The exact corruption seen in the wild carries a stray `]` *inside* the
    // JSON — not just a leaked delimiter — so it cannot be safely repaired.
    // Rather than fail the call (or hang on a never-resolving one), it is
    // surfaced as an `invalid` ToolCall the agent loop can bounce back to the
    // model with a clear error.
    let response = parse_response(tool_call_body(
        r#"{"arguments":{"body":"hi"]}}<tool_call|>"#,
    ))
    .expect("unrepairable args must resolve as an invalid call, not fail");
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 1);
    let reason = calls[0].invalid.as_deref().expect("call marked invalid");
    assert!(reason.contains("call-1"), "{reason}");
    assert!(reason.contains("raw arguments"), "{reason}");
}

#[test]
fn valid_tool_args_containing_marker_substring_are_left_intact() {
    // A legitimate arguments object whose *string value* contains the marker
    // text parses cleanly on the first attempt, so the repair path never runs
    // and the value is preserved verbatim.
    let response =
        parse_response(tool_call_body(r#"{"body":"use <tool_call|> literally"}"#)).unwrap();
    assert_eq!(
        response.tool_calls()[0].arguments,
        json!({ "body": "use <tool_call|> literally" })
    );
}

#[tokio::test]
async fn sse_stream_recovers_tool_args_with_leaked_template_marker() {
    // The streaming reduce (`OpenAiStreamAcc::into_response`) shares
    // `parse_tool_arguments`, so a leaked trailing marker across the terminal
    // must reconstruct a usable call instead of finishing as a model error
    // (which is what orphaned the parent's join/reduce in openhuman#4766).
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-x\",\"function\":{\"name\":\"composio_execute\",\"arguments\":\"{\\\"q\\\":1}<tool_call|>\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];

    let items = collect_sse(raw).await;
    let mut merged = StreamAccumulator::new();
    for item in &items {
        merged.push(item);
    }
    let response = merged
        .finish()
        .expect("stream must not fail on a recoverable marker");
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "composio_execute");
    assert_eq!(calls[0].arguments, json!({ "q": 1 }));
}
#[test]
fn prompt_guided_streaming_emits_the_scrubbers_flushed_suffix_before_completed() {
    // Regression for a dropped-stream-output bug: the terminal `Completed`
    // item used to discard `TextScrubber::flush()`'s return value outright,
    // so a narrative suffix withheld pending marker disambiguation (here, a
    // trailing `<tool_` that never resolves into a full `<tool_call>`) never
    // reached a streaming consumer, even though the terminal response's own
    // text still carried it.
    let tools = vec![ToolSchema::new("x", "x", json!({"type": "object"}))];
    let mut scrubber = crate::prompt_tools::TextScrubber::new(&tools);

    let delta_items = transport::scrub_prompt_guided_item(
        ModelStreamItem::MessageDelta(crate::message::MessageDelta::text("before <tool_")),
        &mut scrubber,
        &tools,
    );
    assert_eq!(delta_items.len(), 1);
    match &delta_items[0] {
        ModelStreamItem::MessageDelta(delta) => assert_eq!(delta.text, "before "),
        other => panic!("expected a MessageDelta, got {other:?}"),
    }

    let response = crate::model::ModelResponse::assistant("before <tool_");
    let completed_items = transport::scrub_prompt_guided_item(
        ModelStreamItem::Completed(response),
        &mut scrubber,
        &tools,
    );
    assert_eq!(completed_items.len(), 2);
    match &completed_items[0] {
        ModelStreamItem::MessageDelta(delta) => assert_eq!(delta.text, "<tool_"),
        other => panic!("expected the flushed suffix as a MessageDelta, got {other:?}"),
    }
    assert!(matches!(completed_items[1], ModelStreamItem::Completed(_)));
}

#[test]
fn prompt_guided_streaming_completed_without_buffered_text_emits_one_item() {
    // The common case: nothing was withheld, so `Completed` must not gain a
    // spurious empty `MessageDelta` ahead of it.
    let tools = vec![ToolSchema::new("x", "x", json!({"type": "object"}))];
    let mut scrubber = crate::prompt_tools::TextScrubber::new(&tools);

    let delta_items = transport::scrub_prompt_guided_item(
        ModelStreamItem::MessageDelta(crate::message::MessageDelta::text("plain text")),
        &mut scrubber,
        &tools,
    );
    assert_eq!(delta_items.len(), 1);

    let response = crate::model::ModelResponse::assistant("plain text");
    let completed_items = transport::scrub_prompt_guided_item(
        ModelStreamItem::Completed(response),
        &mut scrubber,
        &tools,
    );
    assert_eq!(completed_items.len(), 1);
    assert!(matches!(completed_items[0], ModelStreamItem::Completed(_)));
}

// `ChatModel::profile` is generic over `State`; pin `State = ()` so the concrete
// `OpenAiModel` handle disambiguates without a turbofish at every call site.
fn profile_of(model: &OpenAiModel) -> &crate::model::ModelProfile {
    ChatModel::<()>::profile(model).expect("openai models expose a profile")
}

#[test]
fn with_native_tool_calling_false_clears_tool_profile_flags() {
    let model = OpenAiModel::new("k")
        .with_model("qwen2.5")
        .with_native_tool_calling(false);
    let profile = profile_of(&model);
    assert!(!profile.tool_calling);
    assert!(!profile.parallel_tool_calls);
    assert!(!profile.streaming_tool_chunks);

    // Re-enabling restores native tool calling on the profile.
    let re = OpenAiModel::new("k")
        .with_model("qwen2.5")
        .with_native_tool_calling(false)
        .with_native_tool_calling(true);
    assert!(profile_of(&re).tool_calling);
}

#[test]
fn prompt_guided_tools_honor_tool_choice_policy() {
    let model = OpenAiModel::new("k").with_native_tool_calling(false);
    let tools = vec![
        ToolSchema::new("first", "first", json!({"type": "object"})),
        ToolSchema::new("second", "second", json!({"type": "object"})),
    ];

    let none = ModelRequest::new(vec![Message::user("go")])
        .with_tools(tools.clone())
        .with_tool_choice(ToolChoice::None);
    let none = serde_json::to_value(model.translate_request(&none).unwrap()).unwrap();
    assert!(!none.to_string().contains("Tool Use Protocol"));

    let named = ModelRequest::new(vec![Message::user("go")])
        .with_tools(tools)
        .with_tool_choice(ToolChoice::Tool("second".into()));
    let named = serde_json::to_value(model.translate_request(&named).unwrap()).unwrap();
    let prompt = named["messages"][0]["content"].as_str().unwrap();
    assert!(prompt.contains("must call the `second` tool"));
    assert!(prompt.contains("**second**"));
    assert!(!prompt.contains("**first**"));
}

#[test]
fn responses_request_preserves_continuation_format_and_provider_options() {
    let model = model().with_default_provider_options(json!({
        "reasoning": {"effort": "medium"},
        "store": true
    }));
    let request = ModelRequest::new(vec![Message::user("continue")])
        .with_continuation_id("resp_previous")
        .with_response_format(ResponseFormat::json_schema(
            "answer",
            json!({"type": "object"}),
        ))
        .with_provider_options(json!({
            "reasoning": {"effort": "high"},
            "metadata": {"source": "test"}
        }));
    let body = serde_json::to_value(model.translate_responses_request(&request).unwrap()).unwrap();
    assert_eq!(body["previous_response_id"], "resp_previous");
    assert_eq!(body["text"]["format"]["type"], "json_schema");
    assert_eq!(body["reasoning"]["effort"], "high");
    assert_eq!(body["metadata"]["source"], "test");
    assert!(body.get("store").is_some(), "owned store field is retained");
    assert_eq!(body["stream"], true);
}

#[tokio::test]
async fn transport_failures_preserve_provider_details() {
    let model = OpenAiModel::compatible("key", "http://127.0.0.1:1", "model");
    let error = model
        .invoke(&(), ModelRequest::new(vec![Message::user("hello")]))
        .await
        .unwrap_err();
    match error {
        Error::Provider(error) => {
            assert_eq!(error.provider, "openai");
            assert_eq!(error.model.as_deref(), Some("model"));
            assert!(error.retryable);
        }
        other => panic!("expected structured provider error, got {other:?}"),
    }
}

#[test]
fn with_vision_toggles_image_in_modality() {
    let off = OpenAiModel::new("k")
        .with_model("qwen2.5")
        .with_vision(false);
    assert!(!profile_of(&off).modalities.image_in);

    let on = OpenAiModel::new("k")
        .with_model("gpt-4.1-mini")
        .with_vision(true);
    assert!(profile_of(&on).modalities.image_in);
}

#[test]
fn default_provider_options_are_baked_onto_every_request() {
    let model = OpenAiModel::ollama()
        .with_model("qwen2.5")
        .with_default_provider_options(json!({ "options": { "num_ctx": 8192 } }));

    // A request with no provider_options still carries the baked options.
    let request = ModelRequest::new(vec![Message::user("hi")]);
    let value = serde_json::to_value(model.translate_request(&request).unwrap()).unwrap();
    assert_eq!(value["options"]["num_ctx"], json!(8192));
}

#[test]
fn request_provider_options_win_over_baked_defaults() {
    let model = OpenAiModel::ollama()
        .with_model("qwen2.5")
        .with_default_provider_options(
            json!({ "options": { "num_ctx": 8192 }, "keep_alive": "5m" }),
        );

    // The per-call `options` key overrides the baked one; unrelated baked keys
    // (`keep_alive`) still flow through.
    let request = ModelRequest::new(vec![Message::user("hi")])
        .with_provider_options(json!({ "options": { "num_ctx": 2048 } }));
    let value = serde_json::to_value(model.translate_request(&request).unwrap()).unwrap();
    assert_eq!(value["options"]["num_ctx"], json!(2048));
    assert_eq!(value["keep_alive"], json!("5m"));
}

#[test]
fn merge_provider_options_prefers_overrides_and_handles_nulls() {
    let defaults = json!({ "a": 1, "b": 2 });
    let overrides = json!({ "b": 20, "c": 30 });
    assert_eq!(
        merge_provider_options(&defaults, &overrides),
        json!({ "a": 1, "b": 20, "c": 30 })
    );
    assert_eq!(
        merge_provider_options(&serde_json::Value::Null, &overrides),
        overrides
    );
    assert_eq!(
        merge_provider_options(&defaults, &serde_json::Value::Null),
        defaults
    );
    assert_eq!(
        merge_provider_options(&serde_json::Value::Null, &serde_json::Value::Null),
        serde_json::Value::Null
    );
    // A non-null, non-object override is passed through untouched (not merged), so
    // downstream validation still rejects it rather than the merge hiding it.
    assert_eq!(
        merge_provider_options(&defaults, &json!(["top_k", 40])),
        json!(["top_k", 40])
    );
}

// ---------------------------------------------------------------------------
// Local-server request-shape degradation (named tool_choice, json_object)
// ---------------------------------------------------------------------------

#[test]
fn degrades_named_tool_choice_to_required_and_filters_tools() {
    // The endpoint rejects the object form: send `"required"` and drop every
    // tool except the named one so the model has no other tool to pick.
    let model = OpenAiModel::new("k")
        .with_model("m")
        .with_named_tool_choice(false);
    let request = ModelRequest::new(vec![Message::user("hi")])
        .with_tools(vec![
            ToolSchema::new("get_weather", "w", json!({})),
            ToolSchema::new("get_time", "t", json!({})),
        ])
        .with_tool_choice(ToolChoice::Tool("get_weather".to_string()));

    let value = serde_json::to_value(model.translate_request(&request).unwrap()).unwrap();

    assert_eq!(value["tool_choice"], json!("required"));
    let tools = value["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["function"]["name"], json!("get_weather"));
}

#[test]
fn degraded_named_tool_choice_keeps_tools_when_named_tool_absent() {
    // Named tool not in the list: leave `tools` intact but still send "required".
    let model = OpenAiModel::new("k")
        .with_model("m")
        .with_named_tool_choice(false);
    let request = ModelRequest::new(vec![Message::user("hi")])
        .with_tools(vec![ToolSchema::new("get_time", "t", json!({}))])
        .with_tool_choice(ToolChoice::Tool("missing".to_string()));

    let value = serde_json::to_value(model.translate_request(&request).unwrap()).unwrap();

    assert_eq!(value["tool_choice"], json!("required"));
    let tools = value["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["function"]["name"], json!("get_time"));
}

#[test]
fn degrades_json_object_to_permissive_json_schema() {
    let model = OpenAiModel::new("k")
        .with_model("m")
        .with_json_object_format(false);
    let request = ModelRequest::new(vec![Message::user("hi")])
        .with_response_format(ResponseFormat::JsonObject);

    let value = serde_json::to_value(model.translate_request(&request).unwrap()).unwrap();

    assert_eq!(
        value["response_format"],
        json!({
            "type": "json_schema",
            "json_schema": {
                "name": "json_object",
                "schema": { "type": "object" },
                "strict": false,
            }
        })
    );
}

#[test]
fn baseline_knobs_default_to_supported_wire_shapes() {
    // Default knobs preserve the hosted-OpenAI object/json_object wire shapes, so
    // an accidental default flip would fail here.
    let model = model();
    assert_eq!(model.baseline_degrade(), Degrade::default());

    let request = ModelRequest::new(vec![Message::user("hi")])
        .with_tools(vec![ToolSchema::new("t", "d", json!({}))])
        .with_tool_choice(ToolChoice::Tool("t".to_string()))
        .with_response_format(ResponseFormat::JsonObject);
    let value = serde_json::to_value(model.translate_request(&request).unwrap()).unwrap();

    assert_eq!(
        value["tool_choice"],
        json!({ "type": "function", "function": { "name": "t" } })
    );
    assert_eq!(value["response_format"], json!({ "type": "json_object" }));
}

#[test]
fn degrade_for_400_targets_only_the_shape_the_request_used() {
    let named = ModelRequest::new(vec![Message::user("hi")])
        .with_tools(vec![ToolSchema::new("t", "d", json!({}))])
        .with_tool_choice(ToolChoice::Tool("t".to_string()));
    assert_eq!(
        degrade_for_400(
            "Invalid tool_choice type: 'object'. Supported string values: none, auto, required",
            &named,
            Degrade::default(),
        ),
        Some(Degrade {
            named_tool_choice: true,
            json_object: false,
            ..Degrade::default()
        })
    );

    let json = ModelRequest::new(vec![Message::user("hi")])
        .with_response_format(ResponseFormat::JsonObject);
    assert_eq!(
        degrade_for_400(
            "'response_format.type' must be 'json_schema' or 'text'",
            &json,
            Degrade::default(),
        ),
        Some(Degrade {
            named_tool_choice: false,
            json_object: true,
            ..Degrade::default()
        })
    );
}

#[test]
fn degrade_for_400_ignores_unrelated_or_already_degraded_failures() {
    let named = ModelRequest::new(vec![Message::user("hi")])
        .with_tools(vec![ToolSchema::new("t", "d", json!({}))])
        .with_tool_choice(ToolChoice::Tool("t".to_string()));

    // A tool_choice message but the request used `Required` (not a named tool):
    // there is nothing to degrade, so no retry.
    let required = ModelRequest::new(vec![Message::user("hi")])
        .with_tools(vec![ToolSchema::new("t", "d", json!({}))])
        .with_tool_choice(ToolChoice::Required);
    assert_eq!(
        degrade_for_400("Invalid tool_choice type", &required, Degrade::default()),
        None
    );

    // An unrelated 400 never triggers a degraded retry.
    assert_eq!(
        degrade_for_400("context length exceeded", &named, Degrade::default()),
        None
    );

    // Already degraded on the first attempt -> no repeat (prevents a retry loop).
    assert_eq!(
        degrade_for_400(
            "Invalid tool_choice type",
            &named,
            Degrade {
                named_tool_choice: true,
                json_object: false,
                ..Degrade::default()
            },
        ),
        None
    );
}

#[test]
fn degrade_for_400_unions_with_existing_baseline_degrade() {
    // A json_object 400 while the named-tool-choice degrade is already baked on
    // keeps that baseline flag set for the retry.
    let json = ModelRequest::new(vec![Message::user("hi")])
        .with_response_format(ResponseFormat::JsonObject);
    assert_eq!(
        degrade_for_400(
            "response_format must be json_schema",
            &json,
            Degrade {
                named_tool_choice: true,
                json_object: false,
                ..Degrade::default()
            },
        ),
        Some(Degrade {
            named_tool_choice: true,
            json_object: true,
            ..Degrade::default()
        })
    );
}

/// The Codex OAuth backend ends a streamed Responses call with a
/// `response.completed` whose `output` array is **empty** and delivers the actual
/// content in earlier `response.output_item.done` events. Reading the terminal
/// event alone therefore yields a well-formed response with no text — which is
/// exactly what surfaced to users as "The model returned an empty response".
#[test]
fn responses_sse_fold_grafts_streamed_output_items_onto_the_completed_response() {
    let body = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"status\":\"in_progress\",\"output\":[]}}\n\n",
        "event: response.output_item.done\n",
        "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"hello\"}]}}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}\n\n",
    );

    let value = super::transport::responses_sse_final_value(body).expect("a final response");
    assert_eq!(
        value.get("status").and_then(|status| status.as_str()),
        Some("completed"),
        "the terminal event wins over the earlier in-progress one"
    );
    let response = super::responses::parse_responses_response(value);
    assert_eq!(response.text(), "hello");
}

/// A body that never reaches a terminal event is rejected rather than reported
/// as a successful completion.
#[test]
fn responses_sse_fold_rejects_a_missing_terminal_event() {
    let body = "data: {\"type\":\"response.created\",\"response\":{\"status\":\"in_progress\",\"output\":[]}}\n";
    assert!(super::transport::responses_sse_final_value(body).is_none());
}

#[test]
fn responses_sse_fold_keeps_incomplete_terminal_responses() {
    let body = "data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"content_filter\"},\"output\":[]}}\n";
    let value = super::transport::responses_sse_final_value(body).expect("a terminal response");
    let response = super::responses::parse_responses_response(value);
    assert_eq!(response.finish_reason.as_deref(), Some("content_filter"));
}

mod explicit_cache_control {
    use super::*;
    use crate::message::ContentBlock;
    use crate::model::{PromptSegment, SegmentRole};

    fn cacheable_request() -> ModelRequest {
        ModelRequest::new(vec![
            Message::system("stable rules"),
            Message::user("first"),
            Message::assistant("reply"),
            Message::user("second"),
        ])
        .with_cache_segments(vec![PromptSegment {
            id: "system".into(),
            role: SegmentRole::System,
            cacheable: true,
        }])
    }

    #[test]
    fn openrouter_marks_the_last_system_and_user_messages() {
        let model = OpenAiModel::openrouter("key").with_model("anthropic/claude-sonnet-4-6");
        let request = cacheable_request().with_provider_options(json!({
            "prompt_cache_key": "stable-prefix-v1",
        }));
        let body = model
            .translate_request_with(&request, Degrade::default())
            .unwrap();
        let json = serde_json::to_value(&body).unwrap();
        let messages = json["messages"].as_array().unwrap();
        assert_eq!(
            messages[0]["content"],
            json!([{ "type": "text", "text": "stable rules", "cache_control": { "type": "ephemeral" } }])
        );
        // The earlier user turn keeps its plain-string shape.
        assert_eq!(messages[1]["content"], "first");
        assert_eq!(
            messages[3]["content"][0]["cache_control"],
            json!({ "type": "ephemeral" })
        );
        assert_eq!(json.to_string().matches("cache_control").count(), 2);
        assert_eq!(json["prompt_cache_key"], "stable-prefix-v1");
    }

    #[test]
    fn fireworks_and_tinyhumans_forward_cache_key_without_openrouter_markers() {
        let request = cacheable_request().with_provider_options(json!({
            "prompt_cache_key": "stable-prefix-v1",
        }));

        for model in [
            OpenAiModel::fireworks("key"),
            OpenAiModel::tinyhumans("key", "openai/gpt-4.1-mini"),
        ] {
            let body = model
                .translate_request_with(&request, Degrade::default())
                .unwrap();
            let json = serde_json::to_value(&body).unwrap();
            assert_eq!(json["prompt_cache_key"], "stable-prefix-v1");
            assert!(
                !json.to_string().contains("cache_control"),
                "only OpenRouter may receive explicit cache-control markers"
            );
        }
    }

    #[test]
    fn hosted_openai_never_emits_cache_control() {
        let model = OpenAiModel::new("key");
        let body = model
            .translate_request_with(&cacheable_request(), Degrade::default())
            .unwrap();
        let json = serde_json::to_value(&body).unwrap();
        assert!(!json.to_string().contains("cache_control"));
        assert_eq!(json["messages"][0]["content"], "stable rules");
    }

    #[test]
    fn a_request_without_cacheable_segments_is_untouched_even_on_openrouter() {
        let model = OpenAiModel::openrouter("key");
        let request = ModelRequest::new(vec![Message::system("s"), Message::user("u")]);
        let body = model
            .translate_request_with(&request, Degrade::default())
            .unwrap();
        assert!(
            !serde_json::to_value(&body)
                .unwrap()
                .to_string()
                .contains("cache_control")
        );
    }

    #[test]
    fn multipart_user_content_marks_its_last_text_part() {
        let model = OpenAiModel::openrouter("key");
        let request = ModelRequest::new(vec![
            Message::system("s"),
            Message::User(crate::message::UserMessage {
                content: vec![
                    ContentBlock::Text("look".into()),
                    ContentBlock::Image(crate::message::ImageRef {
                        url: "https://example.com/a.png".into(),
                        mime_type: None,
                    }),
                ],
            }),
        ])
        .with_cache_segments(vec![PromptSegment {
            id: "system".into(),
            role: SegmentRole::System,
            cacheable: true,
        }]);
        let body = model
            .translate_request_with(&request, Degrade::default())
            .unwrap();
        let json = serde_json::to_value(&body).unwrap();
        assert_eq!(
            json["messages"][1]["content"][0]["cache_control"],
            json!({ "type": "ephemeral" })
        );
        assert!(
            json["messages"][1]["content"][1]
                .get("cache_control")
                .is_none()
        );
    }

    fn marker_count(model: &OpenAiModel, request: &ModelRequest) -> usize {
        let body = model
            .translate_request_with(request, Degrade::default())
            .unwrap();
        serde_json::to_value(&body)
            .unwrap()
            .to_string()
            .matches("cache_control")
            .count()
    }

    #[test]
    fn tinyhumans_marks_anthropic_models_only() {
        let anthropic = OpenAiModel::tinyhumans("k", "anthropic/claude-sonnet-4-6");
        assert_eq!(marker_count(&anthropic, &cacheable_request()), 2);
        let bare = OpenAiModel::tinyhumans("k", "claude-haiku-4-5");
        assert_eq!(marker_count(&bare, &cacheable_request()), 2);
        let deepseek = OpenAiModel::tinyhumans("k", "deepseek/deepseek-v4-flash");
        assert_eq!(marker_count(&deepseek, &cacheable_request()), 0);
    }

    #[test]
    fn tinyhumans_uses_the_per_request_model_override() {
        let model = OpenAiModel::tinyhumans("k", "deepseek/deepseek-v4-flash");
        let request = cacheable_request().with_model("anthropic/claude-sonnet-4-6");
        assert_eq!(marker_count(&model, &request), 2);
    }

    /// A tool loop: the last user turn is followed by assistant tool calls and
    /// tool results, so the newest content is never a user message.
    fn tool_loop_request() -> ModelRequest {
        let call = |id: &str| crate::tool::ToolCall::new(id, "lookup", json!({ "n": 1 }));
        let assistant = |id: &str| {
            Message::Assistant(crate::message::AssistantMessage {
                id: None,
                content: Vec::new(),
                tool_calls: vec![call(id)],
                usage: None,
                origin: None,
            })
        };
        ModelRequest::new(vec![
            Message::system("stable rules"),
            Message::user("check the ledger"),
            assistant("c1"),
            Message::tool("c1", "row 1 ok"),
            assistant("c2"),
            Message::tool("c2", "row 2 ok"),
        ])
        .with_cache_segments(vec![PromptSegment {
            id: "system".into(),
            role: SegmentRole::System,
            cacheable: true,
        }])
    }

    #[test]
    fn anthropic_tool_loops_carry_a_breakpoint_on_the_newest_message() {
        let model = OpenAiModel::openrouter("key").with_model("anthropic/claude-haiku-5.5");
        let body = model
            .translate_request_with(&tool_loop_request(), Degrade::default())
            .unwrap();
        let json = serde_json::to_value(&body).unwrap();
        let messages = json["messages"].as_array().unwrap();
        let marker = json!({ "type": "ephemeral" });
        // System, the last user turn, and the newest tool result: each call
        // then reads the previous call's whole prefix instead of rewriting it.
        assert_eq!(messages[0]["content"][0]["cache_control"], marker);
        assert_eq!(messages[1]["content"][0]["cache_control"], marker);
        assert_eq!(messages[5]["content"][0]["cache_control"], marker);
        assert_eq!(messages[3]["content"], "row 1 ok");
        assert_eq!(json.to_string().matches("cache_control").count(), 3);
    }

    #[test]
    fn non_anthropic_models_on_openrouter_keep_the_system_and_user_breakpoints() {
        // Gemini behind OpenRouter honours only the last breakpoint and ignores
        // one on a tool result, which would discard the system one as well.
        let model = OpenAiModel::openrouter("key").with_model("google/gemini-3.8-flash");
        let body = model
            .translate_request_with(&tool_loop_request(), Degrade::default())
            .unwrap();
        let json = serde_json::to_value(&body).unwrap();
        assert_eq!(json.to_string().matches("cache_control").count(), 2);
        assert_eq!(json["messages"][5]["content"], "row 2 ok");
    }

    #[test]
    fn the_tail_breakpoint_skips_a_trailing_message_without_text() {
        let model = OpenAiModel::openrouter("key").with_model("anthropic/claude-haiku-5.5");
        let mut request = tool_loop_request();
        request.messages.push(Message::assistant(""));
        let body = model
            .translate_request_with(&request, Degrade::default())
            .unwrap();
        let json = serde_json::to_value(&body).unwrap();
        assert_eq!(json.to_string().matches("cache_control").count(), 3);
        assert_eq!(
            json["messages"][5]["content"][0]["cache_control"],
            json!({ "type": "ephemeral" })
        );
    }

    #[test]
    fn tinyhumans_anthropic_without_a_declared_prefix_is_unmarked() {
        let model = OpenAiModel::tinyhumans("k", "anthropic/claude-sonnet-4-6");
        let request = ModelRequest::new(vec![Message::system("rules"), Message::user("hi")]);
        assert_eq!(marker_count(&model, &request), 0);
    }

    #[test]
    fn any_compatible_gateway_marks_anthropic_ids_but_never_other_models() {
        let gateway = |id: &str| {
            OpenAiModel::compatible_provider("custom", "k", "https://example.com/v1", id)
        };
        assert_eq!(
            marker_count(
                &gateway("anthropic/claude-sonnet-4-6"),
                &cacheable_request()
            ),
            2
        );
        assert_eq!(marker_count(&gateway("gpt-5"), &cacheable_request()), 0);
        assert_eq!(
            marker_count(
                &OpenAiModel::new("k").with_model("gpt-5"),
                &cacheable_request()
            ),
            0
        );
    }

    #[test]
    fn the_anthropic_compat_preset_never_marks() {
        let compat = OpenAiModel::anthropic("k");
        assert_eq!(marker_count(&compat, &cacheable_request()), 0);
    }

    #[test]
    fn anthropic_markers_can_be_opted_out_and_local_runtimes_never_get_them() {
        let model = OpenAiModel::compatible_provider(
            "custom",
            "k",
            "https://example.com/v1",
            "anthropic/claude-sonnet-4-6",
        )
        .with_anthropic_cache_control(false);
        assert_eq!(marker_count(&model, &cacheable_request()), 0);
        let local = OpenAiModel::ollama_at("http://127.0.0.1:11434", "claude-local").unwrap();
        assert_eq!(marker_count(&local, &cacheable_request()), 0);
    }

    #[test]
    fn anthropic_cache_control_is_opt_in_per_model_and_matches_routed_ids() {
        let relay = |id: &str| {
            OpenAiModel::compatible_provider("OpenHuman", "k", "https://example.com/v1", id)
        };
        assert_eq!(
            marker_count(
                &relay("openrouter/anthropic/claude-sonnet-4-6"),
                &cacheable_request()
            ),
            2
        );
        assert_eq!(marker_count(&relay("hint:coding"), &cacheable_request()), 0);
        assert_eq!(
            marker_count(&relay("openai/gpt-5"), &cacheable_request()),
            0
        );
        // "claudette" style vendor names must not match a path segment test.
        assert_eq!(
            marker_count(&relay("acme/anthropic-compatible-x"), &cacheable_request()),
            0
        );
    }

    #[test]
    fn from_spec_enables_explicit_breakpoints_for_openrouter_only() {
        let spec = |kind| ProviderSpec {
            kind,
            provider: "p".into(),
            base_url: "https://example.com/v1".into(),
            model: "m".into(),
            api_key_env: None,
            requires_api_key: true,
        };
        assert!(
            OpenAiModel::from_spec(spec(crate::providers::ProviderKind::OpenRouter), "k")
                .unwrap()
                .explicit_cache_control
        );
        assert!(
            !OpenAiModel::from_spec(spec(crate::providers::ProviderKind::Compatible), "k")
                .unwrap()
                .explicit_cache_control
        );
        assert!(
            !OpenAiModel::from_spec(spec(crate::providers::ProviderKind::Fireworks), "k")
                .unwrap()
                .explicit_cache_control
        );
        assert!(
            !OpenAiModel::from_spec(spec(crate::providers::ProviderKind::TinyHumans), "k")
                .unwrap()
                .explicit_cache_control
        );
    }

    #[test]
    fn deepseek_native_cache_hit_counter_is_read() {
        let usage = convert_usage(
            serde_json::from_value(json!({
                "prompt_tokens": 1000, "completion_tokens": 10, "total_tokens": 1010,
                "prompt_cache_hit_tokens": 960, "prompt_cache_miss_tokens": 40
            }))
            .unwrap(),
        );
        assert_eq!(usage.cache_read_tokens, 960);
        let both = convert_usage(
            serde_json::from_value(json!({
                "prompt_tokens": 1000, "completion_tokens": 10,
                "prompt_tokens_details": { "cached_tokens": 960 },
                "prompt_cache_hit_tokens": 960
            }))
            .unwrap(),
        );
        assert_eq!(both.cache_read_tokens, 960);
    }

    #[test]
    fn openrouter_cost_is_preserved_in_micro_dollars() {
        let usage = convert_usage(
            serde_json::from_value(json!({
                "prompt_tokens": 100, "completion_tokens": 20,
                "cost": 0.0000125
            }))
            .unwrap(),
        );
        assert_eq!(
            usage.charged_amount,
            Some(crate::usage::ChargedAmount::usd_micros(13))
        );
        assert_eq!(usage.charged_amount_nanos, Some(12_500));

        let tiny = convert_usage(serde_json::from_value(json!({"cost": 0.0000004})).unwrap());
        assert_eq!(tiny.charged_amount_nanos, Some(400));

        let unreported = convert_usage(
            serde_json::from_value(json!({"prompt_tokens": 1, "completion_tokens": 1})).unwrap(),
        );
        assert_eq!(unreported.charged_amount, None);

        let malformed = convert_usage(
            serde_json::from_value(json!({
                "prompt_tokens": 9,
                "completion_tokens": 2,
                "cost": {"unexpected": "object"}
            }))
            .unwrap(),
        );
        assert_eq!(malformed.input_tokens, 9);
        assert_eq!(malformed.output_tokens, 2);
        assert_eq!(malformed.charged_amount_nanos, None);
    }
}

#[test]
fn a_null_tool_calls_array_is_read_as_no_tool_calls() {
    // Mistral-family endpoints spell "the model did not call a tool" as an
    // explicit `null` rather than by omitting the key. `#[serde(default)]`
    // covers only the omission, so this body used to fail the whole decode
    // with `invalid type: null, expected a sequence` — a plain prose answer
    // surfacing as a transport fault.
    let body = json!({
        "id": "chatcmpl-null",
        "choices": [
            {
                "index": 0,
                "message": { "role": "assistant", "content": "Hi!", "tool_calls": null },
                "finish_reason": "stop"
            }
        ]
    });

    let response = parse_response(body).expect("a null tool_calls must not fail the call");
    assert_eq!(response.text(), "Hi!");
    assert!(response.tool_calls().is_empty());
}

#[test]
fn a_null_choices_array_is_read_as_no_choices() {
    // The same spelling, one level up. What matters is *which* error comes
    // back: "no choices" is a provider fact the caller can act on, where a
    // serde failure would name the transport for a body it read perfectly.
    let error = parse_response(json!({ "id": "chatcmpl-null", "choices": null }))
        .expect_err("an empty candidate list is still an error");
    assert!(
        matches!(error, crate::Error::Model(ref message) if message.contains("no choices")),
        "expected a model error naming the empty candidate list, got {error:?}"
    );
}

#[test]
fn a_null_tool_calls_delta_is_read_as_no_fragments() {
    // And on the streaming path, where the same providers repeat it on every
    // chunk.
    let chunk: ChatCompletionChunk = serde_json::from_value(json!({
        "id": "chatcmpl-null",
        "choices": [{ "index": 0, "delta": { "content": "Hi", "tool_calls": null } }]
    }))
    .expect("a null tool_calls must not fail the chunk");
    assert!(chunk.choices[0].delta.tool_calls.is_empty());
    assert_eq!(
        chunk.choices[0].delta.content,
        Some(ResponseContentWire::Text("Hi".into()))
    );
}

/// Unwraps a [`ModelStreamItem::BlockStart`], panicking with the actual item
/// on a mismatch (used by the block-derivation tests below).
fn expect_block_start(item: &ModelStreamItem) -> (usize, &BlockKind) {
    match item {
        ModelStreamItem::BlockStart { index, kind } => (*index, kind),
        other => panic!("expected BlockStart, got {other:?}"),
    }
}

/// Unwraps a [`ModelStreamItem::BlockDelta`], panicking with the actual item
/// on a mismatch.
fn expect_block_delta(item: &ModelStreamItem) -> (usize, &BlockDelta) {
    match item {
        ModelStreamItem::BlockDelta { index, delta } => (*index, delta),
        other => panic!("expected BlockDelta, got {other:?}"),
    }
}

/// Unwraps a [`ModelStreamItem::BlockEnd`], panicking with the actual item on
/// a mismatch.
fn expect_block_end(item: &ModelStreamItem) -> (usize, &ContentBlock) {
    match item {
        ModelStreamItem::BlockEnd { index, block } => (*index, block),
        other => panic!("expected BlockEnd, got {other:?}"),
    }
}

#[tokio::test]
async fn sse_stream_derives_block_boundaries_for_reasoning_text_and_tool_calls() {
    // Interleaved reasoning → text → two tool calls (the second split so a
    // block continues across chunks, matching how OpenAI streams parallel
    // calls), then `finish_reason`. Exercises the OpenAI chat-completions
    // block derivation: `BlockStart`/`BlockDelta`/`BlockEnd` should appear in
    // first-open order, sharing one dense index space across text, reasoning,
    // and every tool call — mirroring the Anthropic adapter's
    // `content_block_start`/`_delta`/`_stop` triplets.
    let raw: Vec<Vec<u8>> = vec![
        format!(
            "data: {}\n\n",
            json!({ "choices": [{ "delta": { "reasoning_content": "Let me think. " } }] })
        )
        .into_bytes(),
        format!(
            "data: {}\n\n",
            json!({ "choices": [{ "delta": { "content": "The answer is 42." } }] })
        )
        .into_bytes(),
        format!(
            "data: {}\n\n",
            json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": "call-1",
                            "function": { "name": "get_weather", "arguments": "{\"city\":" }
                        }]
                    }
                }]
            })
        )
        .into_bytes(),
        format!(
            "data: {}\n\n",
            json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "function": { "arguments": "\"NYC\"}" }
                        }]
                    }
                }]
            })
        )
        .into_bytes(),
        format!(
            "data: {}\n\n",
            json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 1,
                            "id": "call-2",
                            "function": { "name": "get_time", "arguments": "{\"tz\":\"UTC\"}" }
                        }]
                    },
                    "finish_reason": "tool_calls"
                }]
            })
        )
        .into_bytes(),
        b"data: [DONE]\n\n".to_vec(),
    ];

    let items = collect_sse(raw).await;

    let blocks: Vec<&ModelStreamItem> = items
        .iter()
        .filter(|item| {
            matches!(
                item,
                ModelStreamItem::BlockStart { .. }
                    | ModelStreamItem::BlockDelta { .. }
                    | ModelStreamItem::BlockEnd { .. }
            )
        })
        .collect();
    assert_eq!(blocks.len(), 13, "unexpected block sequence: {blocks:#?}");

    // Reasoning block (index 0): opens first, one delta, closes when the text
    // block takes over.
    let (index, kind) = expect_block_start(blocks[0]);
    assert_eq!(index, 0);
    assert_eq!(*kind, BlockKind::Thinking);
    let (index, delta) = expect_block_delta(blocks[1]);
    assert_eq!(index, 0);
    assert_eq!(*delta, BlockDelta::Thinking("Let me think. ".to_string()));
    let (index, block) = expect_block_end(blocks[2]);
    assert_eq!(index, 0);
    assert_eq!(
        *block,
        ContentBlock::Thinking {
            text: "Let me think. ".to_string(),
            signature: None,
        }
    );

    // Text block (index 1): opens, one delta, closes when the first tool
    // call's id/name arrives.
    let (index, kind) = expect_block_start(blocks[3]);
    assert_eq!(index, 1);
    assert_eq!(*kind, BlockKind::Text);
    let (index, delta) = expect_block_delta(blocks[4]);
    assert_eq!(index, 1);
    assert_eq!(*delta, BlockDelta::Text("The answer is 42.".to_string()));
    let (index, block) = expect_block_end(blocks[5]);
    assert_eq!(index, 1);
    assert_eq!(*block, ContentBlock::Text("The answer is 42.".to_string()));

    // First tool call (index 2): opens on the fragment carrying its id/name,
    // gets two argument deltas split across chunks, closes when the second
    // tool call's id/name arrives.
    let (index, kind) = expect_block_start(blocks[6]);
    assert_eq!(index, 2);
    assert_eq!(
        *kind,
        BlockKind::ToolCall {
            id: "call-1".to_string(),
            name: "get_weather".to_string(),
        }
    );
    let (index, delta) = expect_block_delta(blocks[7]);
    assert_eq!(index, 2);
    assert_eq!(*delta, BlockDelta::ToolArgs("{\"city\":".to_string()));
    let (index, delta) = expect_block_delta(blocks[8]);
    assert_eq!(index, 2);
    assert_eq!(*delta, BlockDelta::ToolArgs("\"NYC\"}".to_string()));
    let (index, block) = expect_block_end(blocks[9]);
    assert_eq!(index, 2);
    assert_eq!(
        *block,
        ContentBlock::Json(json!({
            "id": "call-1",
            "name": "get_weather",
            "arguments": { "city": "NYC" },
        }))
    );

    // Second tool call (index 3): opens, one argument delta, closes on
    // `finish_reason`.
    let (index, kind) = expect_block_start(blocks[10]);
    assert_eq!(index, 3);
    assert_eq!(
        *kind,
        BlockKind::ToolCall {
            id: "call-2".to_string(),
            name: "get_time".to_string(),
        }
    );
    let (index, delta) = expect_block_delta(blocks[11]);
    assert_eq!(index, 3);
    assert_eq!(*delta, BlockDelta::ToolArgs("{\"tz\":\"UTC\"}".to_string()));
    let (index, block) = expect_block_end(blocks[12]);
    assert_eq!(index, 3);
    assert_eq!(
        *block,
        ContentBlock::Json(json!({
            "id": "call-2",
            "name": "get_time",
            "arguments": { "tz": "UTC" },
        }))
    );

    // Reducing just the block items — the `BlockEnd` payloads, in index
    // order — reproduces the terminal `AssistantMessage`: the content blocks
    // in order, and the tool calls with their reassembled arguments.
    let mut reduced_content = Vec::new();
    let mut reduced_calls: Vec<(String, String, Value)> = Vec::new();
    for item in &blocks {
        if let ModelStreamItem::BlockEnd { block, .. } = item {
            match block {
                ContentBlock::Json(value) => {
                    reduced_calls.push((
                        value["id"].as_str().unwrap().to_string(),
                        value["name"].as_str().unwrap().to_string(),
                        value["arguments"].clone(),
                    ));
                }
                other => reduced_content.push(other.clone()),
            }
        }
    }

    let response = items
        .iter()
        .find_map(|item| match item {
            ModelStreamItem::Completed(response) => Some(response.clone()),
            _ => None,
        })
        .expect("stream must complete");

    assert_eq!(response.message.content, reduced_content);
    assert_eq!(response.message.tool_calls.len(), reduced_calls.len());
    for (call, (id, name, arguments)) in response.message.tool_calls.iter().zip(&reduced_calls) {
        assert_eq!(&call.id, id);
        assert_eq!(&call.name, name);
        assert_eq!(&call.arguments, arguments);
    }
}

#[tokio::test]
async fn sse_stream_mid_stream_error_preserves_partial_message() {
    // Text and a tool call arrive, then the provider streams a mid-stream
    // `{"error": ...}` payload instead of a completion.
    // `ProviderError::partial_message` must carry whatever had already
    // accumulated (mirrors the Anthropic adapter's contract) instead of
    // discarding it.
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"choices\":[{\"delta\":{\"content\":\"partial answer\"}}]}\n\n".to_vec(),
        format!(
            "data: {}\n\n",
            json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": "call-1",
                            "function": { "name": "lookup", "arguments": "{\"q\":1}" }
                        }]
                    }
                }]
            })
        )
        .into_bytes(),
        b"data: {\"error\":{\"message\":\"upstream exploded\"}}\n\n".to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];

    let items = collect_sse(raw).await;
    let failed = items
        .iter()
        .find_map(|item| match item {
            ModelStreamItem::ProviderFailed(error) => Some(error),
            _ => None,
        })
        .expect("mid-stream error should emit ProviderFailed");
    assert!(failed.message.contains("upstream exploded"));

    let partial = failed
        .partial_message
        .as_ref()
        .expect("partial content accumulated before the failure must not be discarded");
    assert_eq!(
        partial.content,
        vec![ContentBlock::Text("partial answer".to_string())]
    );
    assert_eq!(partial.tool_calls.len(), 1);
    assert_eq!(partial.tool_calls[0].id, "call-1");
    assert_eq!(partial.tool_calls[0].name, "lookup");
    assert_eq!(partial.tool_calls[0].arguments, json!({ "q": 1 }));

    // No terminal Completed follows the failure.
    assert!(matches!(
        items.last(),
        Some(ModelStreamItem::ProviderFailed(_))
    ));
}

async fn stream_error_for(error: serde_json::Value) -> ProviderError {
    let raw = vec![format!("data: {}\n\n", json!({ "error": error })).into_bytes()];
    collect_sse(raw)
        .await
        .into_iter()
        .find_map(|item| match item {
            ModelStreamItem::ProviderFailed(error) => Some(error),
            _ => None,
        })
        .expect("a stream error payload emits ProviderFailed")
}

#[tokio::test]
async fn sse_stream_error_with_numeric_4xx_code_is_not_retryable() {
    // OpenRouter sends the HTTP status as a numeric `code` inside an HTTP 200
    // stream. A deterministic 400 must not be retried (openhuman#6724).
    let error = stream_error_for(json!({
        "code": 400,
        "message": "Message at index 2 has role 'tool' but is not preceded by an assistant message with a matching tool_call"
    }))
    .await;
    assert_eq!(error.status, Some(400));
    assert_eq!(error.code, None);
    assert!(
        !error.retryable,
        "a numeric 400 is a terminal request error"
    );
}

#[tokio::test]
async fn sse_stream_error_with_numeric_429_or_5xx_code_stays_retryable() {
    for status in [429, 503] {
        let error = stream_error_for(json!({ "code": status, "message": "try later" })).await;
        assert_eq!(error.status, Some(status));
        assert!(error.retryable, "numeric {status} stays retryable");
    }
}

#[tokio::test]
async fn sse_stream_error_string_codes_are_unchanged_and_non_status_numbers_are_ignored() {
    let error = stream_error_for(json!({
        "code": "rate_limit_exceeded",
        "message": "Rate limit reached"
    }))
    .await;
    assert_eq!(error.status, None);
    assert_eq!(error.code.as_deref(), Some("rate_limit_exceeded"));
    assert!(error.retryable);

    // A number outside the error range is not a status, and must not promote
    // `type` into the code: that would switch off the message heuristics and
    // retry a permanent auth failure.
    let error = stream_error_for(json!({
        "code": 70000,
        "type": "error",
        "message": "Invalid API key"
    }))
    .await;
    assert!(!error.retryable, "an invalid API key is permanent");
    assert_eq!(error.status, None);
    assert_eq!(error.code, None);

    let error = stream_error_for(json!({ "code": 70000, "message": "502 Bad Gateway" })).await;
    assert_eq!(error.status, None);
    assert!(
        error.retryable,
        "an upstream 502 in the message stays retryable"
    );

    // 2xx is never an error status.
    let error = stream_error_for(json!({ "code": 200, "message": "upstream exploded" })).await;
    assert_eq!(error.status, None);
}

#[test]
fn stamp_origin_records_provider_api_and_effective_model() {
    let model = OpenAiModel::new("key").with_model("gpt-4.1");
    let request = ModelRequest::default();
    let mut response = ModelResponse {
        message: crate::message::AssistantMessage {
            id: None,
            content: Vec::new(),
            tool_calls: Vec::new(),
            usage: None,
            origin: None,
        },
        usage: None,
        finish_reason: None,
        raw: None,
        resolved_model: None,
        continue_turn: None,
        served_from_cache: false,
        correlation: None,
        resolved_route: None,
    };
    model.stamp_origin(&mut response, &request, CHAT_COMPLETIONS_API);
    let origin = response.message.origin.expect("origin stamped");
    assert_eq!(origin.provider, "openai");
    assert_eq!(origin.api, "chat_completions");
    assert_eq!(origin.model, "gpt-4.1");
}

#[test]
fn stamp_origin_prefers_a_per_request_model_override() {
    let model = OpenAiModel::new("key").with_model("gpt-4.1");
    let request = ModelRequest {
        model: Some("gpt-4.1-mini".to_string()),
        ..Default::default()
    };
    let mut response = ModelResponse {
        message: crate::message::AssistantMessage {
            id: None,
            content: Vec::new(),
            tool_calls: Vec::new(),
            usage: None,
            origin: None,
        },
        usage: None,
        finish_reason: None,
        raw: None,
        resolved_model: None,
        continue_turn: None,
        served_from_cache: false,
        correlation: None,
        resolved_route: None,
    };
    model.stamp_origin(&mut response, &request, RESPONSES_API);
    let origin = response.message.origin.expect("origin stamped");
    assert_eq!(origin.api, "responses");
    assert_eq!(origin.model, "gpt-4.1-mini");
}

#[tokio::test]
async fn streamed_terminal_response_carries_origin() {
    let raw: Vec<Vec<u8>> = vec![
        b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n"
            .to_vec(),
        b"data: [DONE]\n\n".to_vec(),
    ];
    let items = collect_sse(raw).await;
    let completed = items
        .into_iter()
        .find_map(|item| match item {
            ModelStreamItem::Completed(response) => Some(response),
            _ => None,
        })
        .expect("a terminal Completed item");
    let origin = completed
        .message
        .origin
        .expect("origin stamped on stream terminal");
    assert_eq!(origin.provider, "openai");
    assert_eq!(origin.api, "chat_completions");
    assert_eq!(origin.model, "gpt-4.1-mini");
}

#[test]
fn input_audio_normalizes_mpeg_and_rejects_unknown_mime() {
    use crate::message::{ContentBlock, MediaRef};
    let content = super::convert::translate_user_content(&[ContentBlock::Audio(MediaRef::base64(
        "QQ==",
        "audio/mpeg",
    ))])
    .unwrap();
    assert_eq!(
        serde_json::to_value(content).unwrap()[0]["input_audio"]["format"],
        "mp3"
    );
    assert!(
        super::convert::translate_user_content(&[ContentBlock::Audio(MediaRef::base64(
            "QQ==",
            "audio/flac"
        ))])
        .is_err()
    );
}

#[test]
fn native_transport_support_tracks_selected_wire_and_reference_source() {
    use crate::model::{ChatModel, InputModality as M, InputSource as S};
    let chat = OpenAiModel::new("key")
        .with_base_url("http://localhost/v1")
        .with_model("test");
    assert!(<OpenAiModel as ChatModel<()>>::supports_input(
        &chat,
        M::Image,
        "image/png",
        S::Base64
    ));
    assert!(<OpenAiModel as ChatModel<()>>::supports_input(
        &chat,
        M::Audio,
        "audio/mpeg",
        S::Base64
    ));
    assert!(!<OpenAiModel as ChatModel<()>>::supports_input(
        &chat,
        M::Audio,
        "audio/wav",
        S::Url
    ));
    assert!(!<OpenAiModel as ChatModel<()>>::supports_input(
        &chat,
        M::Audio,
        "audio/flac",
        S::Base64
    ));
    assert!(!<OpenAiModel as ChatModel<()>>::supports_input(
        &chat,
        M::Document,
        "application/pdf",
        S::Base64
    ));
    let responses = chat.with_responses_api_primary();
    assert!(!<OpenAiModel as ChatModel<()>>::supports_input(
        &responses,
        M::Audio,
        "audio/wav",
        S::Base64
    ));
    assert!(!<OpenAiModel as ChatModel<()>>::supports_input(
        &responses,
        M::Document,
        "application/pdf",
        S::Base64
    ));
    let responses = responses.with_responses_document_input(true);
    assert!(<OpenAiModel as ChatModel<()>>::supports_input(
        &responses,
        M::Document,
        "application/pdf",
        S::Base64
    ));
    assert!(!<OpenAiModel as ChatModel<()>>::supports_input(
        &responses,
        M::Document,
        "application/pdf",
        S::Path
    ));
}

fn deepseek_tool_history(thinking: bool) -> Vec<Message> {
    vec![
        Message::user("Call ping, then answer."),
        Message::Assistant(AssistantMessage {
            id: None,
            content: if thinking {
                vec![
                    ContentBlock::thinking("first "),
                    ContentBlock::thinking("second"),
                ]
            } else {
                Vec::new()
            },
            tool_calls: vec![ToolCall {
                id: "call-1".into(),
                name: "ping".into(),
                arguments: json!({}),
                invalid: None,
            }],
            usage: None,
            origin: None,
        }),
        Message::tool("call-1", "pong"),
    ]
}

#[test]
fn deepseek_preserves_requested_thinking_for_unreasoned_tool_continuations() {
    let model = model();
    let request = ModelRequest::new(deepseek_tool_history(false))
        .with_model("deepseek/deepseek-v4.1-flash")
        .with_reasoning_effort(ReasoningEffort::High);
    let value = serde_json::to_value(model.translate_request(&request).unwrap()).unwrap();
    assert_eq!(value["reasoning_effort"], "high");
    assert_eq!(value["messages"][1]["tool_calls"][0]["id"], "call-1");
}

#[test]
fn deepseek_restores_requested_thinking_for_a_new_user_turn() {
    let mut messages = deepseek_tool_history(false);
    messages.push(Message::assistant("DONE"));
    messages.push(Message::user("Now think about the next task."));
    let request = ModelRequest::new(messages)
        .with_model("deepseek/deepseek-v4.1-flash")
        .with_reasoning_effort(ReasoningEffort::High);
    let value = serde_json::to_value(model().translate_request(&request).unwrap()).unwrap();
    assert_eq!(value["reasoning_effort"], "high");
}

#[test]
fn deepseek_replays_thinking_without_exposing_it_as_visible_content() {
    let request = ModelRequest::new(deepseek_tool_history(true))
        .with_model("deepseek/deepseek-v4.1-flash")
        .with_reasoning_effort(ReasoningEffort::High);
    let value = serde_json::to_value(model().translate_request(&request).unwrap()).unwrap();
    assert_eq!(value["reasoning_effort"], "high");
    assert_eq!(value["messages"][1]["reasoning_content"], "first second");
    assert!(value["messages"][1].get("content").is_none());
}

#[test]
fn other_models_keep_their_requested_thinking_mode_and_wire_shape() {
    let request = ModelRequest::new(deepseek_tool_history(false))
        .with_model("gpt-4.1-mini")
        .with_reasoning_effort(ReasoningEffort::High);
    let value = serde_json::to_value(model().translate_request(&request).unwrap()).unwrap();
    assert_eq!(value["reasoning_effort"], "high");
    assert!(value["messages"][1].get("reasoning_content").is_none());
}

#[tokio::test]
async fn transport_failures_omit_endpoint_credentials() {
    let model = OpenAiModel::compatible("key", "http://operator:hunter2@127.0.0.1:1/v1", "model");
    let error = model
        .invoke(&(), ModelRequest::new(vec![Message::user("hello")]))
        .await
        .unwrap_err()
        .to_string();
    assert!(!error.contains("hunter2"), "{error}");
    assert!(!error.contains("operator"), "{error}");
    assert!(error.contains("127.0.0.1:1"), "{error}");

    let listing = model.list_models().await.unwrap_err().to_string();
    assert!(!listing.contains("hunter2"), "{listing}");
}

#[tokio::test]
async fn local_probe_and_warm_up_failures_omit_endpoint_credentials() {
    let model = OpenAiModel::ollama_at("http://operator:hunter2@127.0.0.1:1", "llama3.2").unwrap();
    let probe = model.probe_local_profile().await.unwrap_err().to_string();
    assert!(!probe.contains("hunter2"), "{probe}");
    assert!(probe.contains("127.0.0.1:1"), "{probe}");

    let warm_up = model.warm_up().await.unwrap_err().to_string();
    assert!(!warm_up.contains("hunter2"), "{warm_up}");
    assert!(warm_up.contains("127.0.0.1:1"), "{warm_up}");

    let hosted = OpenAiModel::compatible("key", "http://operator:hunter2@127.0.0.1:1/v1", "m");
    let not_local = hosted.probe_local_profile().await.unwrap_err().to_string();
    assert!(!not_local.contains("hunter2"), "{not_local}");
}

#[test]
fn debug_output_omits_endpoint_credentials() {
    let model = OpenAiModel::compatible("key", "https://operator:hunter2@gateway.example/v1", "m");
    let debug = format!("{model:?}");
    assert!(!debug.contains("hunter2"), "{debug}");
    assert!(debug.contains("gateway.example"), "{debug}");
}
