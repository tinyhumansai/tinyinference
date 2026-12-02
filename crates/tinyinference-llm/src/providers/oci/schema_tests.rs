use serde_json::json;

use super::*;

#[test]
fn only_google_model_ids_are_rewritten() {
    assert!(is_google_model("google.gemini-2.5-flash"));
    assert!(!is_google_model("openai.gpt-4.1"));
    assert!(!is_google_model("meta.llama-3.3-70b-instruct"));
    assert!(!is_google_model(
        "ocid1.generativeaiendpoint.oc1.us-chicago-1.example"
    ));
}

#[test]
fn optional_field_becomes_nullable_scalar() {
    let schema = json!({
        "type": "object",
        "properties": {
            "path": { "type": ["string", "null"], "description": "where" },
            "limit": { "type": "integer" }
        },
        "required": ["limit"]
    });
    assert_eq!(
        gemini_tool_parameters(&schema),
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "nullable": true, "description": "where" },
                "limit": { "type": "integer" }
            },
            "required": ["limit"]
        })
    );
}

#[test]
fn several_types_become_any_of_with_their_own_keywords() {
    let schema = json!({
        "type": ["array", "string", "null"],
        "items": { "type": ["integer", "null"] },
        "description": "one or many"
    });
    assert_eq!(
        gemini_tool_parameters(&schema),
        json!({
            "anyOf": [
                { "type": "array", "items": { "type": "integer", "nullable": true } },
                { "type": "string" }
            ],
            "nullable": true,
            "description": "one or many"
        })
    );
}

#[test]
fn a_field_named_type_is_not_a_keyword() {
    let schema = json!({
        "type": "object",
        "properties": {
            "type": { "type": ["string", "null"], "enum": ["a", "b"] }
        },
        "required": ["type"]
    });
    assert_eq!(
        gemini_tool_parameters(&schema),
        json!({
            "type": "object",
            "properties": {
                "type": { "type": "string", "nullable": true, "enum": ["a", "b"] }
            },
            "required": ["type"]
        })
    );
}

#[test]
fn nested_alternatives_and_existing_any_of_are_handled() {
    let schema = json!({
        "type": "object",
        "properties": {
            "value": {
                "type": ["string", "number"],
                "anyOf": [{ "type": ["boolean", "null"] }]
            }
        }
    });
    assert_eq!(
        gemini_tool_parameters(&schema),
        json!({
            "type": "object",
            "properties": {
                "value": {
                    "anyOf": [{ "type": "boolean", "nullable": true }]
                }
            }
        })
    );
}

#[test]
fn schema_without_type_lists_is_unchanged() {
    let schema = json!({
        "type": "object",
        "properties": { "q": { "type": "string", "default": "x" } },
        "additionalProperties": false
    });
    assert_eq!(gemini_tool_parameters(&schema), schema);
}

#[test]
fn keywords_beside_a_type_list_move_into_the_variant_they_constrain() {
    // The shape of the harness `todo` tool's `complete` argument.
    let schema = json!({
        "type": ["integer", "array", "string"],
        "minimum": 1,
        "items": { "type": "integer", "minimum": 1 },
        "enum": [1, "all"],
        "default": 1,
        "description": "Complete step N, or several."
    });
    assert_eq!(
        gemini_tool_parameters(&schema),
        json!({
            "anyOf": [
                { "type": "integer", "minimum": 1, "enum": [1] },
                { "type": "array", "items": { "type": "integer", "minimum": 1 } },
                { "type": "string", "enum": ["all"] }
            ],
            "description": "Complete step N, or several."
        })
    );
}
