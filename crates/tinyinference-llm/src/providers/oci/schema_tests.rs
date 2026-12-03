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
        gemini_tool_parameters(&schema).unwrap(),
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
        gemini_tool_parameters(&schema).unwrap(),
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
        gemini_tool_parameters(&schema).unwrap(),
        json!({
            "type": "object",
            "properties": {
                "type": { "type": "string", "enum": ["a", "b"] }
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
                "type": ["boolean", "number"],
                "anyOf": [{ "type": ["boolean", "null"] }]
            }
        }
    });
    assert_eq!(
        gemini_tool_parameters(&schema).unwrap(),
        json!({
            "type": "object",
            "properties": {
                "value": {
                    "anyOf": [{ "type": "boolean" }]
                }
            }
        })
    );
}

fn refusal(schema: &serde_json::Value) -> String {
    match gemini_tool_parameters(schema) {
        Err(crate::Error::Validation(reason)) => reason,
        other => panic!("expected a validation error, got {other:?}"),
    }
}

#[test]
fn any_of_with_no_alternative_in_the_type_list_is_refused() {
    // `true` is rejected by the original (not a string or number), so the
    // alternatives must not be sent on their own.
    let schema = json!({
        "type": "object",
        "properties": {
            "value": { "type": ["string", "number"], "anyOf": [{ "type": "boolean" }] }
        }
    });
    assert!(refusal(&schema).contains("anyOf"));
}

#[test]
fn boolean_alternatives_are_intersected_with_the_type_list() {
    // `true` allows anything, so it narrows to the outer list; `false`
    // allows nothing and is dropped.
    let schema = json!({ "type": ["string", "number"], "anyOf": [true, false] });
    assert_eq!(
        gemini_tool_parameters(&schema).unwrap(),
        json!({ "anyOf": [{ "anyOf": [{ "type": "string" }, { "type": "number" }] }] })
    );
    let schema = json!({ "type": ["string", "number"], "anyOf": [false] });
    assert!(refusal(&schema).contains("anyOf"));
}

#[test]
fn a_single_type_list_beside_any_of_moves_into_the_alternatives() {
    let schema = json!({
        "type": ["string", "null"],
        "anyOf": [{ "minLength": 1 }, { "pattern": "x" }]
    });
    assert_eq!(
        gemini_tool_parameters(&schema).unwrap(),
        json!({
            "anyOf": [
                { "type": "string", "nullable": true, "minLength": 1 },
                { "type": "string", "nullable": true, "pattern": "x" }
            ]
        })
    );
}

#[test]
fn a_null_only_type_list_beside_any_of_moves_into_the_alternatives() {
    let schema = json!({ "type": ["null"], "anyOf": [{ "type": ["string", "null"] }, {}] });
    assert_eq!(
        gemini_tool_parameters(&schema).unwrap(),
        json!({ "anyOf": [{ "type": "null" }, { "type": "null" }] })
    );
}

#[test]
fn schema_without_type_lists_is_unchanged() {
    let schema = json!({
        "type": "object",
        "properties": { "q": { "type": "string", "default": "x" } },
        "additionalProperties": false
    });
    assert_eq!(gemini_tool_parameters(&schema).unwrap(), schema);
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
        gemini_tool_parameters(&schema).unwrap(),
        json!({
            "anyOf": [
                { "type": "integer", "minimum": 1, "enum": [1] },
                { "type": "string", "enum": ["all"] }
            ],
            "description": "Complete step N, or several."
        })
    );
}

#[test]
fn a_type_with_no_enum_member_gets_no_variant() {
    // `[1]` is not in the enum, so an unrestricted array variant would
    // accept a value the original schema rejects.
    let schema = json!({ "type": ["integer", "array", "string"], "enum": [1, [2, 3]] });
    assert_eq!(
        gemini_tool_parameters(&schema).unwrap(),
        json!({
            "anyOf": [
                { "type": "integer", "enum": [1] },
                { "type": "array", "enum": [[2, 3]] }
            ]
        })
    );
}

#[test]
fn an_enum_without_null_does_not_become_nullable() {
    // The original rejects `null`: it is in the type list but not the enum.
    let schema = json!({ "type": ["integer", "string", "null"], "enum": [1, "all"] });
    assert_eq!(
        gemini_tool_parameters(&schema).unwrap(),
        json!({ "anyOf": [
            { "type": "integer", "enum": [1] },
            { "type": "string", "enum": ["all"] }
        ] })
    );
    let schema = json!({ "type": ["string", "null"], "enum": ["a"] });
    assert_eq!(
        gemini_tool_parameters(&schema).unwrap(),
        json!({ "type": "string", "enum": ["a"] })
    );
    // With `null` in the enum the value stays allowed.
    let schema = json!({ "type": ["integer", "string", "null"], "enum": [1, "all", null] });
    assert_eq!(
        gemini_tool_parameters(&schema).unwrap()["nullable"],
        json!(true)
    );
}

#[test]
fn an_enum_matching_no_listed_type_is_refused() {
    // The original accepts nothing; plain array and object variants would
    // accept `[]`.
    let schema = json!({ "type": ["array", "object"], "enum": [1] });
    assert!(refusal(&schema).contains("enum"));
}

#[test]
fn a_type_list_beside_any_of_narrows_the_alternatives() {
    let schema = json!({
        "type": ["string", "number", "null"],
        "anyOf": [
            { "type": "boolean" },
            { "type": ["string", "boolean"], "minLength": 1 },
            { "type": "integer" },
            { "type": ["number", "null"] },
            { "enum": ["a", 1, true] }
        ]
    });
    assert_eq!(
        gemini_tool_parameters(&schema).unwrap(),
        json!({
            "anyOf": [
                { "type": "string", "minLength": 1 },
                { "type": "integer" },
                { "type": "number", "nullable": true },
                { "anyOf": [
                    { "type": "string", "enum": ["a"] },
                    { "type": "number", "enum": [1] }
                ] }
            ]
        })
    );
}

#[test]
fn an_integer_list_narrows_a_number_alternative() {
    let schema = json!({
        "type": ["integer", "string"],
        "anyOf": [{ "type": "number", "minimum": 0 }]
    });
    assert_eq!(
        gemini_tool_parameters(&schema).unwrap(),
        json!({ "anyOf": [{ "type": "integer", "minimum": 0 }] })
    );
}
