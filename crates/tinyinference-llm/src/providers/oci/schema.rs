//! Tool-schema adjustments for Google models served by OCI Generative AI.
//!
//! OCI forwards a tool's JSON schema to Gemini as-is, and Gemini's schema
//! dialect has no list-valued `type`: `{"type": ["string", "null"]}` (what a
//! JSON-schema generator emits for an optional field) is answered with
//! `HTTP 400 Invalid JSON payload received. Unknown name "type" ... Proto
//! field is not repeating, cannot start list`. OpenAI, Meta and xAI models on
//! the same endpoint accept the list form, so the rewrite is applied only when
//! the model id names a Google model.

use async_trait::async_trait;
use serde_json::{Map, Value, json};

use crate::model::{
    ChatModel, DeferredHandle, DeferredStatus, InputModality, InputSource, ModelProfile,
    ModelRequest, ModelResponse, ModelStream,
};
use crate::{Error, Result};

/// Whether `model_id` names a Google model in OCI's `<vendor>.<model>` scheme.
pub(super) fn is_google_model(model_id: &str) -> bool {
    model_id.starts_with("google.")
}

/// Rewrites every list-valued `type` in `schema` into a form Gemini accepts.
///
/// * `["T", "null"]` becomes `"type": "T", "nullable": true`.
/// * `["T", "U", ...]` becomes `anyOf: [{"type": "T"}, {"type": "U"}, ...]`
///   (plus `nullable` when `"null"` was listed). Gemini allows only a
///   description next to `anyOf`, so each other keyword moves into the
///   variant it constrains (`minimum` to the numeric one, `items` to the
///   array one, and so on) and `enum` is split by value type; a type with no
///   `enum` member gets no variant. When the schema already carries an
///   `anyOf`, Gemini refuses `type` next to it, so the type list moves into
///   the alternatives: each keeps only the types the list also allows.
///
/// A schema no value satisfies (no alternative fits the type list, or no
/// `enum` member has a listed type) has no faithful form here. It is refused
/// with [`Error::Validation`] instead of being sent in a wider form that
/// would accept values the original rejects.
///
/// A schema with no list-valued `type` is returned unchanged.
pub(super) fn gemini_tool_parameters(schema: &Value) -> Result<Value> {
    let mut out = schema.clone();
    rewrite(&mut out, false)?;
    Ok(out)
}

/// Applies [`gemini_tool_parameters`] to every tool of `request` in place.
pub(super) fn rewrite_request_tools(request: &mut ModelRequest) -> Result<()> {
    for tool in &mut request.tools {
        tool.parameters =
            gemini_tool_parameters(&tool.parameters).map_err(|error| match error {
                Error::Validation(reason) => {
                    Error::Validation(format!("tool `{}`: {reason}", tool.name))
                }
                other => other,
            })?;
    }
    Ok(())
}

/// `in_properties` is true while `value` is a `properties` map, whose keys are
/// field names (a field may itself be called `type`), not schema keywords.
fn rewrite(value: &mut Value, in_properties: bool) -> Result<()> {
    match value {
        Value::Object(map) => {
            if !in_properties {
                collapse_type_list(map)?;
            }
            for (key, child) in map.iter_mut() {
                rewrite(child, !in_properties && key == "properties")?;
            }
        }
        Value::Array(items) => {
            for item in items {
                rewrite(item, false)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn collapse_type_list(map: &mut Map<String, Value>) -> Result<()> {
    let Some(Value::Array(listed)) = map.get("type") else {
        return Ok(());
    };
    let names: Vec<String> = listed
        .iter()
        .filter_map(|entry| entry.as_str().map(str::to_string))
        .collect();
    // `null` in the type list only admits null when an `enum` beside it does
    // not rule it out.
    let enum_admits_null = map
        .get("enum")
        .and_then(Value::as_array)
        .is_none_or(|members| members.iter().any(Value::is_null));
    let nullable = names.iter().any(|name| name == "null") && enum_admits_null;
    let mut concrete: Vec<String> = names.into_iter().filter(|name| name != "null").collect();
    concrete.dedup();

    match concrete.len() {
        _ if map.contains_key("anyOf") && (nullable || !concrete.is_empty()) => {
            // Gemini refuses `type` next to `anyOf`, whatever the length of
            // the list, so the list moves into the alternatives, which then
            // also carry the nullability.
            map.remove("type");
            if let Some(Value::Array(alternatives)) = map.get_mut("anyOf") {
                let narrowed: Vec<Value> = alternatives
                    .iter()
                    .filter_map(|alternative| narrow_alternative(alternative, &concrete, nullable))
                    .collect();
                if narrowed.is_empty() {
                    return Err(Error::Validation(format!(
                        "schema cannot be sent to a Google model: no `anyOf` alternative \
                         allows a type in {concrete:?}, so no value satisfies it"
                    )));
                }
                *alternatives = narrowed;
            }
            return Ok(());
        }
        0 => {
            map.insert("type".into(), json!("null"));
            return Ok(());
        }
        1 => {
            map.insert("type".into(), json!(concrete[0]));
        }
        _ => {
            // Gemini allows nothing but a description next to `anyOf`, so
            // every other keyword moves into the variant it constrains.
            let mut taken = Map::new();
            let keys: Vec<String> = map
                .keys()
                .filter(|key| !KEPT_BESIDE_ANY_OF.contains(&key.as_str()))
                .cloned()
                .collect();
            for key in keys {
                if let Some(value) = map.remove(&key) {
                    taken.insert(key, value);
                }
            }
            // With an `enum`, a type none of its members has admits no
            // value, so it gets no variant.
            let variants: Vec<Value> = concrete
                .iter()
                .filter_map(|name| {
                    let mut variant = Map::new();
                    variant.insert("type".into(), json!(name));
                    for (key, value) in &taken {
                        if key == "enum" {
                            variant.insert(key.clone(), enum_values_of(value, name)?);
                        } else if keyword_applies_to(key, name) {
                            variant.insert(key.clone(), value.clone());
                        }
                    }
                    Some(Value::Object(variant))
                })
                .collect();
            if variants.is_empty() {
                return Err(Error::Validation(format!(
                    "schema cannot be sent to a Google model: no `enum` member has a \
                     type in {concrete:?}, so no value satisfies it"
                )));
            }
            map.insert("anyOf".into(), Value::Array(variants));
        }
    }
    if nullable {
        map.insert("nullable".into(), json!(true));
    }
    Ok(())
}

/// Restricts one `anyOf` alternative to the outer type list (`concrete`, plus
/// `null` when `nullable`). `None` means the alternative allows none of the
/// listed types and can never match; an alternative with no `type` of its own
/// (including the boolean schema `true`) takes the whole list.
fn narrow_alternative(alternative: &Value, concrete: &[String], nullable: bool) -> Option<Value> {
    // A boolean schema: `true` allows anything, so within the outer list it
    // is the list itself; `false` (or anything that is not a schema) allows
    // nothing.
    let unconstrained = Map::new();
    let fields = match alternative {
        Value::Object(fields) => fields,
        Value::Bool(true) => &unconstrained,
        _ => return None,
    };
    let listed = |name: &str| concrete.iter().any(|allowed| allowed == name);
    let own: Vec<&str> = match fields.get("type") {
        None => concrete
            .iter()
            .map(String::as_str)
            .chain(nullable.then_some("null"))
            .collect(),
        Some(Value::String(name)) => vec![name.as_str()],
        Some(Value::Array(names)) => names.iter().filter_map(Value::as_str).collect(),
        Some(_) => return Some(alternative.clone()),
    };
    let mut kept: Vec<&str> = Vec::new();
    for name in own {
        let name = match name {
            "null" if nullable => "null",
            "null" => continue,
            // Every integer is a number, so the two meet at `integer`.
            "number" if !listed("number") && listed("integer") => "integer",
            "integer" if listed("number") => "integer",
            name if listed(name) => name,
            _ => continue,
        };
        if !kept.contains(&name) {
            kept.push(name);
        }
    }
    if kept.is_empty() {
        return None;
    }
    let mut fields = fields.clone();
    let narrowed = match kept.as_slice() {
        [single] => json!(single),
        several => json!(several),
    };
    fields.insert("type".into(), narrowed);
    Some(Value::Object(fields))
}

/// Keywords Gemini accepts next to `anyOf`.
const KEPT_BESIDE_ANY_OF: &[&str] = &["description", "title", "nullable"];

/// Whether JSON-schema keyword `key` constrains values of type `type_name`.
/// A keyword that belongs to no listed type is dropped by the caller.
fn keyword_applies_to(key: &str, type_name: &str) -> bool {
    match key {
        "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" | "multipleOf" => {
            matches!(type_name, "integer" | "number")
        }
        "minLength" | "maxLength" | "pattern" | "format" => type_name == "string",
        "items" | "minItems" | "maxItems" | "uniqueItems" | "prefixItems" => type_name == "array",
        "properties"
        | "required"
        | "additionalProperties"
        | "minProperties"
        | "maxProperties"
        | "propertyNames" => type_name == "object",
        _ => false,
    }
}

/// The members of an `enum` list that are values of `type_name`, if any.
fn enum_values_of(values: &Value, type_name: &str) -> Option<Value> {
    let kept: Vec<Value> = values
        .as_array()?
        .iter()
        .filter(|value| match type_name {
            "string" => value.is_string(),
            "integer" => value.is_i64() || value.is_u64(),
            "number" => value.is_number(),
            "boolean" => value.is_boolean(),
            "array" => value.is_array(),
            "object" => value.is_object(),
            _ => false,
        })
        .cloned()
        .collect();
    (!kept.is_empty()).then_some(Value::Array(kept))
}

/// A chat model whose tool schemas are rewritten for Gemini before each call.
///
/// Wraps the OpenAI-compatible transport, which sends `tool.parameters`
/// verbatim; everything else is delegated unchanged.
pub(super) struct GeminiSchemaModel<M> {
    inner: M,
}

impl<M> GeminiSchemaModel<M> {
    pub(super) fn new(inner: M) -> Self {
        Self { inner }
    }
}

#[async_trait]
impl<State: Send + Sync, M: ChatModel<State>> ChatModel<State> for GeminiSchemaModel<M> {
    fn profile(&self) -> Option<&ModelProfile> {
        self.inner.profile()
    }

    fn supports_input(
        &self,
        modality: InputModality,
        mime_type: &str,
        source: InputSource,
    ) -> bool {
        self.inner.supports_input(modality, mime_type, source)
    }

    fn cache_identity(&self) -> Option<String> {
        self.inner.cache_identity()
    }

    fn tracks_physical_attempts(&self) -> bool {
        self.inner.tracks_physical_attempts()
    }

    fn has_pre_invocation_admission_gate(&self) -> bool {
        self.inner.has_pre_invocation_admission_gate()
    }

    async fn invoke(&self, state: &State, mut request: ModelRequest) -> Result<ModelResponse> {
        rewrite_request_tools(&mut request)?;
        self.inner.invoke(state, request).await
    }

    async fn stream(&self, state: &State, mut request: ModelRequest) -> Result<ModelStream> {
        rewrite_request_tools(&mut request)?;
        self.inner.stream(state, request).await
    }

    async fn fetch_deferred(&self, handle: &DeferredHandle) -> Result<DeferredStatus> {
        self.inner.fetch_deferred(handle).await
    }
}

#[cfg(test)]
#[path = "schema_tests.rs"]
mod tests;
