use crate::models as model_ids;
use crate::ollama::{
    OllamaGenerateOptions, OllamaGenerateRequest, ollama_base_url_from_override,
    redact_ollama_base_url,
};
use crate::service::RuntimeConfig as Config;
use crate::status::LocalAiEmbeddingResult;
use base64::{
    Engine as _,
    engine::general_purpose::{STANDARD, STANDARD_NO_PAD},
};
use tinyinference_embeddings::{
    EmbeddingModel, OllamaEmbeddingModel, RECOMMENDED_OLLAMA_CONTEXT_TOKENS,
    known_ollama_embedding_dimensions,
};

use super::LocalAiService;

fn embedding_ollama_base(config: &Config) -> String {
    if crate::provider::provider_from_name(&config.local_ai.provider)
        == crate::provider::LocalAiProvider::LmStudio
    {
        ollama_base_url_from_override(None)
    } else {
        ollama_base_url_from_override(config.local_ai.base_url.as_deref())
    }
}

fn extract_ollama_image_payload(image_ref: &str) -> Option<String> {
    let data_uri = image_ref.starts_with("data:");
    let payload = if data_uri {
        image_ref.split_once(',')?.1.trim()
    } else {
        image_ref.trim()
    };
    if payload.is_empty() || (!data_uri && std::path::Path::new(payload).is_absolute()) {
        return None;
    }
    let valid = if payload.len() % 4 == 0 {
        STANDARD.decode(payload).is_ok()
    } else {
        STANDARD_NO_PAD.decode(payload).is_ok()
    };
    valid.then(|| payload.to_string())
}

impl LocalAiService {
    pub async fn vision_prompt(
        &self,
        config: &Config,
        prompt: &str,
        image_refs: &[String],
        max_tokens: Option<u32>,
    ) -> Result<String, String> {
        if !config.local_ai.runtime_enabled {
            return Err("local ai is disabled".to_string());
        }
        if image_refs.is_empty() {
            return Err("vision prompt requires at least one image reference".to_string());
        }
        if !super::vision_configured(&config.local_ai) {
            self.status.lock().vision_state = "disabled".to_string();
            return Err(
                "no local vision model is configured. Set `vision_model_id` to a vision-capable \
                 model your local runtime serves, or use OCR-only summarization."
                    .to_string(),
            );
        }
        self.bootstrap(config).await;

        // Resolve through `resolve_vision_model_id` rather than
        // `effective_vision_model_id`: the latter returns an empty string when
        // there is no usable vision model, which used to become a nameless
        // request that failed opaquely (#5146).
        // The resolver guarantees a non-empty, vision-capable id or a message
        // that says what to configure.
        //
        // Since #5146 P1 it also refuses a *chat-only* configured model instead
        // of substituting one.
        let vision_model = match model_ids::resolve_vision_model_id(config) {
            Ok(model) => model,
            Err(error) => {
                self.status.lock().vision_state = "missing".to_string();
                tracing::warn!(
                    target: "local_ai::vision",
                    %error,
                    "[local_ai:vision] no vision-capable model resolved; refusing request"
                );
                return Err(error.to_string());
            }
        };
        tracing::debug!(
            target: "local_ai::vision",
            model = %vision_model,
            "[local_ai:vision] resolved vision-capable model"
        );

        let images: Vec<String> = image_refs
            .iter()
            .filter_map(|reference| extract_ollama_image_payload(reference))
            .collect();
        if images.is_empty() {
            // #5146 P6: the most common cause is a caller passing a filesystem
            // path. Say what this parameter actually takes rather than leaving
            // the caller to discover it from Ollama's "illegal base64 data".
            return Err(format!(
                "none of the {} supplied image reference(s) carried a usable image payload. \
                 `image_refs` takes a `data:image/...;base64,<data>` URI or a bare base64 \
                 string — a filesystem path is not read from disk here.",
                image_refs.len()
            ));
        }

        // Vision generation is background LLM-bound work; gate it through
        // the scheduler's global LLM permit.
        let body = OllamaGenerateRequest {
            model: vision_model,
            prompt: prompt.trim().to_string(),
            system: Some("You are a vision model. Answer directly and concisely.".to_string()),
            images: Some(images),
            stream: false,
            options: Some(OllamaGenerateOptions {
                temperature: Some(0.2),
                top_k: Some(30),
                top_p: Some(0.9),
                num_predict: max_tokens.map(|v| v as i32),
            }),
        };

        let base = ollama_base_url_from_override(config.local_ai.base_url.as_deref());
        let url = format!("{base}/api/generate");
        let body_bytes = serde_json::to_vec(&body).map(|v| v.len()).unwrap_or(0);
        tracing::debug!(
            target: "local_ai::vision",
            %base,
            %url,
            model = %body.model,
            prompt_chars = body.prompt.chars().count(),
            images = body.images.as_ref().map(|v| v.len()).unwrap_or(0),
            body_bytes,
            "[local_ai:vision] sending generate request"
        );

        let body_model = body.model.clone();
        let response = self.http.post(&url).json(&body).send().await.map_err(|e| {
            let e = e.without_url();
            tracing::warn!(
                target: "local_ai::vision",
                url = %redact_ollama_base_url(&url),
                error = %e,
                "[local_ai:vision] request send failed"
            );
            format!("ollama vision request failed: {e}")
        })?;

        let status = response.status();
        tracing::debug!(
            target: "local_ai::vision",
            %url,
            %status,
            "[local_ai:vision] received response"
        );

        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            let detail = body.trim();
            tracing::warn!(
                target: "local_ai::vision",
                %url,
                %status,
                body = %detail,
                "[local_ai:vision] non-success response"
            );
            self.status.lock().vision_state = "missing".to_string();
            return Err(format!(
                "local vision model `{}` is not available: ollama vision request failed with \
                 status {}{}. Make sure your local runtime serves it (e.g. `ollama pull {}`), \
                 or route the vision workload to a cloud provider with `vision_provider`.",
                body_model,
                status,
                if detail.is_empty() {
                    String::new()
                } else {
                    format!(": {detail}")
                },
                body_model
            ));
        }

        let payload: crate::ollama::OllamaGenerateResponse = response
            .json()
            .await
            .map_err(|e| format!("ollama vision response parse failed: {e}"))?;
        if payload.response.trim().is_empty() {
            return Err("ollama vision returned empty content".to_string());
        }

        self.status.lock().vision_state = "ready".to_string();
        Ok(payload.response)
    }

    pub async fn embed(
        &self,
        config: &Config,
        inputs: &[String],
    ) -> Result<LocalAiEmbeddingResult, String> {
        if !config.local_ai.runtime_enabled {
            return Err("local ai is disabled".to_string());
        }
        let items: Vec<String> = inputs
            .iter()
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty())
            .collect();
        if items.is_empty() {
            return Err("embed requires at least one non-empty input".to_string());
        }
        self.bootstrap(config).await;
        // The embedding model must already be served by the user's runtime;
        // a missing model surfaces as the endpoint's own error below.
        let embedding_model = model_ids::effective_embedding_model_id(config);

        // Embeds are bge-m3 calls (8K context, ~1.3 GB resident) — the
        // single concurrent embed that has historically crashed the
        // user's laptop when stacked with other Ollama work. Gate it.
        let embed_base = embedding_ollama_base(config);
        let dimensions = known_ollama_embedding_dimensions(&embedding_model);
        log::debug!(
            "[local_ai:embed] embed: using model={} dimensions={} base_url={}",
            embedding_model,
            dimensions
                .map(|value| value.to_string())
                .unwrap_or_else(|| "dynamic".to_string()),
            redact_ollama_base_url(&embed_base)
        );
        let (dims, vectors) = if let Some(dimensions) = dimensions {
            let model = OllamaEmbeddingModel::try_new(&embed_base, &embedding_model, dimensions)
                .map_err(|error| format!("invalid local embedding RPC configuration: {error}"))?
                .with_client(self.http.clone())
                .with_context_options(
                    RECOMMENDED_OLLAMA_CONTEXT_TOKENS,
                    RECOMMENDED_OLLAMA_CONTEXT_TOKENS,
                );
            let vectors = model
                .embed(&items)
                .await
                .map_err(|error| format!("local embedding RPC failed: {error}"))?;
            (model.dimensions(), vectors)
        } else {
            OllamaEmbeddingModel::embed_discovering_dimensions(
                &embed_base,
                &embedding_model,
                self.http.clone(),
                &items,
                RECOMMENDED_OLLAMA_CONTEXT_TOKENS,
                RECOMMENDED_OLLAMA_CONTEXT_TOKENS,
            )
            .await
            .map_err(|error| format!("local embedding RPC failed: {error}"))?
        };
        self.status.lock().embedding_state = "ready".to_string();
        Ok(LocalAiEmbeddingResult {
            model_id: embedding_model,
            dimensions: dims,
            vectors,
        })
    }
}

#[cfg(test)]
#[path = "vision_embed_tests.rs"]
mod tests;
