//! Cohere-native embedding model using the `/v2/embed` contract.

use async_trait::async_trait;
use serde::Deserialize;

use super::{EmbeddingModel, EmbeddingUsage};
use crate::{Error, Result};
use tinyinference_core::sanitize::redact_url;
use tinyinference_core::{MAX_RETRIES, backoff_ms_for_attempt};

/// Cohere API base URL.
pub const COHERE_API_BASE: &str = "https://api.cohere.com";
/// Default Cohere embedding model.
pub const COHERE_DEFAULT_MODEL: &str = "embed-english-v3.0";
/// Default output dimensionality of the Cohere model.
pub const COHERE_DEFAULT_DIMENSIONS: usize = 1024;

/// Native Cohere `/v2/embed` client.
pub struct CohereEmbeddingModel {
    client: reqwest::Client,
    api_key: String,
    model: String,
    dimensions: usize,
    base_url: String,
    query_mode: bool,
}

impl std::fmt::Debug for CohereEmbeddingModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CohereEmbeddingModel")
            .field("api_key", &"[REDACTED]")
            .field("model", &self.model)
            .field("dimensions", &self.dimensions)
            .field("base_url", &self.base_url)
            .field("query_mode", &self.query_mode)
            .finish_non_exhaustive()
    }
}

impl CohereEmbeddingModel {
    /// Creates a Cohere model with the default model and endpoint.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            api_key: api_key.into(),
            model: COHERE_DEFAULT_MODEL.to_owned(),
            dimensions: COHERE_DEFAULT_DIMENSIONS,
            base_url: COHERE_API_BASE.to_owned(),
            query_mode: false,
        }
    }

    /// Overrides the provider model id.
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Overrides the reported output dimensions.
    pub fn with_dimensions(mut self, dimensions: usize) -> Self {
        self.dimensions = dimensions;
        self
    }

    /// Overrides the Cohere API base URL.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim().trim_end_matches('/').to_owned();
        self
    }

    /// Replaces the reusable HTTP client.
    pub fn with_client(mut self, client: reqwest::Client) -> Self {
        self.client = client;
        self
    }
}

#[derive(Deserialize)]
struct CohereResponse {
    embeddings: CohereEmbeddings,
    /// Absent on older responses and on any error shape, so the whole chain
    /// down to the count is optional; a missing link reports no usage rather
    /// than failing an embed whose vectors parsed.
    #[serde(default)]
    meta: Option<CohereMeta>,
}

#[derive(Deserialize)]
struct CohereEmbeddings {
    float: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct CohereMeta {
    #[serde(default)]
    billed_units: Option<CohereBilledUnits>,
}

#[derive(Deserialize)]
struct CohereBilledUnits {
    #[serde(default)]
    input_tokens: Option<u64>,
}

impl CohereResponse {
    /// The batch's billed input tokens, when Cohere reported them.
    ///
    /// Cohere states embedding spend under `meta.billed_units.input_tokens`
    /// rather than the `usage` object its OpenAI-compatible peers use. Zero is
    /// reported as `None` for the same reason as elsewhere: a count of zero
    /// cannot be told apart from a field that was never populated.
    fn usage(&self) -> Option<EmbeddingUsage> {
        let tokens = self.meta.as_ref()?.billed_units.as_ref()?.input_tokens?;
        (tokens > 0).then(|| EmbeddingUsage::new(tokens))
    }
}

impl CohereEmbeddingModel {
    /// One `/v2/embed` request: the vectors, and Cohere's billed input tokens
    /// when the response carried them.
    ///
    /// The single request path behind both [`EmbeddingModel::embed`] and
    /// [`EmbeddingModel::embed_with_usage`], so asking for usage cannot cost a
    /// second round trip and the two entry points cannot drift.
    async fn embed_batch(
        &self,
        texts: &[String],
    ) -> Result<(Vec<Vec<f32>>, Option<EmbeddingUsage>)> {
        if texts.is_empty() {
            return Ok((Vec::new(), None));
        }
        if self.dimensions == 0 {
            return Err(Error::Validation(
                "embedding dimensions must be greater than zero".into(),
            ));
        }
        if self.api_key.trim().is_empty() {
            return Err(Error::Validation(
                "Cohere API key not set. Configure an API key before embedding.".into(),
            ));
        }
        if let Some(index) = texts.iter().position(|text| text.trim().is_empty()) {
            return Err(Error::Validation(format!(
                "cohere embed: refusing empty/whitespace input at index {index} of {}",
                texts.len()
            )));
        }

        let url = format!("{}/v2/embed", self.base_url);
        let mut body = serde_json::json!({
            "model": self.model,
            "texts": texts,
            "input_type": if self.query_mode { "search_query" } else { "search_document" },
            "embedding_types": ["float"],
        });
        if self.model.to_ascii_lowercase().contains("v4") && self.dimensions > 0 {
            body["output_dimension"] = serde_json::json!(self.dimensions);
        }

        let mut response = None;
        for attempt in 0..=MAX_RETRIES {
            super::rate_limit::acquire(&self.base_url).await;
            let current = self
                .client
                .post(&url)
                .header("Authorization", format!("Bearer {}", self.api_key))
                .json(&body)
                .send()
                .await
                .map_err(|error| {
                    Error::Embedding(format!(
                        "Cohere embeddings request to {} failed: {}",
                        redact_url(&url),
                        error.without_url()
                    ))
                })?;

            let retryable = matches!(current.status().as_u16(), 429 | 503);
            if retryable && attempt < MAX_RETRIES {
                let retry_after = current
                    .headers()
                    .get(reqwest::header::RETRY_AFTER)
                    .and_then(|value| value.to_str().ok())
                    .map(str::to_owned);
                let _ = current.text().await;
                let delay_ms = backoff_ms_for_attempt(attempt, retry_after.as_deref());
                tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                continue;
            }
            response = Some(current);
            break;
        }

        let response = response.expect("bounded retry loop always records its final response");
        let status = response.status();
        let text = response.text().await.map_err(|error| {
            Error::Embedding(format!("Cohere embed response read failed: {error}"))
        })?;
        if !status.is_success() {
            return Err(Error::Embedding(format!(
                "Cohere embed API error ({status}): {text}"
            )));
        }

        let payload: CohereResponse = serde_json::from_str(&text).map_err(|error| {
            Error::Embedding(format!("Cohere embed response parse failed: {error}"))
        })?;
        // Read before the vectors move out of `payload`.
        let usage = payload.usage();
        let vectors = payload.embeddings.float;
        if vectors.len() != texts.len() {
            return Err(Error::Embedding(format!(
                "Cohere embed count mismatch: sent {} texts, got {} embeddings",
                texts.len(),
                vectors.len()
            )));
        }
        for (index, vector) in vectors.iter().enumerate() {
            if self.dimensions > 0 && vector.len() != self.dimensions {
                return Err(Error::Embedding(format!(
                    "Cohere embed dimension mismatch at index {index}: expected {}, got {}",
                    self.dimensions,
                    vector.len()
                )));
            }
        }
        Ok((vectors, usage))
    }
}

#[async_trait]
impl EmbeddingModel for CohereEmbeddingModel {
    fn name(&self) -> &str {
        "cohere"
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let (vectors, _usage) = self.embed_batch(texts).await?;
        Ok(vectors)
    }

    async fn embed_with_usage(
        &self,
        texts: &[String],
    ) -> Result<(Vec<Vec<f32>>, Option<EmbeddingUsage>)> {
        self.embed_batch(texts).await
    }

    async fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        let query_model = Self {
            client: self.client.clone(),
            api_key: self.api_key.clone(),
            model: self.model.clone(),
            dimensions: self.dimensions,
            base_url: self.base_url.clone(),
            query_mode: true,
        };
        let mut vectors = query_model.embed(&[query.to_owned()]).await?;
        Ok(vectors.pop().unwrap_or_default())
    }
}

#[cfg(test)]
#[path = "cohere_tests.rs"]
mod tests;
