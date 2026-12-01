//! Voyage AI HTTP client for dense embeddings and cross-encoder reranking.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::error::{ContinuityError, Result};
use crate::retrieval::embedding::semantic_embedding_input;
use crate::retrieval::simd::f32_to_f16;

pub const DEFAULT_VOYAGE_EMBED_MODEL: &str = "voyage-4-lite";
pub const DEFAULT_VOYAGE_RERANK_MODEL: &str = "rerank-3";
pub const DEFAULT_VOYAGE_DIMENSION: usize = 512;
pub const DEFAULT_VOYAGE_BASE_URL: &str = "https://api.voyageai.com/v1";

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Trait for vector embedding providers.
pub trait EmbeddingProvider: Send + Sync {
    /// Identifier recorded in `note_embeddings.model_id`.
    fn model_id(&self) -> &str;

    /// Short model name (e.g. "voyage-4-lite").
    fn model_name(&self) -> &str;

    /// Output vector dimensionality (must match stored vectors, e.g. 512).
    fn dimension(&self) -> usize;

    /// Embed a single query string (`input_type="query"`).
    fn embed_query<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<f32>>>;

    /// Embed a batch of document strings (`input_type="document"`).
    fn embed_documents<'a>(&'a self, texts: &'a [String]) -> BoxFuture<'a, Result<Vec<Vec<f32>>>>;
}

/// Result of a single candidate rerank evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct RerankResult {
    pub index: usize,
    pub relevance_score: f64,
}

/// Production client for Voyage AI embeddings and reranking.
#[derive(Clone)]
pub struct VoyageClient {
    client: reqwest::Client,
    api_key: String,
    model: String,
    dimension: usize,
    rerank_model: String,
    base_url: String,
    identity: String,
    query_cache: Arc<Mutex<QueryCache>>,
}

impl fmt::Debug for VoyageClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VoyageClient")
            .field("model", &self.model)
            .field("dimension", &self.dimension)
            .field("rerank_model", &self.rerank_model)
            .field("base_url", &self.base_url)
            .field("identity", &self.identity)
            .field("api_key", &"[REDACTED]")
            .finish()
    }
}

impl VoyageClient {
    pub fn new(api_key: String) -> Self {
        Self::with_options(
            api_key,
            DEFAULT_VOYAGE_EMBED_MODEL,
            DEFAULT_VOYAGE_DIMENSION,
            DEFAULT_VOYAGE_RERANK_MODEL,
            DEFAULT_VOYAGE_BASE_URL,
        )
    }

    pub fn with_options(
        api_key: String,
        model: &str,
        dimension: usize,
        rerank_model: &str,
        base_url: &str,
    ) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(20))
            .pool_idle_timeout(Duration::from_secs(90))
            .tcp_keepalive(Duration::from_secs(60))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        let clean_base = base_url.trim_end_matches('/');
        let identity = Self::model_identity(model, dimension);

        Self {
            client,
            api_key,
            model: model.to_string(),
            dimension,
            rerank_model: rerank_model.to_string(),
            base_url: clean_base.to_string(),
            identity,
            query_cache: Arc::new(Mutex::new(QueryCache::new(128))),
        }
    }

    /// Format a canonical Voyage model identity string: `voyage:{model}:{dimension}`.
    pub fn model_identity(model: &str, dimension: usize) -> String {
        format!("voyage:{model}:{dimension}")
    }

    /// Default canonical Voyage model identity: `voyage:{DEFAULT_VOYAGE_EMBED_MODEL}:{DEFAULT_VOYAGE_DIMENSION}`.
    pub fn default_identity() -> String {
        Self::model_identity(DEFAULT_VOYAGE_EMBED_MODEL, DEFAULT_VOYAGE_DIMENSION)
    }

    pub fn with_dimension(&self, dimension: usize) -> Self {
        let identity = Self::model_identity(&self.model, dimension);
        Self {
            client: self.client.clone(),
            api_key: self.api_key.clone(),
            model: self.model.clone(),
            dimension,
            rerank_model: self.rerank_model.clone(),
            base_url: self.base_url.clone(),
            identity,
            query_cache: Arc::new(Mutex::new(QueryCache::new(128))),
        }
    }

    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Embed a query and convert directly to f16 bit patterns.
    pub async fn embed_query_f16(&self, query: &str) -> Result<Vec<u16>> {
        let vec = self.embed_query(query).await?;
        Ok(vec.into_iter().map(f32_to_f16).collect())
    }

    /// Embed a single note's canonical semantic input and convert directly to f16 bit patterns.
    pub async fn embed_document_f16(&self, title: &str, body: &str) -> Result<Vec<u16>> {
        let input = semantic_embedding_input(title, body);
        let vecs = self.embed_documents(&[input]).await?;
        let vec = vecs.into_iter().next().ok_or_else(|| {
            ContinuityError::Http("Voyage document embedding returned no vectors".to_string())
        })?;
        Ok(vec.into_iter().map(f32_to_f16).collect())
    }

    /// Rerank candidate documents against `query` using the configured rerank model.
    pub async fn rerank(
        &self,
        query: &str,
        documents: &[String],
        top_k: Option<usize>,
    ) -> Result<Vec<RerankResult>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }

        let url = format!("{}/rerank", self.base_url);
        let payload = RerankRequest {
            query,
            documents,
            model: &self.rerank_model,
            top_k,
        };

        let resp: RerankResponse = self
            .execute_with_retry("rerank", || {
                self.client
                    .post(&url)
                    .bearer_auth(&self.api_key)
                    .json(&payload)
                    .send()
            })
            .await?;

        let mut results = Vec::with_capacity(resp.data.len());
        for item in resp.data {
            if item.index >= documents.len() {
                return Err(ContinuityError::Http(format!(
                    "Voyage rerank returned index {} out of bounds for {} documents",
                    item.index,
                    documents.len()
                )));
            }
            if !item.relevance_score.is_finite() {
                return Err(ContinuityError::Http(format!(
                    "Voyage rerank returned non-finite score: {}",
                    item.relevance_score
                )));
            }
            results.push(RerankResult {
                index: item.index,
                relevance_score: item.relevance_score,
            });
        }

        Ok(results)
    }

    /// Redacts secret information from error strings.
    fn sanitize_error(&self, err_str: String) -> String {
        if self.api_key.is_empty() {
            err_str
        } else {
            err_str.replace(&self.api_key, "[REDACTED]")
        }
    }

    async fn execute_with_retry<F, Fut, T>(&self, operation_name: &str, make_req: F) -> Result<T>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = std::result::Result<reqwest::Response, reqwest::Error>>,
        T: for<'de> Deserialize<'de>,
    {
        const MAX_RETRIES: usize = 2;
        let mut attempt = 0;

        loop {
            let res = make_req().await;
            match res {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        let text = resp.text().await.map_err(|e| {
                            ContinuityError::Http(format!(
                                "failed to read {operation_name} response body: {e}"
                            ))
                        })?;
                        let parsed: T = serde_json::from_str(&text).map_err(|e| {
                            ContinuityError::Http(format!(
                                "failed to parse {operation_name} json: {e}"
                            ))
                        })?;
                        return Ok(parsed);
                    }

                    let retry_after = resp
                        .headers()
                        .get("retry-after")
                        .and_then(|h| h.to_str().ok())
                        .and_then(|s| s.parse::<u64>().ok())
                        .map(Duration::from_secs);

                    let err_body = resp.text().await.unwrap_or_default();
                    let redacted_body = self.sanitize_error(err_body);

                    let is_retriable = status.as_u16() == 429 || status.is_server_error();
                    if is_retriable && attempt < MAX_RETRIES {
                        attempt += 1;
                        let sleep_duration = retry_after
                            .unwrap_or_else(|| Duration::from_millis(200 * (1 << attempt)))
                            .min(Duration::from_secs(5));
                        tokio::time::sleep(sleep_duration).await;
                        continue;
                    }

                    return Err(ContinuityError::Http(format!(
                        "Voyage {operation_name} failed with status {status}: {redacted_body}"
                    )));
                }
                Err(err) => {
                    let redacted_err = self.sanitize_error(err.to_string());
                    if attempt < MAX_RETRIES {
                        attempt += 1;
                        let sleep_duration = Duration::from_millis(200 * (1 << attempt));
                        tokio::time::sleep(sleep_duration).await;
                        continue;
                    }
                    return Err(ContinuityError::Http(format!(
                        "Voyage {operation_name} network request failed after {attempt} retries: {redacted_err}"
                    )));
                }
            }
        }
    }
}

impl EmbeddingProvider for VoyageClient {
    fn model_id(&self) -> &str {
        &self.identity
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn embed_query<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<f32>>> {
        let norm_key = text.trim().to_lowercase();
        Box::pin(async move {
            if let Some(v) = self.query_cache.lock()?.get(&norm_key) {
                return Ok(v);
            }

            let url = format!("{}/embeddings", self.base_url);
            let payload = EmbeddingRequest {
                input: vec![text],
                model: &self.model,
                input_type: "query",
                output_dimension: self.dimension,
            };

            let resp: EmbeddingResponse = self
                .execute_with_retry("embeddings(query)", || {
                    self.client
                        .post(&url)
                        .bearer_auth(&self.api_key)
                        .json(&payload)
                        .send()
                })
                .await?;

            let vec = resp
                .data
                .into_iter()
                .next()
                .ok_or_else(|| {
                    ContinuityError::Http(
                        "Voyage embedding response contained no vectors".to_string(),
                    )
                })?
                .embedding;
            validate_embedding_vector(&vec, self.dimension, "query")?;

            self.query_cache.lock()?.insert(norm_key, vec.clone());
            Ok(vec)
        })
    }

    fn embed_documents<'a>(&'a self, texts: &'a [String]) -> BoxFuture<'a, Result<Vec<Vec<f32>>>> {
        Box::pin(async move {
            if texts.is_empty() {
                return Ok(Vec::new());
            }

            let url = format!("{}/embeddings", self.base_url);
            let mut results = Vec::with_capacity(texts.len());

            for chunk in texts.chunks(128) {
                let input_refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
                let payload = EmbeddingRequest {
                    input: input_refs,
                    model: &self.model,
                    input_type: "document",
                    output_dimension: self.dimension,
                };

                let mut resp: EmbeddingResponse = self
                    .execute_with_retry("embeddings(document)", || {
                        self.client
                            .post(&url)
                            .bearer_auth(&self.api_key)
                            .json(&payload)
                            .send()
                    })
                    .await?;

                if resp.data.len() != chunk.len() {
                    return Err(ContinuityError::Http(format!(
                        "Voyage document embeddings count mismatch: sent {}, received {}",
                        chunk.len(),
                        resp.data.len()
                    )));
                }

                resp.data.sort_by_key(|item| item.index);

                for item in resp.data {
                    validate_embedding_vector(&item.embedding, self.dimension, "document")?;
                    results.push(item.embedding);
                }
            }

            Ok(results)
        })
    }
}

/// Validate that a returned embedding vector has the expected dimension and all finite floats.
pub fn validate_embedding_vector(vec: &[f32], expected_dim: usize, context: &str) -> Result<()> {
    if vec.len() != expected_dim {
        return Err(ContinuityError::Http(format!(
            "Voyage returned {context} vector of dimension {}, expected {expected_dim}",
            vec.len()
        )));
    }
    for (i, &val) in vec.iter().enumerate() {
        if !val.is_finite() {
            return Err(ContinuityError::Http(format!(
                "Voyage {context} vector contains non-finite float at position {i}: {val}"
            )));
        }
    }
    Ok(())
}

/// Bounded FIFO cache for recent normalized query embeddings.
#[derive(Clone)]
struct QueryCache {
    entries: HashMap<String, Vec<f32>>,
    order: VecDeque<String>,
    cap: usize,
}

impl QueryCache {
    fn new(cap: usize) -> Self {
        Self {
            entries: HashMap::with_capacity(cap),
            order: VecDeque::with_capacity(cap),
            cap,
        }
    }

    fn get(&self, query: &str) -> Option<Vec<f32>> {
        self.entries.get(query).cloned()
    }

    fn insert(&mut self, query: String, vector: Vec<f32>) {
        if let Some(slot) = self.entries.get_mut(&query) {
            *slot = vector;
            return;
        }
        if self.order.len() >= self.cap {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
        self.order.push_back(query.clone());
        self.entries.insert(query, vector);
    }
}

#[derive(Serialize)]
struct EmbeddingRequest<'a> {
    input: Vec<&'a str>,
    model: &'a str,
    input_type: &'a str,
    output_dimension: usize,
}

#[derive(Deserialize)]
struct EmbeddingItem {
    embedding: Vec<f32>,
    index: usize,
}

#[derive(Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingItem>,
}

#[derive(Serialize)]
struct RerankRequest<'a> {
    query: &'a str,
    documents: &'a [String],
    model: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<usize>,
}

#[derive(Deserialize)]
struct RerankItem {
    index: usize,
    relevance_score: f64,
}

#[derive(Deserialize)]
struct RerankResponse {
    data: Vec<RerankItem>,
}

/// Deterministic mock embedding provider for tests and benchmarks.
#[cfg(test)]
#[derive(Clone)]
pub struct MockEmbeddingProvider {
    pub model_id: String,
    pub dimension: usize,
}

#[cfg(test)]
impl MockEmbeddingProvider {
    pub fn new(dimension: usize) -> Self {
        Self {
            model_id: format!("mock-voyage:{dimension}"),
            dimension,
        }
    }

    /// Generate a deterministic unit vector from a text string using bag-of-words hashing.
    pub fn deterministic_vector(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dimension];
        let lower = text.to_lowercase();
        let words: Vec<&str> = lower
            .split(|c: char| !c.is_alphanumeric() && c != '-')
            .filter(|w| !w.is_empty())
            .collect();
        if words.is_empty() {
            vec[0] = 1.0;
            return vec;
        }

        for &w in &words {
            let mut h = 2166136261u64;
            for &b in w.as_bytes() {
                h = (h ^ (b as u64)).wrapping_mul(16777619);
            }
            let slot = (h as usize) % self.dimension;
            vec[slot] += 1.0;
        }

        let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            let inv = 1.0 / norm;
            for x in &mut vec {
                *x *= inv;
            }
        } else {
            vec[0] = 1.0;
        }
        vec
    }
}

#[cfg(test)]
impl EmbeddingProvider for MockEmbeddingProvider {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn model_name(&self) -> &str {
        "mock-voyage"
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn embed_query<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<f32>>> {
        let v = self.deterministic_vector(text);
        Box::pin(async move { Ok(v) })
    }

    fn embed_documents<'a>(&'a self, texts: &'a [String]) -> BoxFuture<'a, Result<Vec<Vec<f32>>>> {
        let vecs: Vec<Vec<f32>> = texts.iter().map(|t| self.deterministic_vector(t)).collect();
        Box::pin(async move { Ok(vecs) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mock_embedding_provider_deterministic_unit_vectors() {
        let provider = MockEmbeddingProvider::new(512);
        let v1 = provider.deterministic_vector("hello world");
        let v2 = provider.deterministic_vector("hello world");
        assert_eq!(v1, v2);

        let norm: f32 = v1.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "Norm must be 1.0, got {norm}");
    }

    #[test]
    fn test_voyage_client_debug_redacts_api_key() {
        let client = VoyageClient::new("secret_key_123456789".to_string());
        let debug_str = format!("{:?}", client);
        assert!(!debug_str.contains("secret_key_123456789"));
        assert!(debug_str.contains("[REDACTED]"));
    }
}
