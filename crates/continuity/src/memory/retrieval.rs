//! Hybrid BM25 + dense vector memory retrieval, reciprocal rank fusion, and reranking.

use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

use super::db::Db;
pub(crate) use super::embedding_cache::DenseCandidate;
use super::embedding_cache::DenseVectorCache;
use crate::error::{ContinuityError, Result};
use crate::memory::lifecycle::{current_sql_predicate, SUPERSEDED_STATUS};
use crate::memory::models::{
    infer_search_intent, LinkedNote, NoteDetail, RetrievalConfig, SearchHit, SearchIntent,
    DEFAULT_CANDIDATE_LIMIT, DEFAULT_DENSE_MIN_SIMILARITY, DEFAULT_RRF_K,
};
use crate::memory::wikilinks::extract_wikilinks;
use crate::retrieval::cjk::{cjk_segment, is_cjk_char};
use crate::retrieval::voyage::{EmbeddingProvider, VoyageClient};

/// Abstract provider of dense query vectors for hybrid search.
pub trait DenseRetriever: Send + Sync {
    fn model_id(&self) -> &str;
    fn dimension(&self) -> usize;
    fn embed_query_f16(&self, query: &str) -> Option<Vec<u16>>;
}

impl<T: DenseRetriever + ?Sized> DenseRetriever for &T {
    fn model_id(&self) -> &str {
        (**self).model_id()
    }
    fn dimension(&self) -> usize {
        (**self).dimension()
    }
    fn embed_query_f16(&self, query: &str) -> Option<Vec<u16>> {
        (**self).embed_query_f16(query)
    }
}

impl<T: DenseRetriever + ?Sized> DenseRetriever for Arc<T> {
    fn model_id(&self) -> &str {
        (**self).model_id()
    }
    fn dimension(&self) -> usize {
        (**self).dimension()
    }
    fn embed_query_f16(&self, query: &str) -> Option<Vec<u16>> {
        (**self).embed_query_f16(query)
    }
}

/// A pre-computed dense query vector (e.g. from Voyage API).
#[derive(Clone, Copy)]
pub struct PrecomputedDenseQuery<'a> {
    pub vector: &'a [u16],
    pub model_id: &'a str,
    pub dimension: usize,
}

impl<'a> DenseRetriever for PrecomputedDenseQuery<'a> {
    fn model_id(&self) -> &str {
        self.model_id
    }
    fn dimension(&self) -> usize {
        self.dimension
    }
    fn embed_query_f16(&self, _query: &str) -> Option<Vec<u16>> {
        Some(self.vector.to_vec())
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct SearchMemoryParams {
    #[serde(default)]
    pub query: String,
    pub limit: Option<usize>,
    #[serde(alias = "minScore", alias = "min_score", default)]
    pub min_score: f64,
    pub intent: Option<String>,
    #[serde(default)]
    pub retrieval: Option<RetrievalConfig>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResponse {
    pub hits: Vec<SearchHit>,
    pub linked_notes: Vec<LinkedNote>,
}

/// Lexical candidate with BM25 score.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LexicalCandidate {
    pub id: String,
    pub score: f64,
}

/// Full hybrid search orchestration: optional query embedding, blocking SQLite hybrid search,
/// optional Voyage rerank, and linked-note aggregation.
pub async fn execute_search_memory(
    db: &Db,
    params: SearchMemoryParams,
    dense: Option<Arc<VoyageClient>>,
    ready_dense: Option<Arc<VoyageClient>>,
) -> Result<SearchResponse> {
    let limit = params.limit.unwrap_or(5).clamp(1, 50);
    let intent = params
        .intent
        .as_deref()
        .and_then(|s| match s {
            "current" => Some(SearchIntent::Current),
            "historical" | "both" => Some(SearchIntent::Historical),
            _ => None,
        })
        .unwrap_or_else(|| infer_search_intent(&params.query));
    let retrieval = params.retrieval.unwrap_or_default();

    let q_vec = match ready_dense.as_deref() {
        Some(client) => client.embed_query_f16(&params.query).await.ok(),
        None => None,
    };

    let candidate_limit = if retrieval.rerank {
        retrieval
            .candidate_limit
            .max(retrieval.rerank_candidate_limit)
            .max(limit)
    } else {
        retrieval.candidate_limit.max(limit)
    };
    let mut search_cfg = retrieval.clone();
    search_cfg.candidate_limit = candidate_limit;

    let db_clone = db.clone();
    let query_clone = params.query.clone();
    let min_score = params.min_score;
    let ready_for_blocking = ready_dense.clone();
    let mut hits: Vec<SearchHit> = tokio::task::spawn_blocking(move || {
        let precomputed = ready_for_blocking
            .as_deref()
            .zip(q_vec.as_deref())
            .map(|(client, v)| PrecomputedDenseQuery {
                vector: v,
                model_id: client.identity(),
                dimension: client.dimension(),
            });
        let dense_ref = precomputed.as_ref().map(|p| p as &dyn DenseRetriever);
        db_clone.search_notes_hybrid(
            &query_clone,
            candidate_limit,
            min_score,
            intent,
            dense_ref,
            Some(&search_cfg),
        )
    })
    .await??;

    if retrieval.rerank && !hits.is_empty() {
        if let Some(ref client) = dense {
            let rerank_count = hits.len().min(retrieval.rerank_candidate_limit.max(limit));
            let docs: Vec<String> = hits[..rerank_count]
                .iter()
                .map(|h| format!("{} {}", h.title, h.content))
                .collect();
            if let Ok(reranked) = client.rerank(&params.query, &docs, Some(limit)).await {
                let mut out = Vec::with_capacity(reranked.len());
                for rr in reranked {
                    if rr.index < hits.len() {
                        let mut h = hits[rr.index].clone();
                        h.score = rr.relevance_score;
                        out.push(h);
                    }
                }
                hits = out;
            }
        }
    }
    hits.truncate(limit);

    let linked_notes: Vec<LinkedNote> = hits.iter().flat_map(|h| h.linked_notes.clone()).collect();
    Ok(SearchResponse { hits, linked_notes })
}

/// Find active digest notes matching `query` as candidate targets for Dream consolidation.
pub async fn find_dream_targets(
    db: &Db,
    query: String,
    limit: usize,
    ready_dense: Option<Arc<VoyageClient>>,
) -> Result<Vec<NoteDetail>> {
    let limit = limit.clamp(1, 20);
    let q_vec = match ready_dense.as_deref() {
        Some(client) => client.embed_query_f16(&query).await.ok(),
        None => None,
    };
    let db_clone = db.clone();
    let ready_for_blocking = ready_dense.clone();
    let hits = tokio::task::spawn_blocking(move || {
        let precomputed = ready_for_blocking
            .as_deref()
            .zip(q_vec.as_deref())
            .map(|(client, v)| PrecomputedDenseQuery {
                vector: v,
                model_id: client.identity(),
                dimension: client.dimension(),
            });
        let dense_ref = precomputed.as_ref().map(|p| p as &dyn DenseRetriever);
        db_clone.search_notes_hybrid(
            &query,
            limit * 3,
            0.0,
            SearchIntent::Current,
            dense_ref,
            None,
        )
    })
    .await??;

    let mut digests = Vec::new();
    for hit in hits
        .into_iter()
        .filter(|h| h.category.as_deref() == Some("digest") || h.id.starts_with("digest/"))
        .take(limit)
    {
        if let Some(note) = db.get_note(&hit.id)? {
            digests.push(note);
        }
    }
    Ok(digests)
}

impl Db {
    /// BM25 lexical retrieval over `notes_fts`.
    pub fn search_notes_bm25(
        &self,
        query: &str,
        limit: usize,
        min_score: f64,
        intent: SearchIntent,
    ) -> Result<Vec<SearchHit>> {
        let candidates = self.search_candidates_bm25(query, limit, min_score, intent)?;
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let candidate_pairs: Vec<(String, f64)> =
            candidates.into_iter().map(|c| (c.id, c.score)).collect();
        let conn = self.lock_conn()?;
        let mut hits = Self::hydrate_hits(&conn, &candidate_pairs)?;
        Self::attach_one_hop_links(&conn, &mut hits, intent)?;
        Ok(hits)
    }

    /// Hybrid retrieval: BM25 candidates fused with dense candidates by reciprocal rank fusion.
    pub fn search_notes_hybrid(
        &self,
        query: &str,
        limit: usize,
        min_score: f64,
        intent: SearchIntent,
        dense: Option<&dyn DenseRetriever>,
        config: Option<&RetrievalConfig>,
    ) -> Result<Vec<SearchHit>> {
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }

        let Some(dense) = dense else {
            return self.search_notes_bm25(query, limit, min_score, intent);
        };

        let candidate_limit = config
            .map(|c| c.candidate_limit)
            .unwrap_or(DEFAULT_CANDIDATE_LIMIT)
            .max(limit);
        let rrf_k = config.map(|c| c.rrf_k).unwrap_or(DEFAULT_RRF_K);
        let dense_min_similarity = config
            .map(|c| c.dense_min_similarity)
            .unwrap_or(DEFAULT_DENSE_MIN_SIMILARITY) as f32;

        let model_id = dense.model_id();
        let model_dim = dense.dimension();

        if model_id.starts_with("voyage:") && !self.is_embedding_space_ready(model_id)? {
            return Err(ContinuityError::InvalidInput(format!(
                "database embedding space is not ready for '{model_id}'"
            )));
        }

        // 1. Lexical candidate generation
        let bm25_cands = self.search_candidates_bm25(query, candidate_limit, 0.0, intent)?;

        // 2. Dense candidate generation
        let Some(q_vec) = dense.embed_query_f16(query) else {
            let candidate_pairs: Vec<(String, f64)> = bm25_cands
                .into_iter()
                .take(limit)
                .map(|c| (c.id, c.score))
                .collect();
            let conn = self.lock_conn()?;
            let mut hits = Self::hydrate_hits(&conn, &candidate_pairs)?;
            Self::attach_one_hop_links(&conn, &mut hits, intent)?;
            return Ok(hits);
        };

        let snapshot = {
            let conn = self.lock_conn()?;
            self.vector_cache
                .ensure_vector_snapshot(&conn, model_id, model_dim)?
        };
        let mut dense_scored = DenseVectorCache::scan_dense_snapshot(&snapshot, &q_vec, intent);

        dense_scored.sort_by(|a, b| {
            b.similarity
                .partial_cmp(&a.similarity)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.id.cmp(&b.id))
        });
        let dense_top: Vec<_> = dense_scored
            .into_iter()
            .filter(|c| c.similarity >= dense_min_similarity)
            .take(candidate_limit)
            .collect();

        // 3. Reciprocal Rank Fusion (RRF)
        let fused_candidates = Self::rrf_fuse(&bm25_cands, &dense_top, rrf_k, limit);

        // 4. Deferred materialization + one-hop link attachment
        let conn = self.lock_conn()?;
        let mut hits = Self::hydrate_hits(&conn, &fused_candidates)?;
        Self::attach_one_hop_links(&conn, &mut hits, intent)?;
        Ok(hits)
    }

    /// Reciprocal rank fusion of the lexical and dense candidate lists.
    pub(crate) fn rrf_fuse(
        lexical: &[LexicalCandidate],
        dense: &[DenseCandidate],
        rrf_k: usize,
        limit: usize,
    ) -> Vec<(String, f64)> {
        let mut rrf_scores: HashMap<String, f64> = HashMap::new();

        for (rank, hit) in lexical.iter().enumerate() {
            let contribution = 1.0 / (rrf_k as f64 + rank as f64 + 1.0);
            *rrf_scores.entry(hit.id.clone()).or_insert(0.0) += contribution;
        }

        for (rank, hit) in dense.iter().enumerate() {
            let contribution = 1.0 / (rrf_k as f64 + rank as f64 + 1.0);
            *rrf_scores.entry(hit.id.clone()).or_insert(0.0) += contribution;
        }

        let mut fused: Vec<(String, f64)> = rrf_scores.into_iter().collect();
        fused.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        fused.truncate(limit);
        fused
    }

    /// Lexical candidate generation without full note body materialization.
    pub(super) fn search_candidates_bm25(
        &self,
        query: &str,
        limit: usize,
        min_score: f64,
        intent: SearchIntent,
    ) -> Result<Vec<LexicalCandidate>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let Some(fts_query) = build_fts_query(query) else {
            return Ok(Vec::new());
        };

        let conn = self.lock_conn()?;
        let raw_cands = stream_bm25_rowids(&conn, &fts_query, limit, intent)?;
        if raw_cands.is_empty() {
            return Ok(Vec::new());
        }
        let id_map = resolve_note_ids_by_rowid(&conn, &raw_cands)?;
        Ok(rank_lexical_candidates(raw_cands, id_map, limit, min_score))
    }

    /// Batched hydration of full note records for surviving search candidates.
    pub(super) fn hydrate_hits(
        conn: &Connection,
        candidates: &[(String, f64)],
    ) -> Result<Vec<SearchHit>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }

        let placeholders = candidates.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT id, title, category, body, status, superseded_by
             FROM notes
             WHERE id IN ({placeholders})"
        );

        let mut stmt = conn.prepare(&sql)?;
        let params_vec: Vec<&dyn rusqlite::ToSql> = candidates
            .iter()
            .map(|(id, _)| id as &dyn rusqlite::ToSql)
            .collect();

        let mut note_map = HashMap::with_capacity(candidates.len());
        let rows = stmt.query_map(params_vec.as_slice(), |row| {
            Ok((
                row.get::<_, String>(0)?,
                (
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                    row.get::<_, Option<String>>(5)?,
                ),
            ))
        })?;

        for r in rows {
            let (id, data) = r?;
            note_map.insert(id, data);
        }

        let mut hits = Vec::with_capacity(candidates.len());
        for (id, score) in candidates {
            if let Some((title, category, body, status, superseded_by)) = note_map.remove(id) {
                let wikilinks = extract_wikilinks(&body);
                hits.push(SearchHit {
                    id: id.clone(),
                    title,
                    content: body,
                    score: *score,
                    source: category.clone(),
                    wikilinks,
                    category: Some(category),
                    linked_notes: Vec::new(),
                    status,
                    superseded_by,
                });
            }
        }

        Ok(hits)
    }

    /// Attach the one-hop link neighbourhood to each hit.
    fn attach_one_hop_links(
        conn: &Connection,
        hits: &mut [SearchHit],
        intent: SearchIntent,
    ) -> Result<()> {
        let current_only = match intent {
            SearchIntent::Current => format!(" AND {}", current_sql_predicate("n")),
            SearchIntent::Historical => String::new(),
        };
        let link_sql = format!(
            "SELECT n.id, n.title, n.category, n.body
             FROM notes n
             WHERE n.id IN (
                 SELECT target_id AS linked_id FROM links WHERE source_id = ?1
                 UNION
                 SELECT source_id AS linked_id FROM links WHERE target_id = ?2
             )
             AND n.id != ?3{current_only}
             ORDER BY n.updated_at DESC"
        );

        let mut link_stmt = conn.prepare(&link_sql)?;
        for hit in hits.iter_mut() {
            let linked_rows = link_stmt.query_map(params![hit.id, hit.id, hit.id], |row| {
                Ok(LinkedNote {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    category: row.get(2)?,
                    body: row.get(3)?,
                })
            })?;
            for lr in linked_rows {
                hit.linked_notes.push(lr?);
            }
        }
        Ok(())
    }
}

fn build_fts_query(query: &str) -> Option<String> {
    let mut word_runs: Vec<Vec<String>> = Vec::new();
    for word in query.split_whitespace() {
        let runs: Vec<String> = word
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .filter(|s| !s.is_empty())
            .map(cjk_segment)
            .collect();
        if !runs.is_empty() {
            word_runs.push(runs);
        }
    }

    if word_runs.is_empty() {
        return None;
    }

    let is_stop_word = |w: &str| FTS_STOP_WORDS.contains(&w.to_lowercase().as_str());
    let non_stop_words: Vec<&Vec<String>> = word_runs
        .iter()
        .filter(|runs| !runs.iter().all(|r| is_stop_word(r)))
        .collect();

    let effective_words: Vec<&Vec<String>> = if non_stop_words.is_empty() {
        word_runs.iter().collect()
    } else {
        non_stop_words
    };

    let fts_query = effective_words
        .iter()
        .filter_map(|runs| {
            let last_run = runs.last()?;
            let phrase = runs.join(" ");
            let has_cjk = phrase.chars().any(is_cjk_char);
            // Selective prefix rule (MEM-FTS-QUERY):
            // - Always allow prefix wildcard for CJK characters (unicode61 lacks word segmentation).
            // - For non-CJK tokens, require at least 3 characters on the final token to prefix-expand.
            let should_prefix = has_cjk || last_run.chars().count() >= 3;
            if should_prefix {
                Some(format!("\"{phrase}\"*"))
            } else {
                Some(format!("\"{phrase}\""))
            }
        })
        .collect::<Vec<_>>()
        .join(" OR ");

    (!fts_query.is_empty()).then_some(fts_query)
}

fn stream_bm25_rowids(
    conn: &Connection,
    fts_query: &str,
    limit: usize,
    intent: SearchIntent,
) -> Result<Vec<(i64, f64)>> {
    // Column weighting: id UNINDEXED (0.0), title (5.0), body (1.0).
    // FTS5 bm25 results sort smaller = better match.
    // Deferred join with exact unbounded boundary tie streaming (MEM-BM25-TIE-CAP).
    let sql = match intent {
        SearchIntent::Current => format!(
            "SELECT f.rowid, bm25(notes_fts, 0.0, 5.0, 1.0) as score
             FROM notes_fts f
             WHERE notes_fts MATCH ?1
               AND f.rowid NOT IN (SELECT rowid FROM notes WHERE status = '{SUPERSEDED_STATUS}')
             ORDER BY score ASC, f.rowid ASC"
        ),
        SearchIntent::Historical => "SELECT f.rowid, bm25(notes_fts, 0.0, 5.0, 1.0) as score
             FROM notes_fts f
             WHERE notes_fts MATCH ?1
             ORDER BY score ASC, f.rowid ASC"
            .to_string(),
    };

    let mut stmt = conn.prepare_cached(&sql)?;
    let mut rows = stmt.query(params![fts_query])?;
    let mut raw_cands: Vec<(i64, f64)> = Vec::with_capacity(limit);
    let mut boundary_score: Option<f64> = None;

    while let Some(row) = rows.next()? {
        let rowid: i64 = row.get(0)?;
        let raw_score: f64 = row.get(1)?;

        if raw_cands.len() < limit {
            raw_cands.push((rowid, raw_score));
            if raw_cands.len() == limit {
                boundary_score = Some(raw_score);
            }
        } else if let Some(b_score) = boundary_score {
            if raw_score == b_score {
                raw_cands.push((rowid, raw_score));
            } else {
                break;
            }
        }
    }
    Ok(raw_cands)
}

fn resolve_note_ids_by_rowid(
    conn: &Connection,
    raw_cands: &[(i64, f64)],
) -> Result<HashMap<i64, String>> {
    let mut id_map = HashMap::with_capacity(raw_cands.len());
    for chunk in raw_cands.chunks(500) {
        let placeholders = chunk.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql_ids = format!("SELECT rowid, id FROM notes WHERE rowid IN ({placeholders})");
        let mut stmt_ids = conn.prepare(&sql_ids)?;
        let id_rows = stmt_ids.query_map(
            rusqlite::params_from_iter(chunk.iter().map(|(r, _)| *r)),
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
        )?;
        for r in id_rows {
            let (rowid, id) = r?;
            id_map.insert(rowid, id);
        }
    }
    Ok(id_map)
}

fn rank_lexical_candidates(
    raw_cands: Vec<(i64, f64)>,
    mut id_map: HashMap<i64, String>,
    limit: usize,
    min_score: f64,
) -> Vec<LexicalCandidate> {
    let mut candidates: Vec<(String, f64)> = raw_cands
        .into_iter()
        .filter_map(|(rowid, raw_score)| id_map.remove(&rowid).map(|id| (id, raw_score)))
        .collect();

    candidates.sort_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    candidates.truncate(limit);

    candidates
        .into_iter()
        .filter_map(|(id, raw_score)| {
            let score = (-raw_score).max(0.1);
            (score >= min_score).then_some(LexicalCandidate { id, score })
        })
        .collect()
}

const FTS_STOP_WORDS: &[&str] = &[
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "me",
    "more",
    "most",
    "my",
    "myself",
    "no",
    "nor",
    "not",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "ought",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "with",
    "would",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
    "previous",
    "previously",
    "prior",
    "earlier",
    "formerly",
    "former",
    "originally",
];
