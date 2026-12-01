//! Core memory domain models, retrieval/reflect configuration, and lexical search-intent inference.

use serde::{Deserialize, Serialize};

pub const DEFAULT_RRF_K: usize = 60;
pub const DEFAULT_CANDIDATE_LIMIT: usize = 30;
pub const DEFAULT_DENSE_MIN_SIMILARITY: f64 = 0.40;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NoteSummary {
    pub id: String,
    pub title: String,
    pub category: String,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NoteDetail {
    pub id: String,
    pub title: String,
    pub category: String,
    pub body: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<String>,
    #[serde(default = "default_status")]
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
    pub backlinks: Vec<String>,
    pub wikilinks: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LinkedNote {
    pub id: String,
    pub title: String,
    pub category: String,
    pub body: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SearchHit {
    pub id: String,
    pub title: String,
    pub content: String,
    /// Ranking score from whichever retriever produced this hit.
    ///
    /// BM25 sets a positive magnitude derived from `bm25()`. Hybrid retrieval
    /// sets the reciprocal-rank-fusion score, bounded by `2 / (rrf_k + 1)`
    /// (about 0.016-0.033 for the default `rrf_k = 60`). The two scales are
    /// unrelated, so a score is only comparable with scores from the same
    /// response.
    pub score: f64,
    pub source: String,
    pub wikilinks: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(default)]
    pub linked_notes: Vec<LinkedNote>,
    #[serde(default = "default_status")]
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PutNoteResult {
    pub ok: bool,
    pub id: String,
    pub wikilinks: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchIntent {
    Current,
    Historical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DreamOperationType {
    #[default]
    Create,
    Corroborate,
    Refine,
    Correct,
}

impl DreamOperationType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Create => "create",
            Self::Corroborate => "corroborate",
            Self::Refine => "refine",
            Self::Correct => "correct",
        }
    }
}

impl std::fmt::Display for DreamOperationType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

impl Serialize for DreamOperationType {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for DreamOperationType {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        match s.trim().to_lowercase().as_str() {
            "create" => Ok(Self::Create),
            "corroborate" => Ok(Self::Corroborate),
            "refine" => Ok(Self::Refine),
            "correct" => Ok(Self::Correct),
            _ => Err(serde::de::Error::unknown_variant(
                &s,
                &["create", "corroborate", "refine", "correct"],
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct DreamAction {
    #[serde(alias = "action")]
    pub op: DreamOperationType,
    #[serde(alias = "target_path")]
    pub target_id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default = "default_digest_category")]
    pub category: String,
    #[serde(default)]
    pub body: String,
    #[serde(alias = "note", default)]
    pub rationale: String,
    #[serde(default)]
    pub source_daily_ids: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_supersedes_flexible")]
    pub supersedes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalConfig {
    #[serde(default = "default_rrf_k")]
    pub rrf_k: usize,
    #[serde(default = "default_candidate_limit")]
    pub candidate_limit: usize,
    #[serde(default)]
    pub rerank: bool,
    #[serde(default = "default_rerank_candidate_limit")]
    pub rerank_candidate_limit: usize,
    #[serde(default = "default_dense_min_similarity")]
    pub dense_min_similarity: f64,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            rrf_k: DEFAULT_RRF_K,
            candidate_limit: DEFAULT_CANDIDATE_LIMIT,
            rerank: false,
            rerank_candidate_limit: 20,
            dense_min_similarity: DEFAULT_DENSE_MIN_SIMILARITY,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflectConfig {
    #[serde(default = "default_max_expansion_passes")]
    pub max_expansion_passes: usize,
    #[serde(default = "default_initial_search_limit")]
    pub initial_search_limit: usize,
}

impl Default for ReflectConfig {
    fn default() -> Self {
        Self {
            max_expansion_passes: 2,
            initial_search_limit: 4,
        }
    }
}

pub fn default_status() -> String {
    "active".to_string()
}

pub fn slugify_topic(raw: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() {
            slug.push(c.to_ascii_lowercase());
            prev_dash = false;
        } else if (c == '-' || c == '_' || c.is_whitespace()) && !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
    }
    let trimmed = slug.trim_end_matches('-').to_string();
    if trimmed.is_empty() {
        "general".to_string()
    } else {
        trimmed
    }
}

/// Deterministic, purely lexical search-intent inference.
///
/// Historical intent requires an actual temporal signal in the natural-language
/// part of the query. Temporal-looking substrings inside identifiers
/// (`DSH_HISTORY_NOTES_MODEL_DIR`, `--history-window`, `retrieval.rrf_k`) are
/// technical tokens and never trigger it.
pub fn infer_search_intent(query: &str) -> SearchIntent {
    let tokens = natural_language_tokens(query);
    if tokens.is_empty() {
        return SearchIntent::Current;
    }

    if tokens
        .iter()
        .any(|token| HISTORICAL_WORDS.contains(&token.as_str()))
    {
        return SearchIntent::Historical;
    }

    let joined = tokens.join(" ");
    if HISTORICAL_PHRASES
        .iter()
        .any(|phrase| joined.contains(phrase))
    {
        return SearchIntent::Historical;
    }

    for (i, token) in tokens.iter().enumerate() {
        if RELATIONAL_MARKERS.contains(&token.as_str()) && relational_use(&tokens, i) {
            return SearchIntent::Historical;
        }
        // `history` is temporal when it stands alone or heads a prepositional
        // phrase ("history of the daemon"), but not when it modifies a technical
        // noun ("history plugin tool inventory").
        if token == "history" {
            match tokens.get(i + 1) {
                None => return SearchIntent::Historical,
                Some(next) if RELATIONAL_FOLLOWERS.contains(&next.as_str()) => {
                    return SearchIntent::Historical
                }
                Some(_) => {}
            }
        }
    }

    SearchIntent::Current
}

/// Unambiguous temporal words and phrases. Single words are matched as whole
/// tokens; phrases are matched as adjacent token sequences.
const HISTORICAL_WORDS: &[&str] = &[
    "previous",
    "previously",
    "prior",
    "historical",
    "deprecated",
    "superseded",
    "evolution",
    "formerly",
    "former",
    "originally",
    "original",
    "legacy",
    "archived",
    "archive",
    "past",
    "changelog",
];

const HISTORICAL_PHRASES: &[&str] = &[
    "what was",
    "what were",
    "how did",
    "how was",
    "used to",
    "change log",
    "old version",
];

/// Words that only signal historical intent in a relational use that refers to
/// a past state ("before the migration", "earlier than that"), never when they
/// appear as an ordinary conjunction or adjective in a current question.
const RELATIONAL_MARKERS: &[&str] = &["before", "earlier"];

/// Function words that introduce the past object of a relational marker.
const RELATIONAL_FOLLOWERS: &[&str] = &[
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "our", "their", "his", "her",
    "its", "of", "for", "since", "from", "when", "to", "in", "at", "on", "about", "than",
];

/// Natural-language view of a query: technical tokens dropped, punctuation
/// stripped, lowercased.
fn natural_language_tokens(query: &str) -> Vec<String> {
    query
        .split_whitespace()
        .filter(|raw| !is_technical_token(raw))
        .map(normalise_token)
        .filter(|token| !token.is_empty())
        .collect()
}

/// A token that belongs to a technical identifier rather than natural language:
/// CLI flags, environment variables, config keys, paths, symbols. Temporal
/// vocabulary inside such a token is never a statement about history.
fn is_technical_token(token: &str) -> bool {
    token.starts_with('-')
        || token.contains('_')
        || token.contains('.')
        || token.contains('/')
        || token.contains('@')
}

/// Lowercase and strip surrounding punctuation so matching is word-aware.
fn normalise_token(token: &str) -> String {
    token
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase()
}

/// True when `tokens[i]` is used temporally: it ends the query, or it is
/// followed by a function word that introduces the past object.
fn relational_use(tokens: &[String], i: usize) -> bool {
    match tokens.get(i + 1) {
        None => true,
        Some(next) => RELATIONAL_FOLLOWERS.contains(&next.as_str()),
    }
}

fn deserialize_supersedes_flexible<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum RawSupersedes {
        Single(String),
        List(Vec<String>),
        None,
    }

    match Option::<RawSupersedes>::deserialize(deserializer)? {
        Some(RawSupersedes::Single(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![trimmed.to_string()])
            }
        }
        Some(RawSupersedes::List(list)) => Ok(list
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()),
        Some(RawSupersedes::None) | None => Ok(Vec::new()),
    }
}

fn default_digest_category() -> String {
    "digest".to_string()
}

fn default_rrf_k() -> usize {
    DEFAULT_RRF_K
}
fn default_candidate_limit() -> usize {
    DEFAULT_CANDIDATE_LIMIT
}
fn default_rerank_candidate_limit() -> usize {
    20
}
fn default_dense_min_similarity() -> f64 {
    DEFAULT_DENSE_MIN_SIMILARITY
}

fn default_max_expansion_passes() -> usize {
    2
}
fn default_initial_search_limit() -> usize {
    4
}

#[cfg(test)]
mod intent_tests {
    use super::*;

    /// A. Temporal-looking substring inside an environment variable identifier.
    #[test]
    fn identifier_containing_history_is_not_historical() {
        for query in [
            "DSH_HISTORY_NOTES_MODEL_DIR",
            "DSH_HISTORY_NOTES_DB_PATH",
            "DSH_HISTORY_NOTES_CONFIG",
            "dsh_history_notes_model_dir",
            "what is DSH_HISTORY_NOTES_MODEL_DIR set to",
        ] {
            assert_eq!(
                infer_search_intent(query),
                SearchIntent::Current,
                "identifier query routed historical: {query}"
            );
        }
    }

    /// B. Temporal-looking substring inside a CLI flag / config key.
    #[test]
    fn flags_and_keys_containing_temporal_words_are_not_historical() {
        for query in [
            "--history-window",
            "--archive-ttl",
            "retrieval.rrf_k",
            "server.port",
            "set --history-window to 30",
            "the --archive-ttl flag",
        ] {
            assert_eq!(
                infer_search_intent(query),
                SearchIntent::Current,
                "technical token routed historical: {query}"
            );
        }
    }

    /// C. Legitimate historical queries must keep routing to Historical.
    #[test]
    fn legitimate_historical_queries_still_route_historical() {
        for query in [
            "What was the previous Continuity tool design?",
            "What did we use before the daemon migration?",
            "Show the historical configuration.",
            "How did this design evolve?",
            "what was the original search architecture",
            "the deprecated weighted fusion design",
            "show me the changelog",
            "history",
            "what did we use before",
        ] {
            assert_eq!(
                infer_search_intent(query),
                SearchIntent::Historical,
                "historical query routed current: {query}"
            );
        }
    }

    /// D. Current questions that merely contain incidental temporal vocabulary.
    #[test]
    fn incidental_temporal_vocabulary_stays_current() {
        for query in [
            "Which exact command line switch should I pass to change how long the stream is allowed to stay silent before it is considered dead?",
            "What did we finally settle on for the set of tools exposed by the Continuity plugin after the earlier design was reduced?",
            "history plugin tool inventory",
            "current Continuity plugin tools",
            "production profile tool inventory",
            "which function merges the two ranked lists",
        ] {
            assert_eq!(
                infer_search_intent(query),
                SearchIntent::Current,
                "current query routed historical: {query}"
            );
        }
    }
}

#[cfg(test)]
mod dream_op_tests {
    use super::*;

    #[test]
    fn dream_operation_type_rejects_unknown_variants() {
        assert_eq!(
            serde_json::from_str::<DreamOperationType>("\"create\"").unwrap(),
            DreamOperationType::Create
        );
        assert_eq!(
            serde_json::from_str::<DreamOperationType>("\" REFINE \"").unwrap(),
            DreamOperationType::Refine
        );
        assert!(serde_json::from_str::<DreamOperationType>("\"delete\"").is_err());
        assert!(serde_json::from_str::<DreamOperationType>("\"unknown\"").is_err());
    }
}
