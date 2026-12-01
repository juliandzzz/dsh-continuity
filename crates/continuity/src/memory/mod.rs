//! Long-term memory storage, hybrid retrieval, daily note upserts, and Dream consolidation.

pub mod db;
pub mod embedding_cache;
pub mod lifecycle;
pub mod migration;
pub mod models;
pub mod retrieval;
pub mod wikilinks;

pub use db::Db;
pub use models::{
    DreamAction, DreamOperationType, LinkedNote, NoteDetail, NoteSummary, PutNoteResult,
    ReflectConfig, RetrievalConfig, SearchHit, SearchIntent,
};
pub use retrieval::{
    execute_search_memory, find_dream_targets, DenseRetriever, PrecomputedDenseQuery,
    SearchMemoryParams, SearchResponse,
};

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

use crate::db::now_unix_secs;
use crate::error::Result;
use crate::memory::models::slugify_topic;
use crate::retrieval::voyage::VoyageClient;

#[derive(Debug, Clone, Deserialize)]
pub struct UpsertDailyInput {
    pub date: String,
    pub topic: String,
    pub title: String,
    pub summary: String,
    #[serde(default)]
    pub facts: Vec<String>,
    #[serde(default)]
    pub wikilinks: Vec<String>,
    pub session_id: String,
    pub turn: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpsertDailyResult {
    pub id: String,
    pub title: String,
    pub embedded: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DreamCommitInput {
    pub actions: Vec<DreamAction>,
    #[serde(default)]
    pub consolidated_source_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DreamCommitReport {
    pub actions_executed: usize,
    pub actions_failed: usize,
    pub written_note_ids: Vec<String>,
    pub consolidated_daily_ids: Vec<String>,
    pub errors: Vec<String>,
}

pub async fn upsert_daily_note(
    db: &Db,
    input: UpsertDailyInput,
    dense: Option<&VoyageClient>,
) -> Result<UpsertDailyResult> {
    let slug = slugify_topic(&input.topic);
    let note_id = format!("daily/{}/{}", input.date.trim(), slug);
    let body = format_daily_card_body(&input, &slug);
    let metadata = serde_json::json!({
        "topic": slug,
        "date": input.date,
        "session_id": input.session_id,
        "turn": input.turn,
    })
    .to_string();

    let saved = db.append_or_insert_daily_note(&note_id, &input.title, &body, Some(&metadata))?;

    let mut embedded = false;
    if let Some(client) = dense {
        if let Ok(f16_vec) = client.embed_document_f16(&saved.title, &saved.body).await {
            db.upsert_note_embedding(
                &saved.id,
                client.identity(),
                &saved.title,
                &saved.body,
                &f16_vec,
            )?;
            embedded = true;
        }
    }

    Ok(UpsertDailyResult {
        id: saved.id,
        title: input.title,
        embedded,
    })
}

/// Lightweight provenance check + atomic Dream action commit + embedding + watermark advance.
pub async fn apply_dream_commit(
    db: &Db,
    commit: DreamCommitInput,
    dense: Option<&VoyageClient>,
) -> Result<DreamCommitReport> {
    let mut actions_executed = 0usize;
    let mut actions_failed = 0usize;
    let mut written_note_ids = Vec::new();
    let mut errors = Vec::new();
    let mut verified_sources: HashSet<String> = HashSet::new();

    for mut action in commit.actions {
        let mut valid_sources = Vec::new();
        for src_id in &action.source_daily_ids {
            if db.note_exists(src_id)? {
                valid_sources.push(src_id.clone());
            }
        }
        action.source_daily_ids = valid_sources.clone();

        if action.category.trim().is_empty() {
            action.category = "digest".to_string();
        }
        if !action.target_id.contains('/') {
            action.target_id = format!("digest/{}", slugify_topic(&action.target_id));
        }

        if action.metadata.is_none() {
            action.metadata = Some(
                serde_json::json!({
                    "sources": valid_sources,
                    "op": action.op.as_str(),
                    "rationale": action.rationale,
                })
                .to_string(),
            );
        }

        let f16_vec_opt = if let Some(client) = dense {
            let embed_title = if action.title.trim().is_empty() {
                action.target_id.as_str()
            } else {
                action.title.as_str()
            };
            client
                .embed_document_f16(embed_title, &action.body)
                .await
                .ok()
        } else {
            None
        };

        let embed_ref = dense
            .zip(f16_vec_opt.as_deref())
            .map(|(c, v)| (c.identity(), v));

        match db.apply_dream_action_with_embedding(&action, embed_ref) {
            Ok(res) => {
                actions_executed += 1;
                written_note_ids.push(res.id);
                verified_sources.extend(valid_sources);
            }
            Err(e) => {
                actions_failed += 1;
                errors.push(format!("{}: {e}", action.target_id));
            }
        }
    }

    for s in commit.consolidated_source_ids {
        if db.note_exists(&s)? {
            verified_sources.insert(s);
        }
    }

    let mut consolidated_daily_ids: Vec<String> = verified_sources.into_iter().collect();
    consolidated_daily_ids.sort();
    if !consolidated_daily_ids.is_empty() {
        let refs: Vec<&str> = consolidated_daily_ids.iter().map(String::as_str).collect();
        db.mark_daily_notes_consolidated(&refs, now_unix_secs())?;
    }

    crate::db::release_free_memory();

    Ok(DreamCommitReport {
        actions_executed,
        actions_failed,
        written_note_ids,
        consolidated_daily_ids,
        errors,
    })
}

fn format_daily_card_body(input: &UpsertDailyInput, slug: &str) -> String {
    let mut md = String::new();
    md.push_str("---\n");
    md.push_str(&format!(
        "title: \"{}\"\n",
        input.title.replace('"', "\\\"")
    ));
    md.push_str(&format!("topic: {slug}\n"));
    md.push_str("category: daily\n");
    md.push_str(&format!("date: {}\n", input.date));
    md.push_str(&format!("session_id: {}\n", input.session_id));
    md.push_str(&format!("turn: {}\n", input.turn));
    md.push_str("---\n\n");
    md.push_str(&format!("# {}\n\n", input.title));
    md.push_str("## Summary\n");
    md.push_str(input.summary.trim());
    md.push_str("\n\n## Facts\n");
    for fact in &input.facts {
        let trimmed = fact.trim();
        if !trimmed.is_empty() {
            md.push_str(&format!("- {trimmed}\n"));
        }
    }
    if !input.wikilinks.is_empty() {
        md.push_str("\n## Wikilinks\n");
        for link in &input.wikilinks {
            let clean = link
                .trim()
                .trim_start_matches("[[")
                .trim_end_matches("]]")
                .trim();
            if !clean.is_empty() {
                md.push_str(&format!("- [[{clean}]]\n"));
            }
        }
    }
    md
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn upsert_daily_note_preserves_metadata_in_lexical_mode() {
        let db = Db::open_in_memory().unwrap();
        let res = upsert_daily_note(
            &db,
            UpsertDailyInput {
                date: "2026-05-01".into(),
                topic: "SQLite WAL".into(),
                title: "SQLite WAL setup".into(),
                summary: "Configured WAL".into(),
                facts: vec!["WAL mode enabled".into()],
                wikilinks: vec![],
                session_id: "sess-1".into(),
                turn: 1,
            },
            None,
        )
        .await
        .unwrap();
        assert!(!res.embedded);
        let note = db.get_note(&res.id).unwrap().unwrap();
        let meta: serde_json::Value =
            serde_json::from_str(note.metadata.as_deref().unwrap()).unwrap();
        assert_eq!(meta["topic"], "sqlite-wal");
        assert_eq!(meta["session_id"], "sess-1");
        assert_eq!(meta["turn"], 1);

        // Second turn appends body and updates metadata in lexical-only mode.
        upsert_daily_note(
            &db,
            UpsertDailyInput {
                date: "2026-05-01".into(),
                topic: "SQLite WAL".into(),
                title: "SQLite WAL setup".into(),
                summary: "Added busy timeout".into(),
                facts: vec!["Busy timeout 5000ms".into()],
                wikilinks: vec![],
                session_id: "sess-1".into(),
                turn: 2,
            },
            None,
        )
        .await
        .unwrap();
        let updated = db.get_note(&res.id).unwrap().unwrap();
        assert!(updated.body.contains("WAL mode enabled"));
        assert!(updated.body.contains("Busy timeout 5000ms"));
        let meta2: serde_json::Value =
            serde_json::from_str(updated.metadata.as_deref().unwrap()).unwrap();
        assert_eq!(meta2["turn"], 2);
    }
}
