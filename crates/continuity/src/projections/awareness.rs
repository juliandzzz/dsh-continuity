//! Dynamic compact semantic awareness directory and health projection over active notes.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

use crate::error::Result;
use crate::history::types::IndexStatus;
use crate::memory::Db;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AwarenessGroup {
    pub name: String,
    pub note_count: usize,
    pub sample_titles: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MemoryAwarenessManifest {
    pub groups: Vec<AwarenessGroup>,
    pub total_active_notes: usize,
    pub total_digests: usize,
    pub markdown: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HealthReport {
    pub status: &'static str,
    pub db_path: String,
    pub db_size_bytes: u64,
    pub retrieval: &'static str,
    pub dense_configured: bool,
    pub dense_ready: bool,
    pub active_notes: usize,
    pub daily_notes: usize,
    pub digest_notes: usize,
    pub unconsolidated_daily_count: usize,
    pub history: IndexStatus,
}

pub fn build_awareness(db: &Db) -> Result<MemoryAwarenessManifest> {
    let active_summaries = db.list_active_notes()?;
    let total_active_notes = active_summaries.len();

    let mut total_digests = 0usize;
    let mut grouped: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for summary in &active_summaries {
        if summary.category == "digest" || summary.id.starts_with("digest/") {
            total_digests += 1;
            let key = group_key_for_note_id(&summary.id);
            grouped.entry(key).or_default().push(summary.title.clone());
        }
    }

    let mut groups: Vec<AwarenessGroup> = grouped
        .into_iter()
        .map(|(name, mut titles)| {
            let note_count = titles.len();
            titles.truncate(4);
            AwarenessGroup {
                name,
                note_count,
                sample_titles: titles,
            }
        })
        .collect();
    groups.sort_by(|a, b| {
        b.note_count
            .cmp(&a.note_count)
            .then_with(|| a.name.cmp(&b.name))
    });
    groups.truncate(16);

    let markdown = if total_digests == 0 {
        String::new()
    } else {
        let mut lines = Vec::new();
        lines.push("## Durable Memory Index".to_string());
        lines.push(format!(
            "{total_digests} active digests ({total_active_notes} active notes total). Query `memory` before broad filesystem search when relevant:",
        ));
        for g in &groups {
            let samples = g.sample_titles.join("; ");
            lines.push(format!("- **{}** ({}): {}", g.name, g.note_count, samples));
        }
        lines.join("\n")
    };

    Ok(MemoryAwarenessManifest {
        groups,
        total_active_notes,
        total_digests,
        markdown,
    })
}

pub fn build_health_report(
    db: &Db,
    db_path: &Path,
    dense_configured: bool,
    dense_ready: bool,
) -> Result<HealthReport> {
    let db_size_bytes = std::fs::metadata(db_path).map(|m| m.len()).unwrap_or(0);
    let unconsolidated_daily_count = db.count_unconsolidated_daily_notes()?;
    let notes = db.list_active_notes()?;
    let active_notes = notes.len();
    let daily_notes = notes.iter().filter(|n| n.category == "daily").count();
    let digest_notes = notes.iter().filter(|n| n.category == "digest").count();
    let history = {
        let conn = db.lock_conn()?;
        crate::history::index_status(&conn)?
    };

    Ok(HealthReport {
        status: "ok",
        db_path: db_path.to_string_lossy().into_owned(),
        db_size_bytes,
        retrieval: if dense_ready { "hybrid" } else { "lexical" },
        dense_configured,
        dense_ready,
        active_notes,
        daily_notes,
        digest_notes,
        unconsolidated_daily_count,
        history,
    })
}

fn group_key_for_note_id(note_id: &str) -> String {
    let rest = note_id.strip_prefix("digest/").unwrap_or(note_id);
    if let Some((prefix, _)) = rest.split_once('/') {
        if !prefix.is_empty() {
            return prefix.to_string();
        }
    }
    if let Some((prefix, _)) = rest.split_once('-') {
        if prefix.len() >= 3 {
            return prefix.to_string();
        }
    }
    "general".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_dynamic_awareness_from_active_digests_and_excludes_superseded() {
        let db = Db::open_in_memory().unwrap();
        db.save_note(
            "digest/auth-oauth",
            "OAuth token flow",
            "digest",
            "Body",
            None,
        )
        .unwrap();
        db.save_note(
            "digest/auth-refresh",
            "Refresh rotation",
            "digest",
            "Body",
            None,
        )
        .unwrap();
        db.save_note_with_embedding(
            "digest/auth-legacy",
            "Legacy Auth",
            "digest",
            "Old body",
            None,
            "superseded",
            Some("digest/auth-oauth"),
            None,
        )
        .unwrap();
        db.save_note("daily/2026-01-01/temp", "Temp", "daily", "Body", None)
            .unwrap();

        let m = build_awareness(&db).unwrap();
        assert_eq!(m.total_active_notes, 3);
        assert_eq!(m.total_digests, 2);
        assert_eq!(m.groups[0].name, "auth");
        assert_eq!(m.groups[0].note_count, 2);
        assert!(m.markdown.contains("OAuth token flow"));
        assert!(!m.markdown.contains("Legacy Auth"));

        let h = build_health_report(&db, Path::new(":memory:"), false, false).unwrap();
        assert_eq!(h.active_notes, 3);
        assert_eq!(h.digest_notes, 2);
        assert_eq!(h.daily_notes, 1);
    }
}
