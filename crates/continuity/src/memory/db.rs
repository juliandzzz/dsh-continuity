//! SQLite-backed long-term memory store, note persistence, wikilink sync, and Dream mutations.

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use rusqlite::{params, Connection, OptionalExtension};

use super::embedding_cache::DenseVectorCache;
use crate::db::now_unix_secs;
use crate::error::{ContinuityError, Result};
use crate::memory::lifecycle::{
    current_sql_predicate, is_current, parse_frontmatter_lifecycle, sync_body_for_supersession,
    sync_frontmatter, validate_supersession_target, ParsedFrontmatter, SUPERSEDED_STATUS,
};
use crate::memory::models::{DreamAction, NoteDetail, NoteSummary, PutNoteResult};
use crate::memory::wikilinks::extract_wikilinks;
use crate::retrieval::embedding::{
    encode_f16_le, input_hash, semantic_embedding_input, strip_supersession_banner,
};

#[derive(Clone)]
pub struct Db {
    conn: Arc<Mutex<Connection>>,
    pub(super) vector_cache: Arc<DenseVectorCache>,
}

pub(crate) enum NoteWrite<T> {
    Upsert {
        category: T,
        metadata: Option<T>,
        status: T,
        superseded_by: Option<T>,
    },
    CreateDigest,
    EditContent,
}

pub(crate) struct DailyUpsertStored {
    pub id: String,
    pub title: String,
    pub body: String,
}

impl Db {
    pub fn from_shared_conn(conn: Arc<Mutex<Connection>>) -> Self {
        Self {
            conn,
            vector_cache: Arc::new(DenseVectorCache::new()),
        }
    }

    pub fn lock_conn(&self) -> Result<MutexGuard<'_, Connection>> {
        Ok(self.conn.lock()?)
    }

    #[cfg(test)]
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let conn = Connection::open(path)?;
        crate::db::init_unified_schema(&conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            vector_cache: Arc::new(DenseVectorCache::new()),
        })
    }

    #[cfg(test)]
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        crate::db::init_unified_schema(&conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            vector_cache: Arc::new(DenseVectorCache::new()),
        })
    }

    /// Creates a transactionally consistent, vacuumed backup of the database at `backup_path`.
    pub fn create_backup<P: AsRef<Path>>(&self, backup_path: P) -> Result<()> {
        let p = backup_path
            .as_ref()
            .to_str()
            .ok_or_else(|| ContinuityError::InvalidInput("invalid backup path".to_string()))?;
        let conn = self.lock_conn()?;
        conn.execute("VACUUM INTO ?1", params![p])?;
        Ok(())
    }

    pub fn invalidate_vector_cache(&self) {
        self.vector_cache.invalidate();
    }

    pub fn note_exists(&self, note_id: &str) -> Result<bool> {
        let conn = self.lock_conn()?;
        let exists = conn
            .query_row(
                "SELECT 1 FROM notes WHERE id = ?1",
                params![note_id],
                |_| Ok(()),
            )
            .optional()?
            .is_some();
        Ok(exists)
    }

    pub fn set_embedding_space_metadata(
        &self,
        provider: &str,
        model: &str,
        dimension: usize,
        status: &str,
    ) -> Result<()> {
        let model_id = format!("{provider}:{model}:{dimension}");
        let now = now_unix_secs();
        let conn = self.lock_conn()?;
        let tx = conn.unchecked_transaction()?;
        write_embedding_meta_tx(&tx, provider, model, &model_id, dimension, status, now)?;
        tx.commit()?;
        Ok(())
    }

    /// Checks if the database's embedding space is marked ready and matches the expected `model_id`.
    ///
    /// Refuses semantically invalid dense search when the database contains older or incompatible vectors.
    pub fn is_embedding_space_ready(&self, expected_model_id: &str) -> Result<bool> {
        let conn = self.lock_conn()?;
        let status: Option<String> = conn
            .query_row(
                "SELECT value FROM embedding_meta WHERE key = 'status'",
                [],
                |row| row.get(0),
            )
            .optional()?;
        if status.as_deref() != Some("ready") {
            return Ok(false);
        }

        let model_id: Option<String> = conn
            .query_row(
                "SELECT value FROM embedding_meta WHERE key = 'model_id'",
                [],
                |row| row.get(0),
            )
            .optional()?;
        Ok(model_id.as_deref() == Some(expected_model_id))
    }

    pub fn list_notes(&self, category: Option<&str>) -> Result<Vec<NoteSummary>> {
        let conn = self.lock_conn()?;
        let cat_filter = category
            .map(|c| c.trim().to_lowercase())
            .filter(|c| !c.is_empty() && c != "all");
        let mut stmt = conn.prepare(
            "SELECT id, category, title, updated_at
             FROM notes
             WHERE (?1 IS NULL OR category = ?1)
             ORDER BY updated_at DESC",
        )?;
        let summaries = stmt
            .query_map(params![cat_filter], row_to_note_summary)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(summaries)
    }

    /// List all non-superseded notes ordered by `updated_at DESC`.
    pub fn list_active_notes(&self) -> Result<Vec<NoteSummary>> {
        let conn = self.lock_conn()?;
        let sql = format!(
            "SELECT id, category, title, updated_at
             FROM notes
             WHERE {}
             ORDER BY updated_at DESC",
            current_sql_predicate("notes")
        );
        let mut stmt = conn.prepare(&sql)?;
        let summaries = stmt
            .query_map([], row_to_note_summary)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(summaries)
    }

    pub fn get_note(&self, note_id: &str) -> Result<Option<NoteDetail>> {
        let conn = self.lock_conn()?;
        let sql = format!("SELECT {NOTE_DETAIL_COLUMNS} FROM notes WHERE id = ?1");
        let Some(mut detail) = conn
            .query_row(&sql, params![note_id], |row| {
                row_to_note_detail(row, Vec::new())
            })
            .optional()?
        else {
            return Ok(None);
        };

        let mut bl_stmt = conn
            .prepare("SELECT source_id FROM links WHERE target_id = ?1 ORDER BY source_id ASC")?;
        detail.backlinks = bl_stmt
            .query_map(params![note_id], |r| r.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(Some(detail))
    }

    #[cfg(test)]
    pub fn save_note(
        &self,
        note_id: &str,
        title: &str,
        category: &str,
        body: &str,
        metadata: Option<&str>,
    ) -> Result<PutNoteResult> {
        self.save_note_with_embedding(
            note_id, title, category, body, metadata, "active", None, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn save_note_with_embedding(
        &self,
        note_id: &str,
        title: &str,
        category: &str,
        body: &str,
        metadata: Option<&str>,
        status: &str,
        superseded_by: Option<&str>,
        embedding: Option<(&str, &[u16])>,
    ) -> Result<PutNoteResult> {
        match self.write_note(
            note_id,
            title,
            body,
            NoteWrite::Upsert {
                category,
                metadata,
                status,
                superseded_by,
            },
            embedding,
        )? {
            Some(res) => Ok(res),
            None => Err(ContinuityError::Other(
                "upsert unexpectedly returned no result".to_string(),
            )),
        }
    }

    pub fn upsert_note_embedding(
        &self,
        note_id: &str,
        model_id: &str,
        title: &str,
        body: &str,
        vec: &[u16],
    ) -> Result<()> {
        let conn = self.lock_conn()?;
        upsert_note_embedding_tx(&conn, note_id, model_id, title, body, vec, now_unix_secs())?;
        self.vector_cache.invalidate();
        Ok(())
    }

    pub fn apply_dream_action_with_embedding(
        &self,
        action: &DreamAction,
        embedding: Option<(&str, &[u16])>,
    ) -> Result<PutNoteResult> {
        if action.target_id.trim().is_empty() {
            return Err(ContinuityError::InvalidInput(
                "action.target_id cannot be empty".to_string(),
            ));
        }

        let mut conn = self.lock_conn()?;
        let now = now_unix_secs();
        let wikilinks = extract_wikilinks(&action.body);
        let effective_title = resolve_title(&action.title, &action.body, &action.target_id);

        let tx = conn.transaction()?;
        persist_dream_target_tx(&tx, action, &effective_title, now)?;
        sync_note_embedding_tx(
            &tx,
            &action.target_id,
            &effective_title,
            &action.body,
            embedding,
            true,
            now,
        )?;
        sync_links_tx(&tx, &action.target_id, &wikilinks)?;
        supersede_legacy_notes_tx(&tx, &action.target_id, &action.supersedes, now)?;
        tx.commit()?;
        self.vector_cache.invalidate();

        Ok(PutNoteResult {
            ok: true,
            id: action.target_id.clone(),
            wikilinks,
        })
    }

    pub fn delete_note(&self, note_id: &str) -> Result<bool> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM links WHERE source_id = ?1 OR target_id = ?2",
            params![note_id, note_id],
        )?;
        tx.execute(
            "DELETE FROM note_embeddings WHERE note_id = ?1",
            params![note_id],
        )?;
        let affected = tx.execute("DELETE FROM notes WHERE id = ?1", params![note_id])?;
        tx.commit()?;
        self.vector_cache.invalidate();
        Ok(affected > 0)
    }

    pub fn get_notes_by_prefix(&self, prefix: &str) -> Result<Vec<NoteDetail>> {
        let conn = self.lock_conn()?;
        let escaped = prefix
            .replace('\\', "\\\\")
            .replace('%', "\\%")
            .replace('_', "\\_");
        let pattern = format!("{escaped}%");
        let sql = format!(
            "SELECT {NOTE_DETAIL_COLUMNS}
             FROM notes
             WHERE id LIKE ?1 ESCAPE '\\'
             ORDER BY updated_at DESC"
        );
        let mut stmt = conn.prepare(&sql)?;
        let notes = stmt
            .query_map(params![pattern], |row| row_to_note_detail(row, Vec::new()))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(notes)
    }

    /// Count dream sources that have not been integrated yet.
    pub fn count_unconsolidated_daily_notes(&self) -> Result<usize> {
        let conn = self.lock_conn()?;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM notes WHERE category = 'daily' AND consolidated_at IS NULL",
            [],
            |row| row.get(0),
        )?;
        Ok(count as usize)
    }

    /// Dream sources that have not been integrated yet.
    ///
    /// `consolidated_at` is a first-class column, so a later write that replaces
    /// a note's `metadata` wholesale cannot drop the settlement watermark.
    pub fn get_unconsolidated_daily_notes(&self) -> Result<Vec<NoteDetail>> {
        let conn = self.lock_conn()?;
        let sql = format!(
            "SELECT {NOTE_DETAIL_COLUMNS}
             FROM notes
             WHERE category = 'daily'
               AND consolidated_at IS NULL
             ORDER BY created_at ASC, rowid ASC"
        );
        let mut stmt = conn.prepare(&sql)?;
        let notes = stmt
            .query_map([], |row| row_to_note_detail(row, Vec::new()))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(notes)
    }

    /// Record the settlement watermark for successfully integrated Dream sources.
    ///
    /// This is the settlement writer of `consolidated_at`; keeping it out of
    /// `metadata` is what makes the watermark survive a later turn's metadata save.
    /// Meaningful daily content mutations invalidate the watermark back to NULL.
    pub fn mark_daily_notes_consolidated(&self, ids: &[&str], timestamp: i64) -> Result<()> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "UPDATE notes
                 SET consolidated_at = ?1
                 WHERE id = ?2",
            )?;
            for id in ids {
                stmt.execute(params![timestamp, id])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Persist a note according to `operation`. Returns `Ok(None)` only when
    /// `NoteWrite::EditContent` targets a non-existent note.
    pub(crate) fn write_note<T: AsRef<str>>(
        &self,
        note_id: &str,
        title: &str,
        body: &str,
        operation: NoteWrite<T>,
        embedding: Option<(&str, &[u16])>,
    ) -> Result<Option<PutNoteResult>> {
        let mut conn = self.lock_conn()?;
        let now = now_unix_secs();
        let wikilinks = extract_wikilinks(body);
        let effective_title = resolve_title(title, body, note_id);

        let tx = conn.transaction()?;

        // A manual create always takes the INSERT path, even if its generated id collides.
        let existing = if matches!(&operation, NoteWrite::CreateDigest) {
            None
        } else {
            load_stored_note_tx(&tx, note_id)?
        };

        let (category, metadata, status, superseded_by) = match &operation {
            NoteWrite::Upsert {
                category,
                metadata,
                status,
                superseded_by,
            } => (
                category.as_ref(),
                metadata.as_ref().map(AsRef::as_ref),
                status.as_ref(),
                superseded_by.as_ref().map(AsRef::as_ref),
            ),
            NoteWrite::CreateDigest => ("digest", None, "active", None),
            NoteWrite::EditContent => {
                let Some(note) = existing.as_ref() else {
                    return Ok(None);
                };
                (
                    note.category.as_str(),
                    note.metadata.as_deref(),
                    "active",
                    None,
                )
            }
        };

        let parsed_fm = parse_frontmatter_lifecycle(body);
        let (effective_status, effective_superseded_by) =
            resolve_note_lifecycle(existing.as_ref(), status, superseded_by, parsed_fm.as_ref());

        if effective_status == SUPERSEDED_STATUS {
            if let Some(target) = effective_superseded_by {
                validate_supersession_target(note_id, target, &tx)?;
            }
        }
        if category == "daily" || note_id.starts_with("daily/") {
            validate_daily_wikilinks_tx(&tx, note_id, &wikilinks)?;
        }

        let effective_body = if parsed_fm.is_some() {
            sync_frontmatter(body, effective_status, effective_superseded_by)
        } else {
            body.to_string()
        };

        let should_delete_embedding = persist_note_row_tx(
            &tx,
            note_id,
            category,
            &effective_title,
            &effective_body,
            metadata,
            effective_status,
            effective_superseded_by,
            now,
            existing.as_ref(),
        )?;
        sync_note_embedding_tx(
            &tx,
            note_id,
            &effective_title,
            &effective_body,
            embedding,
            should_delete_embedding,
            now,
        )?;
        sync_links_tx(&tx, note_id, &wikilinks)?;
        tx.commit()?;
        self.vector_cache.invalidate();

        Ok(Some(PutNoteResult {
            ok: true,
            id: note_id.to_string(),
            wikilinks,
        }))
    }

    pub(crate) fn append_or_insert_daily_note(
        &self,
        note_id: &str,
        title: &str,
        turn_chunk: &str,
        metadata: Option<&str>,
    ) -> Result<DailyUpsertStored> {
        let mut conn = self.lock_conn()?;
        let now = now_unix_secs();
        let tx = conn.transaction()?;

        let existing: Option<(String, String)> = tx
            .query_row(
                "SELECT title, body FROM notes WHERE id = ?1",
                params![note_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;

        let turn_trimmed = turn_chunk.trim();
        let (effective_title, new_body, existed) = match existing {
            Some((prev_title, prev_body)) => {
                let body = if prev_body.trim().is_empty() {
                    turn_trimmed.to_string()
                } else if turn_trimmed.is_empty() {
                    prev_body
                } else {
                    format!("{}\n\n{}", prev_body.trim_end(), turn_trimmed)
                };
                (prev_title, body, true)
            }
            None => (title.to_string(), turn_trimmed.to_string(), false),
        };

        let wikilinks = extract_wikilinks(&new_body);
        validate_daily_wikilinks_tx(&tx, note_id, &wikilinks)?;

        if existed {
            // Invariant: A daily note requires consolidation iff its current meaningful
            // content has not yet been successfully consolidated. Appending new content
            // invalidates any prior consolidation watermark.
            if !turn_trimmed.is_empty() {
                tx.execute(
                    "UPDATE notes SET body = ?1, metadata = COALESCE(?2, metadata), updated_at = ?3, consolidated_at = NULL WHERE id = ?4",
                    params![new_body, metadata, now, note_id],
                )?;
            } else {
                tx.execute(
                    "UPDATE notes SET body = ?1, metadata = COALESCE(?2, metadata), updated_at = ?3 WHERE id = ?4",
                    params![new_body, metadata, now, note_id],
                )?;
            }
        } else {
            tx.execute(
                "INSERT INTO notes (id, category, title, body, metadata, status, superseded_by, created_at, updated_at) VALUES (?1, 'daily', ?2, ?3, ?4, 'active', NULL, ?5, ?6)",
                params![note_id, effective_title, new_body, metadata, now, now],
            )?;
        }
        tx.execute(
            "DELETE FROM note_embeddings WHERE note_id = ?1",
            params![note_id],
        )?;

        sync_links_tx(&tx, note_id, &wikilinks)?;
        tx.commit()?;
        self.vector_cache.invalidate();

        Ok(DailyUpsertStored {
            id: note_id.to_string(),
            title: effective_title,
            body: new_body,
        })
    }
}

pub(super) fn upsert_note_embedding_tx(
    tx: &Connection,
    note_id: &str,
    model_id: &str,
    title: &str,
    body: &str,
    vec: &[u16],
    now: i64,
) -> rusqlite::Result<()> {
    let input = semantic_embedding_input(title, body);
    let hash = input_hash(&input);
    let blob = encode_f16_le(vec);
    tx.execute(
        "INSERT INTO note_embeddings (note_id, model_id, dim, input_hash, vec, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT(note_id) DO UPDATE SET
             model_id   = excluded.model_id,
             dim        = excluded.dim,
             input_hash = excluded.input_hash,
             vec        = excluded.vec,
             updated_at = excluded.updated_at",
        params![note_id, model_id, vec.len() as i64, hash, blob, now],
    )?;
    Ok(())
}

pub(super) fn write_embedding_meta_tx(
    tx: &Connection,
    provider: &str,
    model: &str,
    model_id: &str,
    dimension: usize,
    status: &str,
    now: i64,
) -> rusqlite::Result<()> {
    let dim_str = dimension.to_string();
    let now_str = now.to_string();
    let entries = [
        ("provider", provider),
        ("model", model),
        ("model_id", model_id),
        ("dimension", dim_str.as_str()),
        ("status", status),
        ("migrated_at", now_str.as_str()),
    ];
    let mut stmt = tx.prepare(
        "INSERT INTO embedding_meta (key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
    )?;
    for (key, value) in entries {
        stmt.execute(params![key, value])?;
    }
    Ok(())
}

const NOTE_DETAIL_COLUMNS: &str =
    "id, category, title, body, metadata, status, superseded_by, created_at, updated_at";

struct StoredNote {
    status: String,
    superseded_by: Option<String>,
    title: String,
    body: String,
    category: String,
    metadata: Option<String>,
}

fn row_to_note_summary(row: &rusqlite::Row<'_>) -> rusqlite::Result<NoteSummary> {
    Ok(NoteSummary {
        id: row.get(0)?,
        category: row.get(1)?,
        title: row.get(2)?,
        updated_at: row.get(3)?,
    })
}

fn row_to_note_detail(
    row: &rusqlite::Row<'_>,
    backlinks: Vec<String>,
) -> rusqlite::Result<NoteDetail> {
    let body: String = row.get(3)?;
    let wikilinks = extract_wikilinks(&body);
    Ok(NoteDetail {
        id: row.get(0)?,
        category: row.get(1)?,
        title: row.get(2)?,
        body,
        metadata: row.get(4)?,
        status: row.get(5)?,
        superseded_by: row.get(6)?,
        created_at: row.get(7)?,
        updated_at: row.get(8)?,
        backlinks,
        wikilinks,
    })
}

fn resolve_title(title: &str, body: &str, fallback_id: &str) -> String {
    let trimmed = title.trim();
    if !trimmed.is_empty() {
        return trimmed.to_string();
    }
    body.lines()
        .find_map(|l| l.strip_prefix("# "))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_id)
        .to_string()
}

fn load_stored_note_tx(tx: &Connection, note_id: &str) -> rusqlite::Result<Option<StoredNote>> {
    tx.query_row(
        "SELECT status, superseded_by, title, body, category, metadata FROM notes WHERE id = ?1",
        params![note_id],
        |row| {
            Ok(StoredNote {
                status: row.get(0)?,
                superseded_by: row.get(1)?,
                title: row.get(2)?,
                body: row.get(3)?,
                category: row.get(4)?,
                metadata: row.get(5)?,
            })
        },
    )
    .optional()
}

fn resolve_note_lifecycle<'a>(
    existing: Option<&'a StoredNote>,
    status: &'a str,
    superseded_by: Option<&'a str>,
    parsed_fm: Option<&'a ParsedFrontmatter>,
) -> (&'a str, Option<&'a str>) {
    let (fm_status, fm_superseded_by) = match parsed_fm {
        Some(fm) => (fm.status.as_deref(), fm.superseded_by.as_deref()),
        None => (None, None),
    };

    if let Some(note) = existing {
        let existing_is_superseded = !is_current(&note.status);
        let eff_status = if status == "active" && existing_is_superseded {
            note.status.as_str()
        } else if status == "active" && fm_status == Some(SUPERSEDED_STATUS) {
            SUPERSEDED_STATUS
        } else {
            status
        };
        let eff_superseded_by = if eff_status == SUPERSEDED_STATUS {
            if let Some(sb) = superseded_by {
                Some(sb)
            } else if existing_is_superseded && note.superseded_by.is_some() {
                note.superseded_by.as_deref()
            } else {
                fm_superseded_by
            }
        } else {
            None
        };
        (eff_status, eff_superseded_by)
    } else {
        let eff_status = if status == "active" && fm_status == Some(SUPERSEDED_STATUS) {
            SUPERSEDED_STATUS
        } else {
            status
        };
        let eff_superseded_by = if eff_status == SUPERSEDED_STATUS {
            superseded_by.or(fm_superseded_by)
        } else {
            None
        };
        (eff_status, eff_superseded_by)
    }
}

fn validate_daily_wikilinks_tx(tx: &Connection, note_id: &str, wikilinks: &[String]) -> Result<()> {
    for target in wikilinks {
        if target == note_id {
            continue;
        }
        let exists = tx
            .query_row("SELECT 1 FROM notes WHERE id = ?1", params![target], |_| {
                Ok(())
            })
            .optional()?
            .is_some();
        if !exists {
            return Err(ContinuityError::InvalidInput(format!(
                "cannot persist daily note '{note_id}': wikilink target '{target}' does not exist"
            )));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn persist_note_row_tx(
    tx: &Connection,
    note_id: &str,
    category: &str,
    effective_title: &str,
    effective_body: &str,
    metadata: Option<&str>,
    effective_status: &str,
    effective_superseded_by: Option<&str>,
    now: i64,
    existing: Option<&StoredNote>,
) -> rusqlite::Result<bool> {
    if let Some(note) = existing {
        let text_changed = effective_title != note.title
            || strip_supersession_banner(effective_body) != strip_supersession_banner(&note.body);
        // Invariant: A daily note requires consolidation iff its current meaningful
        // content has not yet been successfully consolidated. Mutating title or
        // body invalidates any prior consolidation watermark, while metadata-only
        // or presentation-only changes leave it intact.
        if category == "daily" && text_changed {
            tx.execute(
                "UPDATE notes SET title = ?1, category = ?2, body = ?3, metadata = ?4, status = ?5, superseded_by = ?6, updated_at = ?7, consolidated_at = NULL WHERE id = ?8",
                params![effective_title, category, effective_body, metadata, effective_status, effective_superseded_by, now, note_id],
            )?;
        } else {
            tx.execute(
                "UPDATE notes SET title = ?1, category = ?2, body = ?3, metadata = ?4, status = ?5, superseded_by = ?6, updated_at = ?7 WHERE id = ?8",
                params![effective_title, category, effective_body, metadata, effective_status, effective_superseded_by, now, note_id],
            )?;
        }
        Ok(text_changed)
    } else {
        tx.execute(
            "INSERT INTO notes (id, category, title, body, metadata, status, superseded_by, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![note_id, category, effective_title, effective_body, metadata, effective_status, effective_superseded_by, now, now],
        )?;
        Ok(true)
    }
}

fn sync_note_embedding_tx(
    tx: &Connection,
    note_id: &str,
    title: &str,
    body: &str,
    embedding: Option<(&str, &[u16])>,
    delete_when_absent: bool,
    now: i64,
) -> rusqlite::Result<()> {
    if let Some((model_id, vec)) = embedding {
        upsert_note_embedding_tx(tx, note_id, model_id, title, body, vec, now)?;
    } else if delete_when_absent {
        tx.execute(
            "DELETE FROM note_embeddings WHERE note_id = ?1",
            params![note_id],
        )?;
    }
    Ok(())
}

fn sync_links_tx(conn: &Connection, source_id: &str, wikilinks: &[String]) -> rusqlite::Result<()> {
    conn.execute("DELETE FROM links WHERE source_id = ?1", params![source_id])?;
    for target in wikilinks {
        conn.execute(
            "INSERT OR IGNORE INTO links (source_id, target_id) VALUES (?1, ?2)",
            params![source_id, target],
        )?;
    }
    Ok(())
}

fn persist_dream_target_tx(
    tx: &Connection,
    action: &DreamAction,
    effective_title: &str,
    now: i64,
) -> Result<()> {
    let existing_status: Option<String> = tx
        .query_row(
            "SELECT status FROM notes WHERE id = ?1",
            params![&action.target_id],
            |row| row.get(0),
        )
        .optional()?;

    // Temporal-validity invariant: supersession is a one-way transition for
    // ordinary Dream integration. No `DreamOperationType` means "reactivate",
    // and the statement below writes `status = 'active', superseded_by = NULL`
    // unconditionally, so a superseded target must fail explicitly here
    // rather than silently re-enter the current timeline. This mirrors the
    // refusal already enforced by `write_note`.
    if existing_status
        .as_deref()
        .is_some_and(|status| !is_current(status))
    {
        return Err(ContinuityError::InvalidInput(format!(
            "cannot apply dream action to superseded note '{}'",
            action.target_id
        )));
    }

    if existing_status.is_some() {
        if let Some(ref meta) = action.metadata {
            tx.execute(
                "UPDATE notes SET title = ?1, category = ?2, body = ?3, metadata = ?4, status = 'active', superseded_by = NULL, updated_at = ?5 WHERE id = ?6",
                params![effective_title, action.category, action.body, meta, now, action.target_id],
            )?;
        } else {
            tx.execute(
                "UPDATE notes SET title = ?1, category = ?2, body = ?3, status = 'active', superseded_by = NULL, updated_at = ?4 WHERE id = ?5",
                params![effective_title, action.category, action.body, now, action.target_id],
            )?;
        }
    } else {
        tx.execute(
            "INSERT INTO notes (id, category, title, body, metadata, status, superseded_by, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, 'active', NULL, ?6, ?7)",
            params![action.target_id, action.category, effective_title, action.body, action.metadata, now, now],
        )?;
    }
    Ok(())
}

fn supersede_legacy_notes_tx(
    tx: &Connection,
    target_id: &str,
    supersedes: &[String],
    now: i64,
) -> Result<()> {
    for legacy_id in supersedes {
        let legacy_id = legacy_id.trim();
        if legacy_id.is_empty() || legacy_id == target_id {
            continue;
        }

        validate_supersession_target(legacy_id, target_id, tx)?;

        let legacy_body: Option<String> = tx
            .query_row(
                "SELECT body FROM notes WHERE id = ?1",
                params![legacy_id],
                |row| row.get(0),
            )
            .optional()?;

        if let Some(old_body) = legacy_body {
            let updated_body = sync_body_for_supersession(&old_body, target_id);
            let legacy_wikilinks = extract_wikilinks(&updated_body);

            tx.execute(
                &format!(
                    "UPDATE notes SET body = ?1, status = '{SUPERSEDED_STATUS}', superseded_by = ?2, updated_at = ?3 WHERE id = ?4"
                ),
                params![updated_body, target_id, now, legacy_id],
            )?;

            sync_links_tx(tx, legacy_id, &legacy_wikilinks)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_notes_by_prefix_escapes_like_wildcards() {
        let db = Db::open_in_memory().unwrap();
        db.save_note("daily/2026_01/a", "Underscore", "daily", "body", None)
            .unwrap();
        db.save_note("daily/2026X01/b", "WildcardX", "daily", "body", None)
            .unwrap();
        db.save_note("notes/100%/exact", "Percent", "digest", "body", None)
            .unwrap();
        db.save_note("notes/100abc/extra", "Extra", "digest", "body", None)
            .unwrap();

        let underscore = db.get_notes_by_prefix("daily/2026_01/").unwrap();
        assert_eq!(underscore.len(), 1);
        assert_eq!(underscore[0].id, "daily/2026_01/a");

        let percent = db.get_notes_by_prefix("notes/100%/").unwrap();
        assert_eq!(percent.len(), 1);
        assert_eq!(percent[0].id, "notes/100%/exact");
    }
}
