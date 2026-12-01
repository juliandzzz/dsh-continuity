//! Restartable, atomic Voyage AI embedding migration with staging verification and cutover.

use rusqlite::{params, OptionalExtension};
use std::time::Instant;

use super::db::{write_embedding_meta_tx, Db};
use crate::db::now_unix_secs;
use crate::error::{ContinuityError, Result};
use crate::retrieval::embedding::{encode_f16_le, input_hash, semantic_embedding_input};
use crate::retrieval::simd::f32_to_f16;
use crate::retrieval::voyage::{validate_embedding_vector, EmbeddingProvider};

#[derive(Debug, Clone, Default)]
pub struct MigrationStats {
    pub total_notes: usize,
    pub already_staged: usize,
    pub newly_embedded: usize,
    pub batches_sent: usize,
    pub elapsed_ms: u128,
}

/// Runs a production-safe, atomic re-embedding migration.
///
/// Guarantees:
/// 1. Reads canonical text representation (`semantic_embedding_input`).
/// 2. Bounded batch embedding using `provider.embed_documents` (`input_type="document"`).
/// 3. Validates dimensionality and finite floats (no NaN/Inf).
/// 4. Writes into `note_embeddings_staging` in bounded transactions.
/// 5. Restartable / idempotent: skips notes already staged with matching hash.
/// 6. Atomic cutover: renames existing table to `note_embeddings_backup` and marks
///    `embedding_meta` status to `ready` in a single transaction only after ALL notes succeed.
/// 7. A partial or interrupted migration is never queryable as a valid Voyage vector space.
impl Db {
    pub async fn migrate_embeddings_to_voyage<P: EmbeddingProvider>(
        &self,
        provider: &P,
        batch_size: usize,
        mut progress_callback: Option<Box<dyn FnMut(usize, usize) + Send>>,
    ) -> Result<MigrationStats> {
        let t0 = Instant::now();
        let expected_model_id = provider.model_id();
        let expected_dim = provider.dimension();
        let expected_blob_len = (expected_dim * 2) as i64;
        let batch_size = batch_size.clamp(1, 128);

        self.ensure_staging_table()?;
        let all_notes = self.load_all_notes_for_migration()?;
        let total_notes = all_notes.len();
        if total_notes == 0 {
            self.set_embedding_space_metadata(
                "voyage",
                provider.model_name(),
                expected_dim,
                "ready",
            )?;
            return Ok(MigrationStats {
                elapsed_ms: t0.elapsed().as_millis(),
                ..MigrationStats::default()
            });
        }

        if self.is_embedding_space_ready(expected_model_id)?
            && self.all_live_embeddings_match(
                &all_notes,
                expected_model_id,
                expected_dim,
                expected_blob_len,
            )?
        {
            if let Some(ref mut cb) = progress_callback {
                cb(total_notes, total_notes);
            }
            return Ok(MigrationStats {
                total_notes,
                already_staged: total_notes,
                newly_embedded: 0,
                batches_sent: 0,
                elapsed_ms: t0.elapsed().as_millis(),
            });
        }

        let (already_staged_count, notes_to_embed) = self.seed_staging_and_partition_notes(
            all_notes,
            expected_model_id,
            expected_dim,
            expected_blob_len,
        )?;
        if let Some(ref mut cb) = progress_callback {
            cb(already_staged_count, total_notes);
        }

        let (newly_embedded, batches_sent) = self
            .embed_and_stage_batches(
                provider,
                &notes_to_embed,
                batch_size,
                already_staged_count,
                total_notes,
                progress_callback.as_mut(),
            )
            .await?;

        self.verify_and_cutover_staging(
            provider.model_name(),
            expected_model_id,
            expected_dim,
            expected_blob_len,
            total_notes,
        )?;
        self.invalidate_vector_cache();

        Ok(MigrationStats {
            total_notes,
            already_staged: already_staged_count,
            newly_embedded,
            batches_sent,
            elapsed_ms: t0.elapsed().as_millis(),
        })
    }

    fn ensure_staging_table(&self) -> Result<()> {
        let conn = self.lock_conn()?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS note_embeddings_staging (
                 note_id    TEXT PRIMARY KEY,
                 model_id   TEXT NOT NULL,
                 dim        INTEGER NOT NULL,
                 input_hash TEXT NOT NULL,
                 vec        BLOB NOT NULL,
                 updated_at INTEGER NOT NULL
             ) STRICT;",
        )?;
        Ok(())
    }

    fn load_all_notes_for_migration(&self) -> Result<Vec<NoteRecord>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare("SELECT id, title, body FROM notes ORDER BY rowid ASC")?;
        let notes = stmt
            .query_map([], |row| {
                Ok(NoteRecord {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    body: row.get(2)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(notes)
    }

    fn all_live_embeddings_match(
        &self,
        all_notes: &[NoteRecord],
        expected_model_id: &str,
        expected_dim: usize,
        expected_blob_len: i64,
    ) -> Result<bool> {
        let conn = self.lock_conn()?;
        let mut check_stmt = conn.prepare(
            "SELECT e.input_hash FROM notes n
             JOIN note_embeddings e ON e.note_id = n.id AND e.model_id = ?1 AND e.dim = ?2 AND LENGTH(e.vec) = ?3
             WHERE n.id = ?4",
        )?;
        for note in all_notes {
            let expected_hash = input_hash(&semantic_embedding_input(&note.title, &note.body));
            let stored: Option<String> = check_stmt
                .query_row(
                    params![
                        expected_model_id,
                        expected_dim as i64,
                        expected_blob_len,
                        &note.id
                    ],
                    |r| r.get(0),
                )
                .optional()?;
            if stored.as_deref() != Some(&expected_hash) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn seed_staging_and_partition_notes(
        &self,
        all_notes: Vec<NoteRecord>,
        expected_model_id: &str,
        expected_dim: usize,
        expected_blob_len: i64,
    ) -> Result<(usize, Vec<PendingEmbedding>)> {
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT OR IGNORE INTO note_embeddings_staging (note_id, model_id, dim, input_hash, vec, updated_at)
             SELECT e.note_id, e.model_id, e.dim, e.input_hash, e.vec, e.updated_at
             FROM note_embeddings e
             JOIN notes n ON n.id = e.note_id
             WHERE e.model_id = ?1 AND e.dim = ?2 AND LENGTH(e.vec) = ?3",
            params![expected_model_id, expected_dim as i64, expected_blob_len],
        )?;

        let mut check_stmt = conn.prepare(
            "SELECT input_hash FROM note_embeddings_staging WHERE note_id = ?1 AND model_id = ?2 AND dim = ?3 AND LENGTH(vec) = ?4",
        )?;
        let mut notes_to_embed = Vec::new();
        let mut already_staged_count = 0;

        for note in all_notes {
            let input = semantic_embedding_input(&note.title, &note.body);
            let hash = input_hash(&input);
            let existing_hash: Option<String> = check_stmt
                .query_row(
                    params![
                        &note.id,
                        expected_model_id,
                        expected_dim as i64,
                        expected_blob_len
                    ],
                    |r| r.get(0),
                )
                .optional()?;
            if existing_hash.as_deref() == Some(&hash) {
                already_staged_count += 1;
            } else {
                notes_to_embed.push(PendingEmbedding {
                    id: note.id,
                    input,
                    hash,
                });
            }
        }
        Ok((already_staged_count, notes_to_embed))
    }

    async fn embed_and_stage_batches<P: EmbeddingProvider>(
        &self,
        provider: &P,
        notes_to_embed: &[PendingEmbedding],
        batch_size: usize,
        already_staged_count: usize,
        total_notes: usize,
        mut progress_callback: Option<&mut Box<dyn FnMut(usize, usize) + Send>>,
    ) -> Result<(usize, usize)> {
        let expected_model_id = provider.model_id();
        let expected_dim = provider.dimension();
        let mut newly_embedded = 0;
        let mut batches_sent = 0;
        let mut processed_so_far = already_staged_count;

        for chunk in notes_to_embed.chunks(batch_size) {
            let texts: Vec<String> = chunk.iter().map(|item| item.input.clone()).collect();
            let vectors = provider.embed_documents(&texts).await?;
            if vectors.len() != chunk.len() {
                return Err(ContinuityError::Http(format!(
                    "Voyage embedding count mismatch: sent {}, received {}",
                    chunk.len(),
                    vectors.len()
                )));
            }

            let mut staged_rows = Vec::with_capacity(chunk.len());
            for (item, f32_vec) in chunk.iter().zip(vectors) {
                validate_embedding_vector(&f32_vec, expected_dim, "document")?;
                let u16_vec: Vec<u16> = f32_vec.into_iter().map(f32_to_f16).collect();
                staged_rows.push((
                    item.id.as_str(),
                    item.hash.as_str(),
                    encode_f16_le(&u16_vec),
                ));
            }

            self.write_staged_embedding_batch(expected_model_id, expected_dim, &staged_rows)?;
            newly_embedded += chunk.len();
            batches_sent += 1;
            processed_so_far += chunk.len();

            if let Some(ref mut cb) = progress_callback {
                cb(processed_so_far, total_notes);
            }
        }
        Ok((newly_embedded, batches_sent))
    }
    fn write_staged_embedding_batch(
        &self,
        expected_model_id: &str,
        expected_dim: usize,
        staged_rows: &[(&str, &str, Vec<u8>)],
    ) -> Result<()> {
        let now = now_unix_secs();
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        {
            let mut upsert = tx.prepare(
                "INSERT INTO note_embeddings_staging (note_id, model_id, dim, input_hash, vec, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(note_id) DO UPDATE SET
                     model_id   = excluded.model_id,
                     dim        = excluded.dim,
                     input_hash = excluded.input_hash,
                     vec        = excluded.vec,
                     updated_at = excluded.updated_at",
            )?;
            for (note_id, hash, blob) in staged_rows {
                upsert.execute(params![
                    note_id,
                    expected_model_id,
                    expected_dim as i64,
                    hash,
                    blob,
                    now
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    fn verify_and_cutover_staging(
        &self,
        provider_model_name: &str,
        expected_model_id: &str,
        expected_dim: usize,
        expected_blob_len: i64,
        total_notes: usize,
    ) -> Result<()> {
        let staged_count: i64 = {
            let conn = self.lock_conn()?;
            conn.query_row(
                "SELECT count(*) FROM note_embeddings_staging s
                 JOIN notes n ON n.id = s.note_id
                 WHERE s.model_id = ?1 AND s.dim = ?2 AND LENGTH(s.vec) = ?3",
                params![expected_model_id, expected_dim as i64, expected_blob_len],
                |r| r.get(0),
            )?
        };
        let staged_count = staged_count.max(0) as usize;
        if staged_count < total_notes {
            return Err(ContinuityError::Other(format!(
                "staged embeddings count ({staged_count}) is less than total notes ({total_notes}); aborting cutover"
            )));
        }

        let now = now_unix_secs();
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        tx.execute_batch(
            "DROP TABLE IF EXISTS note_embeddings_backup;
             ALTER TABLE note_embeddings RENAME TO note_embeddings_backup;
             ALTER TABLE note_embeddings_staging RENAME TO note_embeddings;",
        )?;
        write_embedding_meta_tx(
            &tx,
            "voyage",
            provider_model_name,
            expected_model_id,
            expected_dim,
            "ready",
            now,
        )?;
        tx.commit()?;
        Ok(())
    }
}

struct NoteRecord {
    id: String,
    title: String,
    body: String,
}

struct PendingEmbedding {
    id: String,
    input: String,
    hash: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::voyage::MockEmbeddingProvider;

    #[tokio::test]
    async fn test_migration_lifecycle_atomic_cutover_and_resume() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("migration_test.db");
        let db = Db::open(&db_path).unwrap();

        // Populate 10 notes
        for i in 0..10 {
            db.save_note(
                &format!("note/{i}"),
                &format!("Title {i}"),
                "digest/wiki",
                &format!("Body content for test note {i} with semantic info"),
                None,
            )
            .unwrap();
        }

        let provider = MockEmbeddingProvider::new(512);

        // Verify initial state: embedding space NOT ready
        assert!(!db.is_embedding_space_ready(&provider.model_id).unwrap());

        // Run migration
        let stats = db
            .migrate_embeddings_to_voyage(&provider, 4, None)
            .await
            .unwrap();
        assert_eq!(stats.total_notes, 10);
        assert_eq!(stats.newly_embedded, 10);
        assert_eq!(stats.already_staged, 0);

        // Verify state after migration: embedding space IS ready
        assert!(db.is_embedding_space_ready(&provider.model_id).unwrap());

        // Verify row count in note_embeddings and note_embeddings_backup before awaiting
        {
            let conn = db.lock_conn().unwrap();
            let count: i64 = conn
                .query_row("SELECT count(*) FROM note_embeddings", [], |r| r.get(0))
                .unwrap();
            assert_eq!(count as usize, 10);

            let backup_exists: bool = conn
                .query_row(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='note_embeddings_backup'",
                    [],
                    |_| Ok(true),
                )
                .unwrap_or(false);
            assert!(backup_exists);

            let recorded_model: String = conn
                .query_row(
                    "SELECT value FROM embedding_meta WHERE key = 'model'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(recorded_model, provider.model_name());
        }

        // Re-running migration is idempotent / no-op
        let stats2 = db
            .migrate_embeddings_to_voyage(&provider, 4, None)
            .await
            .unwrap();
        assert_eq!(stats2.total_notes, 10);
        assert_eq!(stats2.newly_embedded, 0);
        assert_eq!(stats2.already_staged, 10);
    }

    #[tokio::test]
    async fn test_migration_reuses_existing_valid_embeddings_incrementally() {
        let db = Db::open_in_memory().unwrap();
        db.save_note("n1", "One", "digest", "First body", None)
            .unwrap();
        db.save_note("n2", "Two", "digest", "Second body", None)
            .unwrap();
        let provider = MockEmbeddingProvider::new(512);

        let first = db
            .migrate_embeddings_to_voyage(&provider, 4, None)
            .await
            .unwrap();
        assert_eq!(first.newly_embedded, 2);

        // Add one new note without an embedding; migration should reuse n1 & n2 and embed only n3.
        db.save_note("n3", "Three", "digest", "Third body", None)
            .unwrap();
        let second = db
            .migrate_embeddings_to_voyage(&provider, 4, None)
            .await
            .unwrap();
        assert_eq!(second.total_notes, 3);
        assert_eq!(second.already_staged, 2);
        assert_eq!(second.newly_embedded, 1);
        assert_eq!(second.batches_sent, 1);
    }

    #[tokio::test]
    async fn test_migration_staging_verification_ignores_orphan_rows() {
        let db = Db::open_in_memory().unwrap();
        db.save_note("n1", "One", "digest", "First body", None)
            .unwrap();
        let provider = MockEmbeddingProvider::new(512);
        {
            let conn = db.lock_conn().unwrap();
            conn.execute_batch(
                "CREATE TABLE IF NOT EXISTS note_embeddings_staging (
                    note_id TEXT PRIMARY KEY, model_id TEXT NOT NULL, dim INTEGER NOT NULL,
                    input_hash TEXT NOT NULL, vec BLOB NOT NULL, updated_at INTEGER NOT NULL
                ) STRICT;",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO note_embeddings_staging VALUES ('deleted/orphan', ?1, 512, 'dead', zeroblob(1024), 0)",
                params![provider.model_id()],
            )
            .unwrap();
        }
        let stats = db
            .migrate_embeddings_to_voyage(&provider, 4, None)
            .await
            .unwrap();
        assert_eq!(stats.total_notes, 1);
        assert_eq!(stats.newly_embedded, 1);
        assert!(db.is_embedding_space_ready(provider.model_id()).unwrap());
    }
}
