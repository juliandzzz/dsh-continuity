//! Coherent in-memory f16 vector snapshot cache and cosine-similarity scanner.

use rusqlite::{params, Connection};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, RwLock};

use crate::error::Result;
use crate::memory::models::SearchIntent;

#[derive(Debug, Clone)]
pub(crate) struct DenseCandidate {
    pub id: String,
    pub similarity: f32,
}

/// An immutable, contiguous decoded vector snapshot in memory.
#[derive(Debug, Clone)]
pub(super) struct DenseVectorSnapshot {
    pub model_id: String,
    pub dim: usize,
    pub ids: Vec<String>,
    pub is_current: Vec<bool>,
    pub vectors: Vec<u16>,
}

/// Thread-safe in-memory cache holding the latest derived vector index.
pub(super) struct DenseVectorCache {
    pub(super) state: RwLock<VectorCacheState>,
    pub(super) mutation_generation: AtomicU64,
}

impl DenseVectorCache {
    pub fn new() -> Self {
        Self {
            state: RwLock::new(VectorCacheState::default()),
            mutation_generation: AtomicU64::new(0),
        }
    }

    /// Mark the cache snapshot as invalidated.
    pub fn invalidate(&self) {
        self.mutation_generation
            .fetch_add(1, AtomicOrdering::Relaxed);
        if let Ok(mut state) = self.state.write() {
            state.snapshot = None;
        }
    }

    /// Ensures the in-memory vector cache is populated and coherent with SQLite.
    pub(super) fn ensure_vector_snapshot(
        &self,
        conn: &Connection,
        model_id: &str,
        model_dim: usize,
    ) -> Result<Arc<DenseVectorSnapshot>> {
        let current_changes = conn.total_changes();
        let current_data_version: i64 = conn.query_row("PRAGMA data_version", [], |r| r.get(0))?;
        let current_gen = self.mutation_generation.load(AtomicOrdering::Relaxed);

        {
            let state = self.state.read()?;
            if let Some(snap) = state.valid_snapshot(
                current_gen,
                current_changes,
                current_data_version,
                model_id,
                model_dim,
            ) {
                return Ok(snap);
            }
        }

        let mut state = self.state.write()?;
        if let Some(snap) = state.valid_snapshot(
            current_gen,
            conn.total_changes(),
            current_data_version,
            model_id,
            model_dim,
        ) {
            return Ok(snap);
        }

        let snapshot = Arc::new(load_snapshot_from_db(conn, model_id, model_dim)?);
        state.sqlite_total_changes = conn.total_changes();
        state.sqlite_data_version = conn.query_row("PRAGMA data_version", [], |r| r.get(0))?;
        state.generation = self.mutation_generation.load(AtomicOrdering::Relaxed);
        state.snapshot = Some(Arc::clone(&snapshot));
        Ok(snapshot)
    }

    /// Evaluates query similarity against the in-memory contiguous vector buffer.
    pub(super) fn scan_dense_snapshot(
        snapshot: &DenseVectorSnapshot,
        q_vec: &[u16],
        intent: SearchIntent,
    ) -> Vec<DenseCandidate> {
        let dim = snapshot.dim;
        let mut dense_scored = Vec::with_capacity(snapshot.ids.len());

        for (i, id) in snapshot.ids.iter().enumerate() {
            if intent == SearchIntent::Current && !snapshot.is_current[i] {
                continue;
            }
            let vec = &snapshot.vectors[i * dim..(i + 1) * dim];
            let similarity = crate::retrieval::simd::cosine_similarity_f16(q_vec, vec);
            dense_scored.push(DenseCandidate {
                id: id.clone(),
                similarity,
            });
        }

        dense_scored
    }
}

#[derive(Debug, Default)]
pub(super) struct VectorCacheState {
    pub(super) snapshot: Option<Arc<DenseVectorSnapshot>>,
    pub(super) generation: u64,
    pub(super) sqlite_total_changes: u64,
    pub(super) sqlite_data_version: i64,
}

impl VectorCacheState {
    fn valid_snapshot(
        &self,
        generation: u64,
        total_changes: u64,
        data_version: i64,
        model_id: &str,
        dim: usize,
    ) -> Option<Arc<DenseVectorSnapshot>> {
        if self.generation != generation
            || self.sqlite_total_changes != total_changes
            || self.sqlite_data_version != data_version
        {
            return None;
        }
        let snap = self.snapshot.as_ref()?;
        if snap.model_id == model_id && snap.dim == dim {
            Some(Arc::clone(snap))
        } else {
            None
        }
    }
}

fn load_snapshot_from_db(
    conn: &Connection,
    model_id: &str,
    model_dim: usize,
) -> Result<DenseVectorSnapshot> {
    let emb_dim = model_dim as i64;
    let expected_blob_len = (model_dim * 2) as i64;
    let mut load_stmt = conn.prepare(
        "SELECT n.id, n.status, e.vec
         FROM notes n
         JOIN note_embeddings e ON e.note_id = n.id
         WHERE e.model_id = ?1 AND e.dim = ?2 AND e.vec IS NOT NULL AND LENGTH(e.vec) = ?3
         ORDER BY n.rowid ASC",
    )?;
    let mut rows = load_stmt.query(params![model_id, emb_dim, expected_blob_len])?;

    let mut ids = Vec::new();
    let mut is_current = Vec::new();
    let mut vectors = Vec::new();

    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        let status: String = row.get(1)?;
        let blob: Vec<u8> = row.get(2)?;
        ids.push(id);
        is_current.push(crate::memory::lifecycle::is_current(&status));
        vectors.extend(
            blob.as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c)),
        );
    }

    Ok(DenseVectorSnapshot {
        model_id: model_id.to_string(),
        dim: model_dim,
        ids,
        is_current,
        vectors,
    })
}
