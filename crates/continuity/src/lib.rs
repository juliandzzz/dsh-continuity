//! N-API native engine exposing unified session history, long-term memory, and projection queries.

pub mod db;
pub mod error;
pub mod history;
pub mod memory;
pub mod projections;
pub mod retrieval;

pub use error::ContinuityError;

use napi::bindgen_prelude::*;
use napi_derive::napi;
use serde::Serialize;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};

use crate::error::Result as ContinuityResult;
use crate::memory::db::NoteWrite;
use crate::memory::models::{PutNoteResult, ReflectConfig, RetrievalConfig};
use crate::memory::{
    apply_dream_commit, execute_search_memory, find_dream_targets, upsert_daily_note, Db,
    DreamCommitInput, SearchMemoryParams, UpsertDailyInput,
};
use crate::projections::awareness::{build_awareness, build_health_report};
use crate::projections::clustering::{select_dream_packages, SelectDreamPackagesParams};
use crate::projections::reflect::execute_semantic_reflect;
use crate::projections::views::{generate_view, list_available_views};
use crate::retrieval::voyage::VoyageClient;

#[napi(js_name = "NativeContinuityEngine")]
pub struct NativeContinuityEngine {
    inner: Arc<RwLock<Option<Arc<EngineInner>>>>,
}

#[napi(object)]
#[derive(Clone, Debug, Default)]
pub struct NativeEngineOptions {
    pub voyage_api_key: Option<String>,
    /// When true, treat the first constructor argument as a direct SQLite file path
    /// (instead of a root directory containing `continuity.db`). Useful for isolated tests.
    pub direct_db_path: Option<bool>,
}

#[napi(object)]
#[derive(Clone, Debug)]
pub struct NativeHistoryRecordEvent {
    pub seq: i64,
    pub created_at: i64,
    pub item_type: String,
    pub content: String,
    pub tool_name: Option<String>,
    pub call_id: Option<String>,
    pub result_item: Option<String>,
    pub error: Option<String>,
    pub source: Option<String>,
}

impl From<NativeHistoryRecordEvent> for history::types::HistoryRecordEvent {
    fn from(e: NativeHistoryRecordEvent) -> Self {
        Self {
            seq: e.seq,
            created_at: e.created_at,
            item_type: e.item_type,
            content: e.content,
            tool_name: e.tool_name,
            call_id: e.call_id,
            result_item: e.result_item,
            error: e.error,
            source: e.source,
        }
    }
}

#[napi(object)]
#[derive(Clone, Debug)]
pub struct NativeHistoryFrameInput {
    pub first_seq: i64,
    pub last_seq: i64,
    pub byte_start: i64,
    pub byte_end: i64,
}

#[napi]
impl NativeContinuityEngine {
    #[napi(constructor)]
    pub fn new(root_or_db_path: String, options: Option<NativeEngineOptions>) -> Result<Self> {
        let opts = options.unwrap_or_default();
        let direct = opts.direct_db_path.unwrap_or(false);
        let input_path = PathBuf::from(&root_or_db_path);
        let (db_path, conn) = if direct {
            let c = db::open_connection(&input_path)?;
            (input_path, c)
        } else {
            let c = db::open_root(&input_path)?;
            (input_path.join(db::UNIFIED_DB_FILENAME), c)
        };
        let memory_db = Db::from_shared_conn(Arc::new(Mutex::new(conn)));
        let dense = opts
            .voyage_api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
            .map(|k| Arc::new(VoyageClient::new(k)));
        Ok(Self {
            inner: Arc::new(RwLock::new(Some(Arc::new(EngineInner {
                db_path,
                memory_db,
                dense: RwLock::new(dense),
            })))),
        })
    }

    #[napi]
    pub fn close(&self) -> Result<()> {
        let mut guard = self.inner.write().map_err(ContinuityError::from)?;
        if let Some(inner) = guard.take() {
            if let Ok(mut c) = inner.memory_db.lock_conn() {
                let _ = history::checkpoint(&mut c);
            }
        }
        Ok(())
    }

    #[napi]
    pub fn set_voyage_api_key(&self, api_key: Option<String>) -> Result<()> {
        let inner = self.require_inner()?;
        let next = api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
            .map(|k| Arc::new(VoyageClient::new(k)));
        *inner.dense.write().map_err(ContinuityError::from)? = next;
        Ok(())
    }

    #[napi]
    pub fn get_runtime_state(&self, key: String) -> Result<Option<String>> {
        let inner = self.require_inner()?;
        let c = inner.memory_db.lock_conn()?;
        Ok(db::get_runtime_state(&c, &key)?)
    }

    #[napi]
    pub fn set_runtime_state(&self, key: String, value: String) -> Result<()> {
        let inner = self.require_inner()?;
        let c = inner.memory_db.lock_conn()?;
        Ok(db::set_runtime_state(&c, &key, &value)?)
    }

    #[napi]
    pub fn health(&self) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let dense_configured = inner.dense_client()?.is_some();
        let dense_ready = inner.ready_dense()?.is_some();
        let report = build_health_report(
            &inner.memory_db,
            &inner.db_path,
            dense_configured,
            dense_ready,
        )?;
        Ok(to_json(report)?)
    }

    #[napi]
    pub async fn record_history_items(
        &self,
        agent_name: String,
        max_item_chars: u32,
        events: Vec<NativeHistoryRecordEvent>,
    ) -> Result<()> {
        let inner = self.require_inner()?;
        tokio::task::spawn_blocking(move || -> ContinuityResult<()> {
            let mut c = inner.memory_db.lock_conn()?;
            history::record_history_batch(
                &mut c,
                &agent_name,
                max_item_chars as usize,
                events.into_iter().map(Into::into).collect(),
            )
        })
        .await
        .map_err(ContinuityError::from)??;
        Ok(())
    }

    #[napi]
    pub fn list_history_items(
        &self,
        agent_name: String,
        role: Option<String>,
        tool_name: Option<String>,
        limit: u32,
        recent_first: bool,
    ) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let c = inner.memory_db.lock_conn()?;
        let items = history::list_history_items(
            &c,
            &agent_name,
            role.as_deref(),
            tool_name.as_deref(),
            limit,
            recent_first,
        )?;
        Ok(to_json(items)?)
    }

    #[napi]
    pub fn get_history_item(
        &self,
        agent_name: String,
        item_id: String,
    ) -> Result<Option<serde_json::Value>> {
        let inner = self.require_inner()?;
        let c = inner.memory_db.lock_conn()?;
        let item = history::get_history_item(&c, &agent_name, &item_id)?;
        Ok(to_opt_json(item)?)
    }

    #[napi]
    pub fn render_history_items(&self, items: serde_json::Value, max_chars: u32) -> String {
        history::render::render_history_items(&items, max_chars)
    }

    #[napi]
    pub fn render_history_read_item(&self, item: serde_json::Value) -> String {
        history::render::render_history_read_item(&item)
    }

    #[napi]
    pub fn search_history(
        &self,
        agent_name: String,
        query: String,
        role: Option<String>,
        tool_name: Option<String>,
        limit: u32,
        recent_first: bool,
    ) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let c = inner.memory_db.lock_conn()?;
        let matches = history::search_history(
            &c,
            &agent_name,
            &query,
            role.as_deref(),
            tool_name.as_deref(),
            limit,
            recent_first,
        )?;
        Ok(to_json(matches)?)
    }

    #[napi]
    pub fn history_log_state(&self, agent_name: String) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let c = inner.memory_db.lock_conn()?;
        let state = history::get_history_log_state(&c, &agent_name)?;
        Ok(to_json(state)?)
    }

    #[napi]
    pub fn history_frame_range(&self, agent_name: String, seq: i64) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let c = inner.memory_db.lock_conn()?;
        let range = history::get_history_frame_range(&c, &agent_name, seq)?;
        Ok(to_json(range)?)
    }

    #[napi]
    pub fn record_history_frames(
        &self,
        agent_name: String,
        path: String,
        scanned_bytes: i64,
        frames: Vec<NativeHistoryFrameInput>,
        reset: bool,
    ) -> Result<()> {
        let inner = self.require_inner()?;
        let mut c = inner.memory_db.lock_conn()?;
        history::record_history_frames(
            &mut c,
            &agent_name,
            &path,
            scanned_bytes,
            frames
                .into_iter()
                .map(|f| history::HistoryFrame {
                    first_seq: f.first_seq,
                    last_seq: f.last_seq,
                    byte_start: f.byte_start,
                    byte_end: f.byte_end,
                })
                .collect(),
            reset,
        )?;
        Ok(())
    }

    #[napi]
    pub fn prune_history(&self, cutoff_ts: i64) -> Result<u32> {
        let inner = self.require_inner()?;
        let mut c = inner.memory_db.lock_conn()?;
        Ok(history::prune_history(&mut c, cutoff_ts)?)
    }

    #[napi]
    pub fn index_status(&self) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let c = inner.memory_db.lock_conn()?;
        Ok(to_json(history::index_status(&c)?)?)
    }

    #[napi]
    pub fn repair_index(&self) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let mut c = inner.memory_db.lock_conn()?;
        Ok(to_json(history::repair_index(&mut c)?)?)
    }

    #[napi]
    pub fn checkpoint(&self) -> Result<()> {
        let inner = self.require_inner()?;
        let mut c = inner.memory_db.lock_conn()?;
        history::checkpoint(&mut c)?;
        Ok(())
    }

    #[napi]
    pub fn reset_history_tables(&self) -> Result<()> {
        let inner = self.require_inner()?;
        let mut c = inner.memory_db.lock_conn()?;
        db::reset_history_tables(&mut c)?;
        Ok(())
    }

    #[napi]
    pub fn list_notes(&self, category: Option<String>) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let notes = inner.memory_db.list_notes(category.as_deref())?;
        Ok(to_json(notes)?)
    }

    #[napi]
    pub fn get_note(&self, id: String) -> Result<Option<serde_json::Value>> {
        let inner = self.require_inner()?;
        let note = inner.memory_db.get_note(&id)?;
        Ok(to_opt_json(note)?)
    }

    #[napi]
    pub async fn put_note(
        &self,
        id: String,
        title: Option<String>,
        body: String,
        category: Option<String>,
        metadata: Option<String>,
    ) -> Result<serde_json::Value> {
        let result = self
            .write_note(
                id,
                title,
                body,
                NoteWrite::Upsert {
                    category: category.unwrap_or_else(|| "digest".to_string()),
                    metadata,
                    status: "active".to_string(),
                    superseded_by: None,
                },
            )
            .await?;
        Ok(to_json(result)?)
    }

    #[napi]
    pub async fn create_digest_note(
        &self,
        id: String,
        title: Option<String>,
        body: String,
    ) -> Result<()> {
        self.write_note(id, title, body, NoteWrite::CreateDigest)
            .await?;
        Ok(())
    }

    #[napi]
    pub async fn edit_note(&self, id: String, title: Option<String>, body: String) -> Result<bool> {
        let result = self
            .write_note(id, title, body, NoteWrite::EditContent)
            .await?;
        Ok(result.is_some())
    }

    #[napi]
    pub fn delete_note(&self, id: String) -> Result<bool> {
        let inner = self.require_inner()?;
        Ok(inner.memory_db.delete_note(&id)?)
    }

    #[napi]
    pub async fn upsert_daily_note(
        &self,
        input_json: serde_json::Value,
    ) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let input: UpsertDailyInput = serde_json::from_value(input_json)
            .map_err(|e| ContinuityError::InvalidInput(format!("invalid daily note input: {e}")))?;
        let client = inner.dense_client()?;
        let res = upsert_daily_note(&inner.memory_db, input, client.as_deref()).await?;
        Ok(to_json(res)?)
    }

    #[napi]
    pub async fn search_memory(&self, params_json: serde_json::Value) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let params: SearchMemoryParams = serde_json::from_value(params_json)
            .map_err(|e| ContinuityError::InvalidInput(format!("invalid search params: {e}")))?;
        let dense = inner.dense_client()?;
        let ready_dense = inner.ready_dense()?;
        let response = execute_search_memory(&inner.memory_db, params, dense, ready_dense).await?;
        Ok(to_json(response)?)
    }

    #[napi]
    pub async fn reflect_memory(
        &self,
        query: String,
        retrieval_json: Option<serde_json::Value>,
        reflect_json: Option<serde_json::Value>,
    ) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let retrieval: RetrievalConfig = retrieval_json
            .filter(|v| !v.is_null())
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| ContinuityError::InvalidInput(format!("invalid retrieval config: {e}")))?
            .unwrap_or_default();
        let reflect: ReflectConfig = reflect_json
            .filter(|v| !v.is_null())
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| ContinuityError::InvalidInput(format!("invalid reflect config: {e}")))?
            .unwrap_or_default();
        let ready_dense = inner.ready_dense()?;
        let resp = execute_semantic_reflect(
            &query,
            &inner.memory_db,
            ready_dense.as_ref(),
            &retrieval,
            &reflect,
        )
        .await?;
        Ok(to_json(resp)?)
    }

    #[napi]
    pub fn list_views(&self) -> Result<serde_json::Value> {
        let _ = self.require_inner()?;
        Ok(serde_json::json!({ "views": list_available_views() }))
    }

    #[napi]
    pub fn get_view(&self, name: String) -> Result<Option<serde_json::Value>> {
        let inner = self.require_inner()?;
        let view = generate_view(&inner.memory_db, &name)?;
        Ok(to_opt_json(view)?)
    }

    #[napi]
    pub fn get_awareness(&self) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let manifest = build_awareness(&inner.memory_db)?;
        Ok(to_json(manifest)?)
    }

    #[napi]
    pub async fn select_dream_packages(
        &self,
        params_json: Option<serde_json::Value>,
    ) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let params: SelectDreamPackagesParams = params_json
            .filter(|v| !v.is_null())
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| {
                ContinuityError::InvalidInput(format!("invalid dream package params: {e}"))
            })?
            .unwrap_or_default();
        let dense = inner.dense_client()?;
        let result = select_dream_packages(&inner.memory_db, params, dense).await?;
        Ok(to_json(result)?)
    }

    #[napi]
    pub async fn find_dream_targets(
        &self,
        query: String,
        limit: Option<u32>,
    ) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let ready_dense = inner.ready_dense()?;
        let digests = find_dream_targets(
            &inner.memory_db,
            query,
            limit.unwrap_or(6) as usize,
            ready_dense,
        )
        .await?;
        Ok(to_json(digests)?)
    }

    #[napi]
    pub async fn apply_dream_commit(
        &self,
        commit_json: serde_json::Value,
    ) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let commit: DreamCommitInput = serde_json::from_value(commit_json).map_err(|e| {
            ContinuityError::InvalidInput(format!("invalid dream commit input: {e}"))
        })?;
        let client = inner.dense_client()?;
        let report = apply_dream_commit(&inner.memory_db, commit, client.as_deref()).await?;
        Ok(to_json(report)?)
    }

    #[napi]
    pub async fn migrate_embeddings(
        &self,
        batch_size: Option<u32>,
        backup_path: Option<String>,
    ) -> Result<serde_json::Value> {
        let inner = self.require_inner()?;
        let client = inner.dense_client()?.ok_or_else(|| {
            ContinuityError::InvalidInput("Voyage API key is not configured".to_string())
        })?;
        if let Some(bp) = backup_path {
            inner.memory_db.create_backup(&bp)?;
        }
        let stats = inner
            .memory_db
            .migrate_embeddings_to_voyage(
                client.as_ref(),
                batch_size.unwrap_or(64).clamp(1, 256) as usize,
                None,
            )
            .await?;
        db::release_free_memory();
        Ok(serde_json::json!({
            "totalNotes": stats.total_notes,
            "alreadyStaged": stats.already_staged,
            "newlyEmbedded": stats.newly_embedded,
            "batchesSent": stats.batches_sent,
            "elapsedMs": stats.elapsed_ms,
        }))
    }
}

impl NativeContinuityEngine {
    fn require_inner(&self) -> ContinuityResult<Arc<EngineInner>> {
        let guard = self.inner.read()?;
        guard
            .as_ref()
            .cloned()
            .ok_or_else(|| ContinuityError::Other("NativeContinuityEngine has been closed".into()))
    }

    async fn write_note(
        &self,
        id: String,
        title: Option<String>,
        body: String,
        operation: NoteWrite<String>,
    ) -> ContinuityResult<Option<PutNoteResult>> {
        let inner = self.require_inner()?;
        let title = title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&id)
            .to_owned();
        let client = inner.dense_client()?;
        let f16_vec = match client.as_deref() {
            Some(c) => c.embed_document_f16(&title, &body).await.ok(),
            None => None,
        };
        let db = inner.memory_db.clone();
        tokio::task::spawn_blocking(move || {
            let embedding = client
                .as_deref()
                .zip(f16_vec.as_deref())
                .map(|(c, v)| (c.identity(), v));
            db.write_note(&id, &title, &body, operation, embedding)
        })
        .await?
    }
}

struct EngineInner {
    db_path: PathBuf,
    memory_db: Db,
    dense: RwLock<Option<Arc<VoyageClient>>>,
}

impl EngineInner {
    fn dense_client(&self) -> ContinuityResult<Option<Arc<VoyageClient>>> {
        Ok(self.dense.read()?.clone())
    }

    fn ready_dense(&self) -> ContinuityResult<Option<Arc<VoyageClient>>> {
        let Some(client) = self.dense_client()? else {
            return Ok(None);
        };
        if self.memory_db.is_embedding_space_ready(client.identity())? {
            Ok(Some(client))
        } else {
            Ok(None)
        }
    }
}

fn to_json<T: Serialize>(value: T) -> ContinuityResult<serde_json::Value> {
    Ok(serde_json::to_value(value)?)
}

fn to_opt_json<T: Serialize>(value: Option<T>) -> ContinuityResult<Option<serde_json::Value>> {
    value.map(to_json).transpose()
}
