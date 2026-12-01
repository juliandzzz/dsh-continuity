//! Unified SQLite schema definitions, version checks, and history table resets.

use rusqlite::{params, Connection, OptionalExtension};

use crate::db::now_unix_secs;
use crate::error::{ContinuityError, Result};
use crate::retrieval::cjk::cjk_segment;

pub const HISTORY_SCHEMA_VERSION: i64 = 8;
pub const MEMORY_SCHEMA_VERSION: i64 = 4;
pub const SQLITE_BUSY_TIMEOUT_MS: i64 = 5000;

pub fn init_unified_schema(conn: &Connection) -> Result<()> {
    register_functions(conn)?;
    let is_memory = conn.path().map(|p| p.is_empty()).unwrap_or(true);
    if !is_memory {
        let mode: String = conn.query_row("PRAGMA journal_mode=WAL", [], |r| r.get(0))?;
        if !mode.eq_ignore_ascii_case("wal") {
            return Err(ContinuityError::Other(format!(
                "failed to enable WAL journal mode (database reports \"{mode}\")"
            )));
        }
    }
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    let _ = conn.pragma_update(None, "journal_size_limit", 1048576);
    let _ = conn.pragma_update(None, "temp_store", "MEMORY");
    let _ = conn.pragma_update(None, "cache_size", -64000);
    conn.pragma_update(None, "busy_timeout", SQLITE_BUSY_TIMEOUT_MS)?;
    conn.pragma_update(None, "foreign_keys", "ON")?;

    let (hist_ver, mem_ver) = if table_exists(conn, "schema_meta")? {
        let hist_ver = read_schema_version(conn, "history")?;
        let mem_ver = read_schema_version(conn, "memory")?;
        if let Some(v) = hist_ver {
            if v != HISTORY_SCHEMA_VERSION {
                return Err(ContinuityError::Other(format!(
                    "continuity.db history schema version {v} is not supported (expected {HISTORY_SCHEMA_VERSION}); reset history tables"
                )));
            }
        }
        if let Some(v) = mem_ver {
            if v != MEMORY_SCHEMA_VERSION {
                return Err(ContinuityError::Other(format!(
                    "continuity.db memory schema version {v} is not supported (expected {MEMORY_SCHEMA_VERSION})"
                )));
            }
        }
        (hist_ver, mem_ver)
    } else {
        let user_ver: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if user_ver != 0 {
            return Err(ContinuityError::Other(format!(
                "continuity.db has unsupported user_version {user_ver} without schema_meta"
            )));
        }
        (None, None)
    };

    if hist_ver.is_none() || mem_ver.is_none() {
        let now = now_unix_secs();
        let tx = conn.unchecked_transaction()?;
        create_meta_schema(&tx)?;
        if hist_ver.is_none() {
            create_history_schema(&tx)?;
            upsert_schema_version_tx(&tx, "history", HISTORY_SCHEMA_VERSION, now)?;
        }
        if mem_ver.is_none() {
            create_memory_schema(&tx)?;
            upsert_schema_version_tx(&tx, "memory", MEMORY_SCHEMA_VERSION, now)?;
        }
        tx.commit()?;
    }
    Ok(())
}

/// Non-destructively reset ONLY the 6 derived history tables inside a transaction,
/// leaving all long-term memory tables and runtime_state completely intact.
pub fn reset_history_tables(conn: &mut Connection) -> Result<()> {
    let tx = conn.transaction()?;
    tx.execute_batch(
        "DROP TABLE IF EXISTS history_frames;
        DROP TABLE IF EXISTS history_logs;
        DROP TABLE IF EXISTS history_items;
        DROP TABLE IF EXISTS calls;
        DROP TABLE IF EXISTS tools;
        DROP TABLE IF EXISTS agents;",
    )?;
    create_history_schema(&tx)?;
    upsert_schema_version_tx(&tx, "history", HISTORY_SCHEMA_VERSION, now_unix_secs())?;
    tx.commit()?;
    Ok(())
}

pub fn register_functions(conn: &Connection) -> rusqlite::Result<()> {
    conn.create_scalar_function(
        "cjk_segment",
        1,
        rusqlite::functions::FunctionFlags::SQLITE_UTF8
            | rusqlite::functions::FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let text: Option<String> = ctx.get(0)?;
            Ok(cjk_segment(text.as_deref().unwrap_or_default()))
        },
    )
}

pub fn create_meta_schema(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS schema_meta (
            component  TEXT PRIMARY KEY,
            version    INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        ) STRICT;
        CREATE TABLE IF NOT EXISTS runtime_state (
            key        TEXT PRIMARY KEY,
            value      TEXT NOT NULL,
            updated_at INTEGER NOT NULL
        ) STRICT;",
    )
}

pub fn create_history_schema(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS agents(id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT NOT NULL UNIQUE) STRICT;
        CREATE TABLE IF NOT EXISTS tools(id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT NOT NULL UNIQUE) STRICT;
        CREATE TABLE IF NOT EXISTS calls(id INTEGER PRIMARY KEY AUTOINCREMENT,call_id TEXT NOT NULL UNIQUE) STRICT;
        CREATE TABLE IF NOT EXISTS history_items(agent_id INTEGER NOT NULL REFERENCES agents(id),seq INTEGER NOT NULL,role INTEGER NOT NULL,tool_id INTEGER REFERENCES tools(id),call_id_id INTEGER REFERENCES calls(id),result_seq INTEGER,content TEXT NOT NULL,created_at INTEGER NOT NULL,item_type INTEGER NOT NULL,truncated INTEGER NOT NULL DEFAULT 0,error TEXT,source_code INTEGER NOT NULL DEFAULT 0,source_custom TEXT,PRIMARY KEY(agent_id,seq)) STRICT;
        CREATE TABLE IF NOT EXISTS history_logs(agent_id INTEGER PRIMARY KEY REFERENCES agents(id),path TEXT NOT NULL,scanned_bytes INTEGER NOT NULL) STRICT;
        CREATE TABLE IF NOT EXISTS history_frames(agent_id INTEGER NOT NULL REFERENCES agents(id),first_seq INTEGER NOT NULL,last_seq INTEGER NOT NULL,byte_start INTEGER NOT NULL,byte_end INTEGER NOT NULL,PRIMARY KEY(agent_id,first_seq)) STRICT;
        CREATE INDEX IF NOT EXISTS idx_hist_call ON history_items(agent_id,call_id_id);
        CREATE INDEX IF NOT EXISTS idx_hist_call_id ON history_items(call_id_id);
        CREATE INDEX IF NOT EXISTS idx_hist_created ON history_items(created_at);",
    )
}

pub fn create_memory_schema(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS notes (
            id              TEXT PRIMARY KEY,
            category        TEXT NOT NULL,
            title           TEXT NOT NULL,
            body            TEXT NOT NULL,
            metadata        TEXT,
            status          TEXT NOT NULL DEFAULT 'active',
            superseded_by   TEXT,
            consolidated_at INTEGER,
            created_at      INTEGER NOT NULL,
            updated_at      INTEGER NOT NULL
        ) STRICT;
        CREATE INDEX IF NOT EXISTS idx_notes_category ON notes(category);
        CREATE INDEX IF NOT EXISTS idx_notes_updated ON notes(updated_at DESC);
        CREATE INDEX IF NOT EXISTS idx_notes_cat_created ON notes(category, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_notes_status ON notes(status);
        CREATE INDEX IF NOT EXISTS idx_notes_superseded_by ON notes(superseded_by);
        CREATE TABLE IF NOT EXISTS note_embeddings (
            note_id    TEXT PRIMARY KEY,
            model_id   TEXT NOT NULL,
            dim        INTEGER NOT NULL,
            input_hash TEXT NOT NULL,
            vec        BLOB NOT NULL,
            updated_at INTEGER NOT NULL
        ) STRICT;
        CREATE TABLE IF NOT EXISTS embedding_meta (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        ) STRICT;
        CREATE TABLE IF NOT EXISTS links (
            source_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            PRIMARY KEY (source_id, target_id)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS idx_links_target ON links(target_id);
        CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
            id UNINDEXED,
            title,
            body,
            content='',
            contentless_delete=1,
            tokenize = 'unicode61'
        );
        CREATE TRIGGER IF NOT EXISTS trg_notes_ai AFTER INSERT ON notes BEGIN
            INSERT INTO notes_fts(rowid, id, title, body)
            VALUES (new.rowid, new.id, cjk_segment(new.title), cjk_segment(new.body));
        END;
        CREATE TRIGGER IF NOT EXISTS trg_notes_ad AFTER DELETE ON notes BEGIN
            DELETE FROM notes_fts WHERE rowid = old.rowid;
        END;
        CREATE TRIGGER IF NOT EXISTS trg_notes_au AFTER UPDATE ON notes BEGIN
            DELETE FROM notes_fts WHERE rowid = old.rowid;
            INSERT INTO notes_fts(rowid, id, title, body)
            VALUES (new.rowid, new.id, cjk_segment(new.title), cjk_segment(new.body));
        END;",
    )
}

fn table_exists(conn: &Connection, name: &str) -> rusqlite::Result<bool> {
    let found: Option<i64> = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
            params![name],
            |r| r.get(0),
        )
        .optional()?;
    Ok(found.is_some())
}

fn read_schema_version(conn: &Connection, component: &str) -> rusqlite::Result<Option<i64>> {
    conn.query_row(
        "SELECT version FROM schema_meta WHERE component = ?1",
        params![component],
        |r| r.get(0),
    )
    .optional()
}

fn upsert_schema_version_tx(
    tx: &Connection,
    component: &str,
    version: i64,
    now: i64,
) -> rusqlite::Result<()> {
    tx.execute(
        "INSERT OR REPLACE INTO schema_meta(component, version, updated_at) VALUES (?1, ?2, ?3)",
        params![component, version, now],
    )?;
    Ok(())
}
