//! Unified SQLite connection lifecycle, runtime state persistence, and heap pressure relief.

pub mod schema;

use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::Result;

pub const UNIFIED_DB_FILENAME: &str = "continuity.db";
pub use schema::{
    init_unified_schema, reset_history_tables, HISTORY_SCHEMA_VERSION, MEMORY_SCHEMA_VERSION,
    SQLITE_BUSY_TIMEOUT_MS,
};

/// Alias kept for history index_status reporting.
pub const SCHEMA_VERSION: i64 = HISTORY_SCHEMA_VERSION;

pub fn open_root(root_dir: &Path) -> Result<Connection> {
    std::fs::create_dir_all(root_dir)?;
    open_connection(&root_dir.join(UNIFIED_DB_FILENAME))
}

pub fn open_connection(path: &Path) -> Result<Connection> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p)?;
        }
    }
    let conn = Connection::open(path)?;
    init_unified_schema(&conn)?;
    Ok(conn)
}

pub fn get_runtime_state(conn: &Connection, key: &str) -> Result<Option<String>> {
    let value = conn
        .query_row(
            "SELECT value FROM runtime_state WHERE key = ?1",
            params![key],
            |r| r.get(0),
        )
        .optional()?;
    Ok(value)
}

pub fn set_runtime_state(conn: &Connection, key: &str, value: &str) -> Result<()> {
    let now = now_unix_secs();
    conn.execute(
        "INSERT INTO runtime_state(key, value, updated_at) VALUES (?1, ?2, ?3)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
        params![key, value, now],
    )?;
    Ok(())
}

/// Current UTC Unix timestamp in seconds.
pub fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

/// Return freed heap arenas back to the OS after a heavy Dream or migration cycle.
pub fn release_free_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        malloc_trim(0);
    }
    #[cfg(target_os = "macos")]
    unsafe {
        malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
extern "C" {
    fn malloc_trim(pad: usize) -> i32;
}

#[cfg(target_os = "macos")]
extern "C" {
    fn malloc_zone_pressure_relief(zone: *mut core::ffi::c_void, goal: usize) -> usize;
}
