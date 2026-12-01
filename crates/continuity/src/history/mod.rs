//! Session history recording, literal search, frame locator tracking, and index repair.

pub mod render;
pub mod types;

use rusqlite::{params, Connection, OptionalExtension};

use crate::db::SCHEMA_VERSION;
use crate::error::Result;
use crate::history::types::{
    HistoryFrameRange, HistoryItemJs, HistoryLogState, HistoryRecordEvent, HistorySearchMatchJs,
    IndexRepair, IndexStatus,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Role {
    Unknown = 0,
    User = 1,
    Assistant = 2,
    Tool = 3,
    System = 4,
}

impl Role {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Role::User,
            2 => Role::Assistant,
            3 => Role::Tool,
            4 => Role::System,
            _ => Role::Unknown,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
            Role::System => "system",
            Role::Unknown => "",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            "system" => Role::System,
            _ => Role::Unknown,
        }
    }
}

/// Item type enum stored as integer (u8) in database.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ItemType {
    Unknown = 0,
    UserMessage = 1,
    AssistantMessage = 2,
    ToolCall = 3,
    ToolResult = 4,
    CompactionSummary = 5,
}

impl ItemType {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => ItemType::UserMessage,
            2 => ItemType::AssistantMessage,
            3 => ItemType::ToolCall,
            4 => ItemType::ToolResult,
            5 => ItemType::CompactionSummary,
            _ => ItemType::Unknown,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            ItemType::UserMessage => "user/message",
            ItemType::AssistantMessage => "assistant/message",
            ItemType::ToolCall => "tool/call",
            ItemType::ToolResult => "tool/result",
            ItemType::CompactionSummary => "compaction/summary",
            ItemType::Unknown => "",
        }
    }

    pub fn from_str_or_role(s: &str, role: &str, has_tool: bool) -> Self {
        match s {
            "user/message" => ItemType::UserMessage,
            "assistant/message" => ItemType::AssistantMessage,
            "tool/call" => ItemType::ToolCall,
            "tool/result" => ItemType::ToolResult,
            "compaction/summary" => ItemType::CompactionSummary,
            _ => {
                if has_tool && role == "assistant" {
                    ItemType::ToolCall
                } else {
                    match role {
                        "user" => ItemType::UserMessage,
                        "assistant" => ItemType::AssistantMessage,
                        "tool" => ItemType::ToolResult,
                        _ => ItemType::Unknown,
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct HistoryFrame {
    pub first_seq: i64,
    pub last_seq: i64,
    pub byte_start: i64,
    pub byte_end: i64,
}

pub fn record_history_batch(
    conn: &mut Connection,
    agent_name: &str,
    cap: usize,
    events: Vec<HistoryRecordEvent>,
) -> Result<()> {
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let aid = get_or_create_agent_id(&tx, agent_name)?;
    let max: i64 = tx.query_row(
        "SELECT COALESCE(MAX(seq), -1) FROM history_items WHERE agent_id = ?1",
        [aid],
        |r| r.get(0),
    )?;
    for e in events.into_iter().filter(|e| e.seq > max) {
        let it = ItemType::from_str_or_role(&e.item_type, "", e.tool_name.is_some());
        let role = match it {
            ItemType::UserMessage => Role::User,
            ItemType::AssistantMessage | ItemType::ToolCall => Role::Assistant,
            ItemType::ToolResult => Role::Tool,
            ItemType::CompactionSummary => Role::System,
            ItemType::Unknown => Role::Unknown,
        };
        if it == ItemType::AssistantMessage && e.content.is_empty() {
            continue;
        }
        // User/assistant prose, the compact tool-call description, and the
        // handoff snapshot are stored; tool results keep identity only. Search
        // excludes compaction summaries (see `search_history`).
        let stored = !matches!(it, ItemType::ToolResult | ItemType::Unknown);
        let truncated = stored && e.content.chars().count() > cap;
        let content: String = if stored {
            e.content.chars().take(cap).collect()
        } else {
            String::new()
        };
        let (source_code, source_custom) = encode_source(e.source.as_deref());
        let call = get_or_create_call_id(&tx, e.call_id.as_deref())?;
        let tool = match (get_or_create_tool_id(&tx, e.tool_name.as_deref())?, it) {
            (None, ItemType::ToolResult) => match call {
                Some(cid) => tx
                    .query_row(
                        "SELECT tool_id FROM history_items
                         WHERE agent_id = ?1 AND call_id_id = ?2 AND tool_id IS NOT NULL
                         ORDER BY seq ASC LIMIT 1",
                        params![aid, cid],
                        |r| r.get::<_, Option<i64>>(0),
                    )
                    .optional()?
                    .flatten(),
                None => None,
            },
            (id, _) => id,
        };
        tx.execute(
            "INSERT OR REPLACE INTO history_items(
                agent_id, seq, role, tool_id, call_id_id, result_seq, content,
                created_at, item_type, truncated, error, source_code, source_custom
             ) VALUES (?1, ?2, ?3, ?4, ?5, NULL, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                aid,
                e.seq,
                role as u8,
                tool,
                call,
                content,
                e.created_at,
                it as u8,
                truncated as i64,
                e.error,
                source_code,
                source_custom
            ],
        )?;
        if it == ItemType::ToolResult {
            if let Some(cid) = call {
                tx.execute(
                    "UPDATE history_items
                     SET result_seq = ?1
                     WHERE agent_id = ?2 AND call_id_id = ?3 AND item_type = ?4 AND result_seq IS NULL",
                    params![e.seq, aid, cid, ItemType::ToolCall as u8],
                )?;
            }
        }
    }
    tx.commit()?;
    Ok(())
}

pub fn list_history_items(
    conn: &Connection,
    agent: &str,
    role: Option<&str>,
    tool: Option<&str>,
    limit: u32,
    recent: bool,
) -> Result<Vec<HistoryItemJs>> {
    let Some(aid) = get_agent_id(conn, agent)? else {
        return Ok(Vec::new());
    };
    let order = if recent { "DESC" } else { "ASC" };
    let sql = format!(
        "{ITEM_SELECT}
         WHERE h.agent_id = ?1
           AND (?2 IS NULL OR h.role = ?2)
           AND (?3 IS NULL OR t.name = ?3)
         ORDER BY h.seq {order} LIMIT ?4"
    );
    let mut stmt = conn.prepare_cached(&sql)?;
    let rows = stmt
        .query_map(params![aid, role_code(role), tool, limit], row_to_item)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn get_history_item(conn: &Connection, agent: &str, id: &str) -> Result<Option<HistoryItemJs>> {
    let Some(aid) = get_agent_id(conn, agent)? else {
        return Ok(None);
    };
    let Some(seq) = parse_item_seq(id) else {
        return Ok(None);
    };
    let sql = format!("{ITEM_SELECT} WHERE h.agent_id = ?1 AND h.seq = ?2");
    let item = conn
        .query_row(&sql, params![aid, seq], row_to_item)
        .optional()?;
    Ok(item)
}

pub fn search_history(
    conn: &Connection,
    agent: &str,
    query: &str,
    role: Option<&str>,
    tool: Option<&str>,
    limit: u32,
    recent: bool,
) -> Result<Vec<HistorySearchMatchJs>> {
    let Some(aid) = get_agent_id(conn, agent)? else {
        return Ok(Vec::new());
    };
    // Case-insensitive literal substring match. `lower`/`instr` keep `%` and `_`
    // literal, unlike `LIKE`, so a query never becomes a wildcard pattern.
    let order = if recent { "DESC" } else { "ASC" };
    let sql = format!(
        "{ITEM_SELECT}
         WHERE h.agent_id = ?1
           AND instr(lower(h.content), lower(?2)) > 0
           AND h.item_type <> ?3
           AND (?4 IS NULL OR h.role = ?4)
           AND (?5 IS NULL OR t.name = ?5)
         ORDER BY h.seq {order} LIMIT ?6"
    );
    let mut stmt = conn.prepare_cached(&sql)?;
    let rows = stmt
        .query_map(
            params![
                aid,
                query,
                ItemType::CompactionSummary as u8,
                role_code(role),
                tool,
                limit
            ],
            |row| {
                let i = row_to_item(row)?;
                Ok(HistorySearchMatchJs {
                    item_id: i.item_id,
                    agent_name: i.agent_name,
                    role: i.role,
                    tool_name: i.tool_name,
                    call_id: i.call_id,
                    result_item: i.result_item,
                    snippet: i.content.clone(),
                    score: 0.0,
                    created_at: i.created_at,
                    content: i.content,
                    item_type: i.item_type,
                    seq: i.seq,
                    truncated: i.truncated,
                })
            },
        )?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn get_history_log_state(conn: &Connection, agent: &str) -> Result<Option<HistoryLogState>> {
    let state = conn
        .query_row(
            "SELECT l.path, l.scanned_bytes
             FROM history_logs l
             JOIN agents a ON a.id = l.agent_id
             WHERE a.name = ?1",
            [agent],
            |r| {
                Ok(HistoryLogState {
                    path: r.get(0)?,
                    scanned_bytes: r.get(1)?,
                })
            },
        )
        .optional()?;
    Ok(state)
}

pub fn get_history_frame_range(
    conn: &Connection,
    agent: &str,
    seq: i64,
) -> Result<Option<HistoryFrameRange>> {
    let range = conn
        .query_row(
            "SELECT f.byte_start, f.byte_end
             FROM history_frames f
             JOIN agents a ON a.id = f.agent_id
             WHERE a.name = ?1
               AND f.first_seq = (
                   SELECT MAX(first_seq) FROM history_frames
                   WHERE agent_id = f.agent_id AND first_seq <= ?2
               )
               AND ?2 <= f.last_seq",
            params![agent, seq],
            |r| {
                Ok(HistoryFrameRange {
                    byte_start: r.get(0)?,
                    byte_end: r.get(1)?,
                })
            },
        )
        .optional()?;
    Ok(range)
}

pub fn record_history_frames(
    conn: &mut Connection,
    agent: &str,
    path: &str,
    scanned: i64,
    frames: Vec<HistoryFrame>,
    reset: bool,
) -> Result<()> {
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let aid = get_or_create_agent_id(&tx, agent)?;
    if reset {
        tx.execute("DELETE FROM history_frames WHERE agent_id = ?1", [aid])?;
        tx.execute("DELETE FROM history_logs WHERE agent_id = ?1", [aid])?;
    }
    tx.execute(
        "INSERT INTO history_logs(agent_id, path, scanned_bytes) VALUES (?1, ?2, ?3)
         ON CONFLICT(agent_id) DO UPDATE SET path = excluded.path, scanned_bytes = excluded.scanned_bytes",
        params![aid, path, scanned],
    )?;
    for f in frames {
        tx.execute(
            "INSERT OR REPLACE INTO history_frames(agent_id, first_seq, last_seq, byte_start, byte_end)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![aid, f.first_seq, f.last_seq, f.byte_start, f.byte_end],
        )?;
    }
    tx.commit()?;
    Ok(())
}

pub fn prune_history(conn: &mut Connection, cutoff: i64) -> Result<u32> {
    let tx = conn.transaction()?;
    let n = tx.execute("DELETE FROM history_items WHERE created_at < ?1", [cutoff])? as u32;
    tx.execute(
        "DELETE FROM calls WHERE NOT EXISTS (SELECT 1 FROM history_items WHERE call_id_id = calls.id)",
        [],
    )?;
    tx.execute(
        "DELETE FROM history_frames WHERE agent_id NOT IN (SELECT DISTINCT agent_id FROM history_items)",
        [],
    )?;
    tx.execute(
        "DELETE FROM history_logs WHERE agent_id NOT IN (SELECT DISTINCT agent_id FROM history_items)",
        [],
    )?;
    tx.commit()?;
    checkpoint(conn)?;
    Ok(n)
}

pub fn checkpoint(conn: &mut Connection) -> Result<()> {
    conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)")?;
    Ok(())
}

pub fn index_status(conn: &Connection) -> Result<IndexStatus> {
    let sql = "SELECT
        (SELECT COUNT(*) FROM history_items),
        (SELECT COUNT(*) FROM history_items WHERE item_type IN (?1, ?2)),
        (SELECT COUNT(*) FROM calls c
         WHERE NOT EXISTS (SELECT 1 FROM history_items h WHERE h.call_id_id = c.id)),
        (SELECT COUNT(*) FROM history_items h
         WHERE result_seq IS NOT NULL
           AND NOT EXISTS (SELECT 1 FROM history_items r WHERE r.agent_id = h.agent_id AND r.seq = h.result_seq)),
        (SELECT COUNT(*) FROM history_logs l
         WHERE NOT EXISTS (SELECT 1 FROM history_items h WHERE h.agent_id = l.agent_id))
        + (SELECT COUNT(*) FROM history_frames f
           WHERE NOT EXISTS (SELECT 1 FROM history_items h WHERE h.agent_id = f.agent_id))";
    let (items, prose_items, orphan_calls, dangling_result_seq, orphan_locators): (
        i64,
        i64,
        i64,
        i64,
        i64,
    ) = conn.query_row(
        sql,
        params![
            ItemType::UserMessage as u8,
            ItemType::AssistantMessage as u8
        ],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
    )?;
    Ok(IndexStatus {
        schema_version: SCHEMA_VERSION,
        items,
        prose_items,
        orphan_calls,
        dangling_result_seq,
        orphan_locators,
    })
}

pub fn repair_index(conn: &mut Connection) -> Result<IndexRepair> {
    let tx = conn.transaction()?;
    let orphan_calls = tx.execute(
        "DELETE FROM calls WHERE NOT EXISTS (SELECT 1 FROM history_items WHERE call_id_id = calls.id)",
        [],
    )?;
    let dangling_result_seq = tx.execute(
        "UPDATE history_items SET result_seq = NULL
         WHERE result_seq IS NOT NULL
           AND NOT EXISTS (
               SELECT 1 FROM history_items r
               WHERE r.agent_id = history_items.agent_id AND r.seq = history_items.result_seq
           )",
        [],
    )?;
    let orphan_locators = tx.execute(
        "DELETE FROM history_logs WHERE NOT EXISTS (SELECT 1 FROM history_items WHERE agent_id = history_logs.agent_id)",
        [],
    )? + tx.execute(
        "DELETE FROM history_frames WHERE NOT EXISTS (SELECT 1 FROM history_items WHERE agent_id = history_frames.agent_id)",
        [],
    )?;
    tx.commit()?;
    Ok(IndexRepair {
        orphan_calls,
        dangling_result_seq,
        orphan_locators,
        items_removed: 0,
    })
}

const ITEM_SELECT: &str = "SELECT h.agent_id, h.seq, h.role, h.tool_id, h.call_id_id, h.result_seq, h.content, h.created_at, h.item_type, h.truncated, h.error, h.source_code, h.source_custom, a.name, t.name, c.call_id, r.seq
 FROM history_items h
 JOIN agents a ON a.id = h.agent_id
 LEFT JOIN tools t ON t.id = h.tool_id
 LEFT JOIN calls c ON c.id = h.call_id_id
 LEFT JOIN history_items r ON r.agent_id = h.agent_id AND r.seq = h.result_seq";

fn get_or_create_agent_id(conn: &Connection, agent_name: &str) -> rusqlite::Result<i64> {
    get_or_create_id(
        conn,
        "SELECT id FROM agents WHERE name = ?1",
        "INSERT INTO agents (name) VALUES (?1) ON CONFLICT(name) DO NOTHING",
        agent_name,
    )
}

fn get_agent_id(conn: &Connection, agent_name: &str) -> rusqlite::Result<Option<i64>> {
    let mut stmt = conn.prepare_cached("SELECT id FROM agents WHERE name = ?1")?;
    stmt.query_row(params![agent_name], |r| r.get::<_, i64>(0))
        .optional()
}

fn get_or_create_tool_id(
    conn: &Connection,
    tool_name: Option<&str>,
) -> rusqlite::Result<Option<i64>> {
    let Some(name) = tool_name.filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    get_or_create_id(
        conn,
        "SELECT id FROM tools WHERE name = ?1",
        "INSERT INTO tools (name) VALUES (?1) ON CONFLICT(name) DO NOTHING",
        name,
    )
    .map(Some)
}

fn get_or_create_call_id(
    conn: &Connection,
    call_id: Option<&str>,
) -> rusqlite::Result<Option<i64>> {
    let Some(id) = call_id.filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    get_or_create_id(
        conn,
        "SELECT id FROM calls WHERE call_id = ?1",
        "INSERT INTO calls (call_id) VALUES (?1) ON CONFLICT(call_id) DO NOTHING",
        id,
    )
    .map(Some)
}

fn get_or_create_id(
    conn: &Connection,
    select_sql: &str,
    insert_sql: &str,
    value: &str,
) -> rusqlite::Result<i64> {
    let mut stmt = conn.prepare_cached(select_sql)?;
    if let Some(id) = stmt
        .query_row(params![value], |r| r.get::<_, i64>(0))
        .optional()?
    {
        return Ok(id);
    }
    conn.execute(insert_sql, params![value])?;
    conn.query_row(select_sql, params![value], |r| r.get(0))
}

fn encode_source(s: Option<&str>) -> (u8, Option<String>) {
    match s {
        None | Some("") => (0, None),
        Some("user") => (1, None),
        Some("agent-instructions") => (2, None),
        Some("plugin") => (3, None),
        Some("skill-catalog") => (4, None),
        Some(other) => (5, Some(other.to_string())),
    }
}

fn decode_source(code: u8, custom: Option<String>) -> Option<String> {
    match code {
        1 => Some("user".to_string()),
        2 => Some("agent-instructions".to_string()),
        3 => Some("plugin".to_string()),
        4 => Some("skill-catalog".to_string()),
        5 => custom,
        _ => None,
    }
}

#[inline]
fn parse_item_seq(id: &str) -> Option<i64> {
    id.strip_prefix('i').unwrap_or(id).parse().ok()
}

#[inline]
fn format_item_id(seq: i64) -> String {
    format!("i{seq}")
}

fn role_code(role: Option<&str>) -> Option<u8> {
    role.map(|s| Role::parse(s) as u8)
}

fn row_to_item(r: &rusqlite::Row<'_>) -> rusqlite::Result<HistoryItemJs> {
    let role = Role::from_u8(r.get::<_, u8>(2)?);
    let typ = ItemType::from_u8(r.get::<_, u8>(8)?);
    let seq: i64 = r.get(1)?;
    Ok(HistoryItemJs {
        item_id: format_item_id(seq),
        agent_name: r.get(13)?,
        role: role.as_str().into(),
        tool_name: r.get(14)?,
        call_id: r.get(15)?,
        result_item: r.get::<_, Option<i64>>(16)?.map(format_item_id),
        content: r.get(6)?,
        created_at: r.get(7)?,
        item_type: typ.as_str().into(),
        seq,
        truncated: r.get::<_, i64>(9)? != 0,
        error: r.get(10)?,
        source: decode_source(r.get(11)?, r.get(12)?),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::init_unified_schema;
    use rusqlite::Connection;

    fn conn() -> Connection {
        let c = Connection::open_in_memory().unwrap();
        init_unified_schema(&c).unwrap();
        c
    }

    fn event(seq: i64, item_type: &str, content: &str) -> HistoryRecordEvent {
        HistoryRecordEvent {
            seq,
            created_at: 1000 + seq,
            item_type: item_type.to_string(),
            content: content.to_string(),
            tool_name: None,
            call_id: None,
            result_item: None,
            error: None,
            source: None,
        }
    }

    #[test]
    fn records_lists_searches_and_links_tool_calls() {
        let mut c = conn();
        let mut call = event(1, "tool/call", "read(path=a.txt)");
        call.tool_name = Some("read".into());
        call.call_id = Some("c1".into());
        let mut result = event(2, "tool/result", "ignored payload");
        result.call_id = Some("c1".into());
        record_history_batch(
            &mut c,
            "scope-a",
            2000,
            vec![
                event(0, "user/message", "hello needle"),
                call,
                result,
                event(3, "compaction/summary", "checkpoint prose"),
            ],
        )
        .unwrap();
        // A repeated batch is idempotent.
        record_history_batch(
            &mut c,
            "scope-a",
            2000,
            vec![event(0, "user/message", "hello needle")],
        )
        .unwrap();

        let list = list_history_items(&c, "scope-a", None, None, 10, false).unwrap();
        let items: Vec<(String, String, String)> = list
            .into_iter()
            .map(|v| (v.item_id, v.content, v.role))
            .collect();
        assert_eq!(
            items,
            vec![
                ("i0".into(), "hello needle".into(), "user".into()),
                ("i1".into(), "read(path=a.txt)".into(), "assistant".into()),
                ("i2".into(), String::new(), "tool".into()),
                // The compaction summary is stored but stays out of search.
                ("i3".into(), "checkpoint prose".into(), "system".into()),
            ]
        );

        // The tool result keeps its identity, resolves its tool through the call,
        // and the call points back at the result.
        let call_item = get_history_item(&c, "scope-a", "i1").unwrap().unwrap();
        assert_eq!(call_item.result_item.as_deref(), Some("i2"));
        let result_item = get_history_item(&c, "scope-a", "i2").unwrap().unwrap();
        assert_eq!(result_item.tool_name.as_deref(), Some("read"));
        assert!(get_history_item(&c, "scope-a", "i9").unwrap().is_none());

        // Only indexed text is searchable.
        let hits = search_history(&c, "scope-a", "a.txt", None, None, 10, false).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].item_id, "i1");
        assert!(
            search_history(&c, "scope-a", "checkpoint prose", None, None, 10, false)
                .unwrap()
                .is_empty()
        );

        // Filters.
        let tools = list_history_items(&c, "scope-a", None, Some("read"), 10, false).unwrap();
        assert_eq!(tools.len(), 2);
        let systems = list_history_items(&c, "scope-a", Some("system"), None, 10, false).unwrap();
        assert_eq!(systems[0].item_id, "i3");

        // Search is case-insensitive and literal.
        let upper = search_history(&c, "scope-a", "A.TXT", None, None, 10, false).unwrap();
        assert_eq!(upper.len(), 1);
        assert_eq!(upper[0].item_id, "i1");
    }

    #[test]
    fn search_matches_literally_not_as_a_wildcard_pattern() {
        let mut c = conn();
        record_history_batch(
            &mut c,
            "scope-a",
            200,
            vec![
                event(0, "user/message", "cache hit 100% now"),
                event(1, "user/message", "a_b literal"),
            ],
        )
        .unwrap();

        let percent = search_history(&c, "scope-a", "%", None, None, 10, false).unwrap();
        assert_eq!(percent.len(), 1);
        assert_eq!(percent[0].item_id, "i0");

        let underscore = search_history(&c, "scope-a", "_", None, None, 10, false).unwrap();
        assert_eq!(underscore.len(), 1);
        assert_eq!(underscore[0].item_id, "i1");
    }

    #[test]
    fn truncates_prose_at_the_character_cap() {
        let mut c = conn();
        record_history_batch(&mut c, "scope-a", 3, vec![event(0, "user/message", "abcd")]).unwrap();
        let item = get_history_item(&c, "scope-a", "i0").unwrap().unwrap();
        assert_eq!(item.content, "abc");
        assert!(item.truncated);
    }

    #[test]
    fn stores_frame_locators_and_resets_them() {
        let mut c = conn();
        record_history_batch(
            &mut c,
            "scope-a",
            2000,
            vec![event(0, "user/message", "hello")],
        )
        .unwrap();
        record_history_frames(
            &mut c,
            "scope-a",
            "/tmp/log.zstd",
            900,
            vec![
                HistoryFrame {
                    first_seq: 0,
                    last_seq: 4,
                    byte_start: 20,
                    byte_end: 200,
                },
                HistoryFrame {
                    first_seq: 5,
                    last_seq: 9,
                    byte_start: 200,
                    byte_end: 420,
                },
            ],
            true,
        )
        .unwrap();

        let state = get_history_log_state(&c, "scope-a").unwrap().unwrap();
        assert_eq!(state.path, "/tmp/log.zstd");
        assert_eq!(state.scanned_bytes, 900);
        let range = get_history_frame_range(&c, "scope-a", 6).unwrap().unwrap();
        assert_eq!(range.byte_start, 200);
        assert_eq!(range.byte_end, 420);
        assert!(get_history_frame_range(&c, "scope-a", 12)
            .unwrap()
            .is_none());

        // Append-only extension keeps the earlier frames.
        record_history_frames(
            &mut c,
            "scope-a",
            "/tmp/log.zstd",
            1200,
            vec![HistoryFrame {
                first_seq: 10,
                last_seq: 12,
                byte_start: 420,
                byte_end: 600,
            }],
            false,
        )
        .unwrap();
        assert_eq!(
            get_history_frame_range(&c, "scope-a", 0)
                .unwrap()
                .unwrap()
                .byte_end,
            200
        );

        // A reset (log rewritten from the start) drops every earlier locator.
        record_history_frames(
            &mut c,
            "scope-a",
            "/tmp/log.zstd",
            300,
            vec![HistoryFrame {
                first_seq: 0,
                last_seq: 2,
                byte_start: 20,
                byte_end: 300,
            }],
            true,
        )
        .unwrap();
        assert!(get_history_frame_range(&c, "scope-a", 6).unwrap().is_none());
        assert_eq!(
            get_history_frame_range(&c, "scope-a", 1)
                .unwrap()
                .unwrap()
                .byte_end,
            300
        );
    }

    #[test]
    fn index_status_and_repair_remove_orphans() {
        let mut c = conn();
        record_history_batch(
            &mut c,
            "scope-a",
            2000,
            vec![event(0, "user/message", "hello")],
        )
        .unwrap();
        c.execute("INSERT INTO calls(call_id) VALUES('orphan')", [])
            .unwrap();
        c.execute("UPDATE history_items SET result_seq = 99 WHERE seq = 0", [])
            .unwrap();

        let status = index_status(&c).unwrap();
        assert_eq!(status.schema_version, crate::db::SCHEMA_VERSION);
        assert_eq!(status.items, 1);
        assert_eq!(status.prose_items, 1);
        assert_eq!(status.orphan_calls, 1);
        assert_eq!(status.dangling_result_seq, 1);

        let repaired_report = repair_index(&mut c).unwrap();
        assert_eq!(repaired_report.orphan_calls, 1);
        assert_eq!(repaired_report.dangling_result_seq, 1);
        assert_eq!(repaired_report.items_removed, 0);

        let repaired = index_status(&c).unwrap();
        assert_eq!(repaired.orphan_calls, 0);
        assert_eq!(repaired.dangling_result_seq, 0);
    }
}
