//! Serializable DTOs for session history records, frame locators, and index diagnostics.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistorySearchMatchJs {
    pub item_id: String,
    pub agent_name: String,
    pub role: String,
    pub tool_name: Option<String>,
    pub call_id: Option<String>,
    pub result_item: Option<String>,
    pub snippet: String,
    pub score: f64,
    pub created_at: i64,
    pub content: String,
    pub item_type: String,
    pub seq: i64,
    pub truncated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryItemJs {
    pub item_id: String,
    pub agent_name: String,
    pub role: String,
    pub tool_name: Option<String>,
    pub call_id: Option<String>,
    pub result_item: Option<String>,
    pub content: String,
    pub created_at: i64,
    pub item_type: String,
    pub seq: i64,
    pub truncated: bool,
    pub error: Option<String>,
    pub source: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryRecordEvent {
    pub seq: i64,
    pub created_at: i64,
    pub item_type: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub call_id: Option<String>,
    #[serde(default)]
    pub result_item: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HistoryLogState {
    pub path: String,
    pub scanned_bytes: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HistoryFrameRange {
    pub byte_start: i64,
    pub byte_end: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct IndexStatus {
    pub schema_version: i64,
    pub items: i64,
    pub prose_items: i64,
    pub orphan_calls: i64,
    pub dangling_result_seq: i64,
    pub orphan_locators: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct IndexRepair {
    pub orphan_calls: usize,
    pub dangling_result_seq: usize,
    pub orphan_locators: usize,
    pub items_removed: usize,
}
