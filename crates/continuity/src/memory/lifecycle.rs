//! Single owner of note temporal visibility.
//!
//! The Current rule ("a note is part of the current timeline unless it has been
//! superseded") is enforced in two representations: SQL, where retrieval applies
//! it before the candidate `LIMIT`, and Rust, where Dream matching filters its
//! candidate list. Both are derived from [`SUPERSEDED_STATUS`] here so the two
//! representations cannot drift apart.

use rusqlite::{params, Connection, OptionalExtension};

use crate::error::{ContinuityError, Result};
pub use crate::retrieval::embedding::{find_frontmatter, strip_frontmatter};
use crate::retrieval::embedding::{format_supersession_banner, SUPERSESSION_BANNER_MARKER};

/// Value of `notes.status` that retires a note from the current timeline.
pub const SUPERSEDED_STATUS: &str = "superseded";

/// Rust representation of the Current rule.
pub fn is_current(status: &str) -> bool {
    status != SUPERSEDED_STATUS
}

/// SQL representation of the Current rule for a `notes` alias in a query.
///
/// `current_sql_predicate("n")` yields `n.status != 'superseded'`.
pub fn current_sql_predicate(notes_alias: &str) -> String {
    format!("{notes_alias}.status != '{SUPERSEDED_STATUS}'")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedFrontmatter {
    pub status: Option<String>,
    pub superseded_by: Option<String>,
}

/// Parse explicit lifecycle fields (`status`, `superseded_by`) from frontmatter in body.
pub fn parse_frontmatter_lifecycle(body: &str) -> Option<ParsedFrontmatter> {
    let (fm_start, fm_end, _) = find_frontmatter(body)?;
    let fm_str = &body[fm_start..fm_end];

    let mut status: Option<String> = None;
    let mut superseded_by: Option<String> = None;

    for line in fm_str.lines() {
        let line = line.trim();
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_lowercase();
            let val = v.trim().trim_matches('"').trim_matches('\'').trim();
            match key.as_str() {
                "status" => status = Some(val.to_lowercase()),
                "superseded_by" if !val.is_empty() => {
                    superseded_by = Some(val.to_string());
                }
                _ => {}
            }
        }
    }

    Some(ParsedFrontmatter {
        status,
        superseded_by,
    })
}

/// Synchronize frontmatter representation in `body` with the authoritative status & superseded_by.
///
/// Preserves all other frontmatter fields and text formatting verbatim.
/// If `body` has no frontmatter, it is returned unchanged.
pub fn sync_frontmatter(
    body: &str,
    target_status: &str,
    target_superseded_by: Option<&str>,
) -> String {
    let (fm_start, fm_end, _) = match find_frontmatter(body) {
        Some(range) => range,
        None => return body.to_string(),
    };

    let prefix = &body[..fm_start];
    let fm_str = &body[fm_start..fm_end];
    let suffix = &body[fm_end..];

    let mut new_lines = Vec::new();
    let mut found_status = false;
    let mut found_superseded_by = false;

    let target_is_superseded = target_status == SUPERSEDED_STATUS;

    for line in fm_str.lines() {
        let trimmed = line.trim();
        if let Some((k, _)) = trimmed.split_once(':') {
            let key = k.trim().to_lowercase();
            if key == "status" {
                new_lines.push(format!("status: {target_status}"));
                found_status = true;
                continue;
            } else if key == "superseded_by" {
                if target_is_superseded {
                    if let Some(sb) = target_superseded_by {
                        new_lines.push(format!("superseded_by: {sb}"));
                        found_superseded_by = true;
                    }
                }
                // When status is active, omit superseded_by line
                continue;
            }
        }
        new_lines.push(line.to_string());
    }

    if !found_status {
        new_lines.push(format!("status: {target_status}"));
    }

    if target_is_superseded && !found_superseded_by {
        if let Some(sb) = target_superseded_by {
            new_lines.push(format!("superseded_by: {sb}"));
        }
    }

    let nl = if fm_str.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let new_fm = new_lines.join(nl);

    format!("{prefix}{new_fm}{suffix}")
}

/// Synchronize body frontmatter and apply the presentation supersession banner.
///
/// For notes with frontmatter, preserves canonical frontmatter at the head of the file
/// and places the deprecation banner immediately following the frontmatter.
pub fn sync_body_for_supersession(old_body: &str, target_id: &str) -> String {
    let synced = sync_frontmatter(old_body, SUPERSEDED_STATUS, Some(target_id));
    if synced.contains(SUPERSESSION_BANNER_MARKER) {
        return synced;
    }

    let deprecation_banner = format_supersession_banner(target_id);
    if let Some((_, _, content_start)) = find_frontmatter(&synced) {
        let head = &synced[..content_start];
        let content = &synced[content_start..];
        format!("{head}{deprecation_banner}{content}")
    } else {
        format!("{deprecation_banner}{synced}")
    }
}

/// Validate that a note does not supersede itself, have an empty target, or form a direct cycle.
pub fn validate_supersession_target(
    note_id: &str,
    target_id: &str,
    conn: &Connection,
) -> Result<()> {
    let trimmed = target_id.trim();
    if trimmed.is_empty() {
        return Err(ContinuityError::InvalidInput(
            "supersession target cannot be empty".to_string(),
        ));
    }
    if note_id == trimmed {
        return Err(ContinuityError::InvalidInput(format!(
            "note '{note_id}' cannot supersede itself"
        )));
    }

    let existing_sup: Option<String> = conn
        .query_row(
            "SELECT superseded_by FROM notes WHERE id = ?1",
            params![trimmed],
            |row| row.get(0),
        )
        .optional()?
        .flatten();
    if existing_sup.as_deref() == Some(note_id) {
        return Err(ContinuityError::InvalidInput(format!(
            "cycle detected: '{note_id}' and '{trimmed}' cannot supersede each other"
        )));
    }

    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_frontmatter_lifecycle_normal() {
        let md = "---\ntitle: \"Test\"\nstatus: superseded\nsuperseded_by: digest/wiki/new\n---\n# Content";
        let parsed = parse_frontmatter_lifecycle(md).unwrap();
        assert_eq!(parsed.status.as_deref(), Some("superseded"));
        assert_eq!(parsed.superseded_by.as_deref(), Some("digest/wiki/new"));
    }

    #[test]
    fn parse_frontmatter_lifecycle_quoted_and_cased() {
        let md = "---\nTitle: \"Test\"\nSTATUS: \"SUPERSEDED\"\nSUPERSEDED_BY: 'digest/wiki/new'\n---\n# Content";
        let parsed = parse_frontmatter_lifecycle(md).unwrap();
        assert_eq!(parsed.status.as_deref(), Some("superseded"));
        assert_eq!(parsed.superseded_by.as_deref(), Some("digest/wiki/new"));
    }

    #[test]
    fn sync_frontmatter_updates_active_to_superseded() {
        let md = "---\ntitle: \"Test\"\nstatus: active\ncorroborations: 3\n---\n# Content";
        let synced = sync_frontmatter(md, "superseded", Some("digest/wiki/new"));
        assert!(synced.contains("status: superseded"));
        assert!(synced.contains("superseded_by: digest/wiki/new"));
        assert!(synced.contains("corroborations: 3"));
        assert!(synced.ends_with("# Content"));
    }

    #[test]
    fn sync_frontmatter_removes_superseded_by_when_active() {
        let md = "---\ntitle: \"Test\"\nstatus: superseded\nsuperseded_by: digest/wiki/new\n---\n# Content";
        let synced = sync_frontmatter(md, "active", None);
        assert!(synced.contains("status: active"));
        assert!(!synced.contains("superseded_by:"));
    }

    #[test]
    fn sync_frontmatter_no_fm_is_untouched() {
        let raw = "# Just a daily note\nTurn content";
        let synced = sync_frontmatter(raw, "superseded", Some("digest/wiki/new"));
        assert_eq!(synced, raw);
    }

    #[test]
    fn sync_body_for_supersession_places_banner_after_fm() {
        let md = "---\ntitle: \"Test\"\nstatus: active\n---\n\n# Body heading";
        let result = sync_body_for_supersession(md, "digest/wiki/new");
        assert!(result.starts_with("---\n"));
        assert!(result.contains("status: superseded\nsuperseded_by: digest/wiki/new\n---"));
        assert!(result.contains(SUPERSESSION_BANNER_MARKER));
        assert!(result.contains("[[digest/wiki/new]]"));
        assert!(result.ends_with("# Body heading"));
    }
}
