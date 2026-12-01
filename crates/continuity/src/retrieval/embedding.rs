//! Canonical dense-retrieval embedding input and the on-disk cache encoding.
//!
//! There is exactly **one** definition of "what text is embedded for a note"
//! (`semantic_embedding_input`) and exactly **one** definition of "what a cached vector
//! looks like on disk" (`encode_f16_le` / `decode_f16_le`). All note write and
//! migration paths derive both the text and the cache key through these functions.

use regex::Regex;
use std::sync::LazyLock;

/// First line of the human-readable banner that supersession prepends to a
/// note body. The banner is presentation only: it must not become part of the
/// semantic embedding input.
pub const SUPERSESSION_BANNER_MARKER: &str = "> **DEPRECATION & SUPERSEDED NOTICE:**";

/// FNV-1a 64-bit hash. Deterministic across processes and Rust releases (unlike
/// `std::collections::hash_map::DefaultHasher`, whose algorithm is unspecified),
/// which is what an on-disk cache key needs.
pub const FNV1A64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// Canonical dense-retrieval input for a note.
///
/// Drives both document embedding and `input_hash`.
pub fn semantic_embedding_input(title: &str, body: &str) -> String {
    let semantic_body = extract_semantic_body(body);
    let title_clean = title.trim();
    if semantic_body.is_empty() {
        title_clean.to_string()
    } else {
        format!("{} {}", title_clean, semantic_body)
    }
}

/// Extracts deterministic semantic prose and content from note body.
///
/// Excludes:
/// - YAML frontmatter
/// - Supersession / deprecation banner
/// - `## Sources` section
/// - Reference-only `## Wikilinks` and `## Concepts & Wikilinks` sections
/// - Provenance-only `## Evidence & Context` sections
/// - Standalone machine provenance lines (e.g. `- Session: ...`, `- Turn: ...`)
pub fn extract_semantic_body(body: &str) -> String {
    let without_fm = strip_frontmatter(body);
    let without_banner = strip_supersession_banner(without_fm);
    let sections = split_h2_sections(without_banner);

    let mut out_chunks: Vec<String> = Vec::new();
    for (header, lines) in sections {
        let h_lower = header.map(|h| h.to_ascii_lowercase()).unwrap_or_default();
        if h_lower == "## sources" {
            continue;
        }
        if h_lower == "## wikilinks" || h_lower == "## concepts & wikilinks" {
            push_filtered_section(&mut out_chunks, header, lines, is_reference_line, false);
            continue;
        }
        if h_lower == "## evidence & context" || h_lower == "## evidence and context" {
            push_filtered_section(&mut out_chunks, header, lines, is_provenance_line, false);
            continue;
        }
        push_filtered_section(&mut out_chunks, header, lines, is_provenance_line, true);
    }

    out_chunks.join("\n\n").trim().to_string()
}

/// Format the human-readable supersession banner prepended to a superseded note body.
pub fn format_supersession_banner(target_id: &str) -> String {
    format!(
        "{SUPERSESSION_BANNER_MARKER}\n> This note has been superseded by [[{target_id}]]. Please refer to the updated specification.\n\n"
    )
}

/// Remove a leading supersession banner (plus its trailing blank line) from a
/// note body. Returns the body unchanged when no well-formed banner is present.
pub fn strip_supersession_banner(body: &str) -> &str {
    let trimmed = body.trim_start();
    let rest = match trimmed.strip_prefix(SUPERSESSION_BANNER_MARKER) {
        Some(rest) => rest,
        None => return body,
    };
    match rest.find("\n\n") {
        Some(idx) => rest[idx + 2..].trim_start_matches('\n'),
        None => body,
    }
}

/// Locate YAML frontmatter range in markdown body text.
/// Returns `Some((fm_start, fm_end, body_content_start))` if frontmatter delimiters are present.
pub fn find_frontmatter(body: &str) -> Option<(usize, usize, usize)> {
    let rest = body
        .strip_prefix("---\r\n")
        .or_else(|| body.strip_prefix("---\n"))?;
    let fm_start = body.len() - rest.len();
    let closing_idx = rest.find("\n---")?;
    let fm_end = fm_start + closing_idx;
    let after_closing = &rest[closing_idx + 4..];
    let after_ws = after_closing.trim_start_matches([' ', '\t']);
    let after_nl = after_ws
        .strip_prefix("\r\n")
        .or_else(|| after_ws.strip_prefix('\n'))
        .unwrap_or(after_ws);
    let content_start = body.len() - after_nl.len();
    Some((fm_start, fm_end, content_start))
}

/// Strip leading YAML frontmatter (`--- ... ---`) from a note body.
pub fn strip_frontmatter(body: &str) -> &str {
    let trimmed = body.trim_start();
    match find_frontmatter(trimmed) {
        Some((_, _, content_start)) => &trimmed[content_start..],
        None => body,
    }
}

/// Check if a line is a standalone machine provenance marker (e.g. Session ID, Turn).
pub fn is_provenance_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() {
        return false;
    }
    PROVENANCE_RE.is_match(t) || UUID_LINE_RE.is_match(t)
}

/// Check if a line is a reference bullet (wikilink or raw ID/path bullet).
pub fn is_reference_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() {
        return false;
    }
    if is_provenance_line(t) {
        return true;
    }
    if BULLET_WIKILINK_RE.is_match(t) {
        return true;
    }
    REF_PREFIX_RE.is_match(t)
}

/// Hex-encoded FNV-1a 64 of `text`, stored alongside a cached vector so a
/// stale vector can be detected without re-embedding.
pub fn input_hash(text: &str) -> String {
    format!("{:016x}", fnv1a64(text.as_bytes()))
}

pub fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_extend(FNV1A64_OFFSET_BASIS, bytes)
}

/// Continue an FNV-1a 64 hash: `fnv1a64_extend(fnv1a64(a), b) == fnv1a64(a ++ b)`
/// without materialising the concatenation (used to identify multi-file models).
pub fn fnv1a64_extend(mut hash: u64, bytes: &[u8]) -> u64 {
    for b in bytes {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Encode f16 bit patterns as little-endian bytes (2 bytes per element).
pub fn encode_f16_le(vec: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 2);
    for v in vec {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Decode little-endian bytes produced by [`encode_f16_le`].
pub fn decode_f16_le(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn split_h2_sections(text: &str) -> Vec<(Option<&str>, Vec<&str>)> {
    let mut sections: Vec<(Option<&str>, Vec<&str>)> = Vec::new();
    let mut current_header: Option<&str> = None;
    let mut current_lines: Vec<&str> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("## ") {
            if current_header.is_some() || !current_lines.is_empty() {
                sections.push((current_header, std::mem::take(&mut current_lines)));
            }
            current_header = Some(trimmed);
        } else {
            current_lines.push(line);
        }
    }
    if current_header.is_some() || !current_lines.is_empty() {
        sections.push((current_header, current_lines));
    }
    sections
}

fn push_filtered_section(
    out_chunks: &mut Vec<String>,
    header: Option<&str>,
    lines: Vec<&str>,
    is_noise: fn(&str) -> bool,
    keep_empty_header: bool,
) {
    if !keep_empty_header
        && lines
            .iter()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .all(is_noise)
    {
        return;
    }
    let kept: Vec<&str> = lines.into_iter().filter(|l| !is_noise(l)).collect();
    let sec_text = kept.join("\n").trim().to_string();
    if !sec_text.is_empty() || (keep_empty_header && header.is_some()) {
        if let Some(h) = header {
            out_chunks.push(h.to_string());
        }
        if !sec_text.is_empty() {
            out_chunks.push(sec_text);
        }
    }
}

static PROVENANCE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^[-*]?\s*(session(\s*id)?:\s*(session:)?([0-9a-fA-F-]+|audit[0-9a-fA-F-]+)|turn:\s*\d+)\s*$")
        .expect("valid provenance regex")
});

static UUID_LINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^[-*]?\s*([0-9a-fA-F-]{32,36}\s*)+$").expect("valid uuid line regex")
});

static REF_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^[-*]\s*(digest/|daily/|concept/|session:|topic/)[a-zA-Z0-9_/.-]+\s*$")
        .expect("valid ref prefix regex")
});

static BULLET_WIKILINK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(\s*[-*]\s*)\[\[([^\]\|#]+)(?:[\|#]([^\]]*))?\]\]\s*$")
        .expect("valid bullet wikilink regex")
});

#[cfg(test)]
mod tests {
    use super::*;

    const BANNER: &str = "> **DEPRECATION & SUPERSEDED NOTICE:**\n> This note has been superseded by [[digest/wiki/new]]. Please refer to the updated specification.\n\n";

    #[test]
    fn format_supersession_banner_matches_canonical_shape() {
        let banner = format_supersession_banner("digest/wiki/new");
        assert_eq!(banner, BANNER);
        let original = "# Old design\n\nOriginal content.";
        let superseded = format!("{}{}", banner, original);
        assert_eq!(strip_supersession_banner(&superseded), original);
    }

    #[test]
    fn semantic_embedding_input_excludes_frontmatter() {
        let body = "---\ntitle: Foo\nturn: 5\nstatus: active\n---\n\n# Foo\n\n## Summary\nImportant summary.";
        let input = semantic_embedding_input("Foo", body);
        assert!(!input.contains("turn: 5"));
        assert!(!input.contains("status: active"));
        assert!(input.contains("Important summary."));
    }

    #[test]
    fn semantic_embedding_input_excludes_sources() {
        let body = "# Note\n\n## Summary\nSummary.\n\n## Sources\n- Observed in [[daily/2026-09-22/foo]], [[daily/2026-09-22/bar]].\n";
        let input = semantic_embedding_input("Note", body);
        assert!(!input.contains("## Sources"));
        assert!(!input.contains("Observed in"));
        assert!(input.contains("Summary."));
    }

    #[test]
    fn semantic_embedding_input_excludes_reference_only_wikilinks() {
        let body = "# Note\n\n## Summary\nSummary.\n\n## Wikilinks\n- [[digest/valid]]\n- [[digest/other]]\n";
        let input = semantic_embedding_input("Note", body);
        assert!(!input.contains("## Wikilinks"));
        assert!(!input.contains("digest/valid"));
        assert!(!input.contains("digest/other"));
        assert!(input.contains("Summary."));
    }

    #[test]
    fn semantic_body_keeps_prose_in_mixed_reference_and_evidence_sections() {
        let body = "  ## Wikilinks\n- [[digest/valid]]\nUseful context.\n\n## Evidence & Context\n- Turn: 42\nObserved behavior.\n\n## Sources\nDiscard this.\n\n## Empty";
        assert_eq!(
            extract_semantic_body(body),
            "## Wikilinks\n\nUseful context.\n\n## Evidence & Context\n\nObserved behavior.\n\n## Empty",
        );
    }

    #[test]
    fn semantic_embedding_input_excludes_lifecycle_banner() {
        let body = format!("{}# Note\n\n## Summary\nSummary text.", BANNER);
        let input = semantic_embedding_input("Note", &body);
        assert!(!input.contains("DEPRECATION & SUPERSEDED NOTICE"));
        assert!(input.contains("Summary text."));
    }

    #[test]
    fn semantic_prose_remains_included() {
        let body = "# Note\n\n## Summary\nCritical system architecture.\n\n## Facts\n- Fact 1: Fast.\n- Related concepts: prefix caching, session affinity.\n";
        let input = semantic_embedding_input("Note", body);
        assert!(input.contains("Critical system architecture."));
        assert!(input.contains("Fact 1: Fast."));
        assert!(input.contains("prefix caching, session affinity"));
    }

    #[test]
    fn input_hash_matches_semantic_embedding_input() {
        let body = "# Title\n\n## Summary\nProse.";
        let input = semantic_embedding_input("Title", body);
        assert_eq!(
            input_hash(&input),
            input_hash(&semantic_embedding_input("Title", body))
        );
    }

    #[test]
    fn metadata_link_only_edits_do_not_change_semantic_input_hash() {
        let body1 = "---\nturn: 1\n---\n\n# Design\n\n## Summary\nArchitecture overview.\n\n## Wikilinks\n- [[digest/a]]\n\n## Sources\n- Observed in [[daily/1]].\n\n## Evidence & Context\n- Session: session:12345678-1234-1234-1234-123456789abc\n- Turn: 1\n";
        let body2 = "---\nturn: 2\nstatus: superseded\n---\n\n# Design\n\n## Summary\nArchitecture overview.\n\n## Wikilinks\n- [[digest/b]]\n- [[digest/c]]\n\n## Sources\n- Observed in [[daily/2]].\n\n## Evidence & Context\n- Session: session:87654321-4321-4321-4321-cba987654321\n- Turn: 2\n";
        assert_eq!(
            semantic_embedding_input("Design", body1),
            semantic_embedding_input("Design", body2)
        );
        assert_eq!(
            input_hash(&semantic_embedding_input("Design", body1)),
            input_hash(&semantic_embedding_input("Design", body2))
        );
    }

    #[test]
    fn semantic_prose_edits_do_change_semantic_input_hash() {
        let body1 = "# Design\n\n## Summary\nVersion one.";
        let body2 = "# Design\n\n## Summary\nVersion two.";
        assert_ne!(
            semantic_embedding_input("Design", body1),
            semantic_embedding_input("Design", body2)
        );
        assert_ne!(
            input_hash(&semantic_embedding_input("Design", body1)),
            input_hash(&semantic_embedding_input("Design", body2))
        );
    }

    #[test]
    fn f16_roundtrip_and_hash_are_stable() {
        let vec = vec![0u16, 1, 0x3c00, 0xbc00, u16::MAX];
        assert_eq!(decode_f16_le(&encode_f16_le(&vec)), vec);
        assert_eq!(encode_f16_le(&vec).len(), vec.len() * 2);
        assert_eq!(input_hash("abc"), input_hash("abc"));
        assert_ne!(input_hash("abc"), input_hash("abd"));
        assert_eq!(fnv1a64(b""), FNV1A64_OFFSET_BASIS);
        let mut joined = b"hello".to_vec();
        joined.extend_from_slice(b"world");
        assert_eq!(
            fnv1a64_extend(fnv1a64(b"hello"), b"world"),
            fnv1a64(&joined)
        );
    }
}
