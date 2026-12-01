//! Deterministic Markdown navigation views (architecture, concepts, conventions, decisions) over active digests.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

use crate::error::Result;
use crate::memory::lifecycle::{is_current, strip_frontmatter, SUPERSEDED_STATUS};
use crate::memory::models::NoteDetail;
use crate::memory::wikilinks::extract_wikilinks;
use crate::memory::Db;
use crate::retrieval::embedding::strip_supersession_banner;
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ViewSummary {
    pub name: String,
    pub title: String,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ViewDetail {
    pub name: String,
    pub title: String,
    pub markdown: String,
    pub note_count: usize,
}

/// Lists all available deterministic project-memory navigation views.
pub fn list_available_views() -> Vec<ViewSummary> {
    vec![
        ViewSummary {
            name: "architecture".to_string(),
            title: "Architecture & Components".to_string(),
            description: "Subsystems, responsibilities, boundaries, and module relationships"
                .to_string(),
        },
        ViewSummary {
            name: "concepts".to_string(),
            title: "Core Concepts".to_string(),
            description: "Domain abstractions, models, and ubiquitous vocabulary".to_string(),
        },
        ViewSummary {
            name: "conventions".to_string(),
            title: "Conventions & Procedures".to_string(),
            description: "Workflows, runbooks, testing patterns, and behavioral rules".to_string(),
        },
        ViewSummary {
            name: "decisions".to_string(),
            title: "Key Decisions & Rationale".to_string(),
            description: "Settled architectural decisions, rationale, and supersession history"
                .to_string(),
        },
    ]
}

/// Normalizes a requested view name alias.
pub fn canonicalize_view_name(name: &str) -> Option<&'static str> {
    let clean = name.trim().to_ascii_lowercase();
    match clean.as_str() {
        "architecture" | "components" | "component-map" | "component_map" => Some("architecture"),
        "concepts" | "core-concepts" | "core_concepts" => Some("concepts"),
        "conventions" | "procedures" | "conventions-and-patterns" | "conventions_patterns" => {
            Some("conventions")
        }
        "decisions" | "rationale" | "key-decisions" | "key_decisions" => Some("decisions"),
        _ => None,
    }
}

/// Generates a view detail by canonical or aliased name.
pub fn generate_view(db: &Db, name: &str) -> Result<Option<ViewDetail>> {
    let Some(canonical) = canonicalize_view_name(name) else {
        return Ok(None);
    };

    let digest_notes = db.get_notes_by_prefix("digest/")?;

    let detail = match canonical {
        "architecture" => render_architecture_view(&digest_notes),
        "concepts" => render_concepts_view(&digest_notes),
        "conventions" => render_conventions_view(&digest_notes),
        "decisions" => render_decisions_view(&digest_notes),
        _ => unreachable!(),
    };

    Ok(Some(detail))
}

/// Compiles the Architecture & Components navigation view.
pub fn render_architecture_view(notes: &[NoteDetail]) -> ViewDetail {
    let mut wiki_notes: Vec<&NoteDetail> = notes
        .iter()
        .filter(|n| n.id.starts_with("digest/wiki/") && is_current(&n.status))
        .collect();
    wiki_notes.sort_by(|a, b| a.id.cmp(&b.id));

    let mut out = String::new();
    out.push_str("# Architecture & Components\n\n");
    out.push_str(
        "Deterministic overview compiled from active architecture and subsystem notes.\n\n",
    );

    if wiki_notes.is_empty() {
        out.push_str("No active architecture notes recorded in memory.\n");
    } else {
        for note in &wiki_notes {
            let summary = extract_summary_paragraph(&note.body);
            out.push_str(&format!("### [[{}]] — {}\n", note.id, note.title));
            out.push_str(&format!("{}\n", summary));

            // Extract links to other architecture / wiki notes
            let links = extract_wikilinks(&note.body);
            let related_links: Vec<String> = links
                .into_iter()
                .filter(|l| l.as_str() != note.id.as_str() && !l.starts_with("daily/"))
                .map(|l| format!("[[{}]]", l))
                .collect();

            if !related_links.is_empty() {
                out.push_str(&format!(
                    "\n- **Dependencies & Related:** {}\n",
                    related_links.join(", ")
                ));
            }
            out.push('\n');
        }
    }

    ViewDetail {
        name: "architecture".to_string(),
        title: "Architecture & Components".to_string(),
        markdown: out.trim_end().to_string(),
        note_count: wiki_notes.len(),
    }
}

/// Compiles the Core Concepts navigation view (alphabetical glossary).
pub fn render_concepts_view(notes: &[NoteDetail]) -> ViewDetail {
    let mut concept_notes: Vec<&NoteDetail> = notes
        .iter()
        .filter(|n| n.id.starts_with("digest/wiki/") && is_current(&n.status))
        .collect();
    concept_notes.sort_by_key(|a| a.title.to_lowercase());

    let mut out = String::new();
    out.push_str("# Core Concepts & Domain Terminology\n\n");
    out.push_str("Alphabetical glossary of domain abstractions, models, and ubiquitous terms compiled from active digest notes.\n\n");

    if concept_notes.is_empty() {
        out.push_str("No active concept notes recorded in memory.\n");
    } else {
        for note in &concept_notes {
            let summary = extract_summary_paragraph(&note.body);
            out.push_str(&format!(
                "- **[[{}]]** ({}): {}\n",
                note.id, note.title, summary
            ));
        }
    }

    ViewDetail {
        name: "concepts".to_string(),
        title: "Core Concepts".to_string(),
        markdown: out.trim_end().to_string(),
        note_count: concept_notes.len(),
    }
}

/// Compiles the Conventions & Procedures navigation view.
pub fn render_conventions_view(notes: &[NoteDetail]) -> ViewDetail {
    let mut procedure_notes: Vec<&NoteDetail> = notes
        .iter()
        .filter(|n| n.id.starts_with("digest/procedure/") && is_current(&n.status))
        .collect();
    procedure_notes.sort_by(|a, b| a.title.cmp(&b.title));

    let mut personal_notes: Vec<&NoteDetail> = notes
        .iter()
        .filter(|n| n.id.starts_with("digest/personal/") && is_current(&n.status))
        .collect();
    personal_notes.sort_by(|a, b| a.title.cmp(&b.title));

    let mut out = String::new();
    out.push_str("# Conventions & Procedures\n\n");
    out.push_str("Workflows, runbooks, testing patterns, and behavioral rules compiled from active digest notes.\n\n");

    out.push_str("## Procedures & Workflows\n\n");
    if procedure_notes.is_empty() {
        out.push_str("No active procedure notes recorded.\n\n");
    } else {
        for note in &procedure_notes {
            let summary = extract_summary_paragraph(&note.body);
            out.push_str(&format!(
                "- **[[{}]]** ({}): {}\n",
                note.id, note.title, summary
            ));
        }
        out.push('\n');
    }

    out.push_str("## Project Conventions & Rules\n\n");
    if personal_notes.is_empty() {
        out.push_str("No active convention notes recorded.\n");
    } else {
        for note in &personal_notes {
            let summary = extract_summary_paragraph(&note.body);
            out.push_str(&format!(
                "- **[[{}]]** ({}): {}\n",
                note.id, note.title, summary
            ));
        }
    }

    ViewDetail {
        name: "conventions".to_string(),
        title: "Conventions & Procedures".to_string(),
        markdown: out.trim_end().to_string(),
        note_count: procedure_notes.len() + personal_notes.len(),
    }
}

/// Compiles the Key Decisions & Rationale navigation view.
pub fn render_decisions_view(notes: &[NoteDetail]) -> ViewDetail {
    let mut active_decisions: Vec<&NoteDetail> = notes
        .iter()
        .filter(|n| {
            (n.id.starts_with("digest/wiki/") || n.id.starts_with("digest/personal/"))
                && is_current(&n.status)
        })
        .collect();
    active_decisions.sort_by(|a, b| a.title.cmp(&b.title));

    let mut superseded_notes: Vec<&NoteDetail> = notes
        .iter()
        .filter(|n| n.status == SUPERSEDED_STATUS && n.superseded_by.is_some())
        .collect();
    superseded_notes.sort_by_key(|b| std::cmp::Reverse(b.updated_at));

    let mut out = String::new();
    out.push_str("# Key Decisions & Rationale\n\n");
    out.push_str(
        "Settled technical choices, design invariants, and historical supersession records.\n\n",
    );

    out.push_str("## Active Decisions & Invariants\n\n");
    if active_decisions.is_empty() {
        out.push_str("No active decision notes recorded.\n\n");
    } else {
        for note in &active_decisions {
            let summary = extract_summary_paragraph(&note.body);
            out.push_str(&format!(
                "- **[[{}]]** ({}): {}\n",
                note.id, note.title, summary
            ));
        }
        out.push('\n');
    }

    out.push_str("## Supersession History (Changelog)\n\n");
    if superseded_notes.is_empty() {
        out.push_str("No historical supersessions recorded.\n");
    } else {
        let mut seen = HashSet::new();
        for note in &superseded_notes {
            if let Some(ref target) = note.superseded_by {
                let key = format!("{}->{}", note.id, target);
                if seen.insert(key) {
                    let summary = extract_summary_paragraph(&note.body);
                    out.push_str(&format!(
                        "- [[{}]] ↳ Supersedes: [[{}]] ({}) — {}\n",
                        target, note.id, note.title, summary
                    ));
                }
            }
        }
    }

    ViewDetail {
        name: "decisions".to_string(),
        title: "Key Decisions & Rationale".to_string(),
        markdown: out.trim_end().to_string(),
        note_count: active_decisions.len() + superseded_notes.len(),
    }
}

/// Extracts a clean 1-2 sentence definition or summary paragraph from note body markdown.
pub fn extract_summary_paragraph(body: &str) -> String {
    let no_fm = strip_frontmatter(body);
    let no_banner = strip_supersession_banner(no_fm);

    let mut current_paragraph = Vec::new();
    let mut in_code_block = false;

    for line in no_banner.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_code_block = !in_code_block;
            continue;
        }
        if in_code_block {
            continue;
        }
        if trimmed.starts_with('#') {
            // Heading encountered. If we already collected paragraph text, finish it.
            if !current_paragraph.is_empty() {
                break;
            }
            continue;
        }
        if trimmed.starts_with("---") {
            continue;
        }
        if trimmed.is_empty() {
            if !current_paragraph.is_empty() {
                break;
            }
            continue;
        }
        // Skip metadata lines or list markers if leading
        let clean_line = trimmed.trim_start_matches(['-', '*', '•']);
        let clean_line = clean_line.trim();
        if !clean_line.is_empty() {
            current_paragraph.push(clean_line);
        }
    }

    if current_paragraph.is_empty() {
        "No summary available.".to_string()
    } else {
        current_paragraph.join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_note(
        id: &str,
        title: &str,
        body: &str,
        status: &str,
        superseded_by: Option<&str>,
    ) -> NoteDetail {
        NoteDetail {
            id: id.to_string(),
            title: title.to_string(),
            category: "digest".to_string(),
            body: body.to_string(),
            metadata: None,
            status: status.to_string(),
            superseded_by: superseded_by.map(ToString::to_string),
            created_at: 1000,
            updated_at: 2000,
            backlinks: Vec::new(),
            wikilinks: Vec::new(),
        }
    }

    #[test]
    fn test_canonicalize_view_name() {
        assert_eq!(canonicalize_view_name("architecture"), Some("architecture"));
        assert_eq!(canonicalize_view_name("components"), Some("architecture"));
        assert_eq!(
            canonicalize_view_name("component-map"),
            Some("architecture")
        );
        assert_eq!(canonicalize_view_name("concepts"), Some("concepts"));
        assert_eq!(canonicalize_view_name("core-concepts"), Some("concepts"));
        assert_eq!(canonicalize_view_name("conventions"), Some("conventions"));
        assert_eq!(canonicalize_view_name("procedures"), Some("conventions"));
        assert_eq!(canonicalize_view_name("decisions"), Some("decisions"));
        assert_eq!(canonicalize_view_name("rationale"), Some("decisions"));
        assert_eq!(canonicalize_view_name("unknown-view"), None);
    }

    #[test]
    fn test_extract_summary_paragraph_strips_frontmatter_and_headings() {
        let raw = r#"---
title: "Test Note"
category: digest
---
# Main Heading

This is the core definition paragraph that explains what the component does.

## Details
Further implementation details."#;

        let summary = extract_summary_paragraph(raw);
        assert_eq!(
            summary,
            "This is the core definition paragraph that explains what the component does."
        );
    }

    #[test]
    fn test_render_architecture_view() {
        let notes = vec![
            make_test_note(
                "digest/wiki/storage-engine",
                "Storage Engine",
                "SQLite storage layer managing notes and embeddings. Links: [[digest/wiki/vector-index]].",
                "active",
                None,
            ),
            make_test_note(
                "digest/wiki/vector-index",
                "Vector Index",
                "SIMD f16 dense vector search client. Links: [[digest/wiki/storage-engine]].",
                "active",
                None,
            ),
        ];

        let view = render_architecture_view(&notes);
        assert_eq!(view.name, "architecture");
        assert_eq!(view.note_count, 2);
        assert!(view
            .markdown
            .contains("### [[digest/wiki/storage-engine]] — Storage Engine"));
        assert!(view
            .markdown
            .contains("**Dependencies & Related:** [[digest/wiki/vector-index]]"));
    }

    #[test]
    fn test_render_conventions_and_decisions_view_with_supersession() {
        let notes = vec![
            make_test_note(
                "digest/procedure/release-flow",
                "Release Flow",
                "Execute `cargo test` and verify clean build.",
                "active",
                None,
            ),
            make_test_note(
                "digest/personal/error-handling",
                "Error Handling",
                "Never swallow errors silently; always format cause chain.",
                "active",
                None,
            ),
            make_test_note(
                "digest/wiki/voyage-v3",
                "Voyage v3",
                "Current dense vector embeddings.",
                "active",
                None,
            ),
            make_test_note(
                "digest/wiki/legacy-bge",
                "Legacy BGE",
                "Old embedding model.",
                "superseded",
                Some("digest/wiki/voyage-v3"),
            ),
        ];

        let conventions = render_conventions_view(&notes);
        assert_eq!(conventions.name, "conventions");
        assert!(conventions.markdown.contains("## Procedures & Workflows"));
        assert!(conventions
            .markdown
            .contains("[[digest/procedure/release-flow]]"));
        assert!(conventions
            .markdown
            .contains("## Project Conventions & Rules"));
        assert!(conventions
            .markdown
            .contains("[[digest/personal/error-handling]]"));

        let decisions = render_decisions_view(&notes);
        assert_eq!(decisions.name, "decisions");
        assert!(decisions
            .markdown
            .contains("## Active Decisions & Invariants"));
        assert!(decisions
            .markdown
            .contains("## Supersession History (Changelog)"));
        assert!(decisions
            .markdown
            .contains("[[digest/wiki/voyage-v3]] ↳ Supersedes: [[digest/wiki/legacy-bge]]"));
    }
}
