//! Bounded deterministic semantic reflection over durable notes.
//!
//! Provides deterministic hybrid retrieval, bounded 1-hop graph expansion,
//! deterministic authority classification, and advisory snapshot rendering
//! without runtime LLM or Jev dependency.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use crate::error::Result;
use crate::memory::lifecycle::is_current;
use crate::memory::models::{infer_search_intent, ReflectConfig, RetrievalConfig};
use crate::memory::wikilinks::extract_wikilinks;
use crate::memory::{Db, DenseRetriever, PrecomputedDenseQuery};
use crate::retrieval::voyage::{EmbeddingProvider, VoyageClient};

pub use crate::projections::policy::{
    AuthorityDisposition, EvidenceRole, HeadingKind, NoteStatus, SourceMaturity,
};

/// Explicit termination semantics for the bounded evidence collection phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceTermination {
    Sufficient,
    GraphExhausted,
}

/// A candidate fact and any semantically meaningful source section heading.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateFact {
    pub text: String,
    pub section_heading: Option<String>,
}

/// Intermediate candidate note representation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateNote {
    pub id: String,
    pub title: String,
    pub category: String,
    pub status: String,
    pub facts: Vec<CandidateFact>,
    pub wikilinks: Vec<String>,
}

/// Final reflect response envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflectResponse {
    pub answer: String,
    pub termination: EvidenceTermination,
    pub cited_notes: Vec<String>,
    pub evidence_count: usize,
    pub routed_fast_path: bool,
}

/// Executes the deterministic reflection pipeline:
/// `hybrid search -> bounded 1-hop expansion -> deterministic authority classification -> snapshot render`
pub async fn execute_semantic_reflect(
    query: &str,
    db: &Db,
    dense: Option<&Arc<VoyageClient>>,
    retrieval: &RetrievalConfig,
    reflect_cfg: &ReflectConfig,
) -> Result<ReflectResponse> {
    let (mut candidate_notes, mut visited_ids) =
        collect_initial_candidates(query, db, dense, retrieval, reflect_cfg).await?;
    if candidate_notes.is_empty() {
        return Ok(ReflectResponse {
            answer: "No relevant memory found for this topic.".to_string(),
            termination: EvidenceTermination::GraphExhausted,
            cited_notes: Vec::new(),
            evidence_count: 0,
            routed_fast_path: false,
        });
    }

    expand_digest_neighbors(db, &mut candidate_notes, &mut visited_ids, reflect_cfg)?;
    let (accumulated_decisions, accumulated_context) =
        classify_and_budget_evidence(&candidate_notes);

    let cited_notes: Vec<String> = accumulated_decisions
        .iter()
        .chain(accumulated_context.iter())
        .map(|(id, _, _)| id.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let evidence_count = cited_notes.len();
    let answer = render_snapshot(&accumulated_decisions, &accumulated_context);

    Ok(ReflectResponse {
        answer,
        termination: EvidenceTermination::Sufficient,
        cited_notes,
        evidence_count,
        routed_fast_path: false,
    })
}

/// Pure policy function determining rendered authority from semantic role, source category, and note status.
pub fn authority_disposition(
    role: EvidenceRole,
    source_category: &str,
    status: &str,
) -> AuthorityDisposition {
    let maturity = SourceMaturity::from_category_str(source_category);
    let note_status = NoteStatus::from_status_str(status);
    crate::projections::policy::authority_disposition(role, maturity, note_status)
}

/// Deterministically classifies a candidate fact based on stored metadata, section headings, and text markers.
pub fn classify_evidence_deterministic(
    _source_id: &str,
    source_category: &str,
    section_heading: Option<&str>,
    fact_text: &str,
    status: &str,
) -> EvidenceRole {
    let note_status = NoteStatus::from_status_str(status);
    let maturity = SourceMaturity::from_category_str(source_category);
    let has_status_marker = crate::projections::policy::is_workspace_status_text(fact_text);
    let heading_kind = HeadingKind::classify_heading(section_heading);
    let has_proposal_marker = crate::projections::policy::is_proposal_prefix_text(fact_text);
    let has_historical_marker = crate::projections::policy::is_historical_prefix_text(fact_text);

    crate::projections::policy::classify_role(
        note_status,
        maturity,
        has_status_marker,
        heading_kind,
        has_proposal_marker,
        has_historical_marker,
    )
}

/// Deterministically renders validated facts into a markdown snapshot.
pub fn render_snapshot(
    decisions: &[(String, String, String)], // (note_id, note_title, fact)
    context: &[(String, String, String)],   // (note_id, note_title, fact)
) -> String {
    if decisions.is_empty() && context.is_empty() {
        return "No established project decisions or durable context found in memory for this query.".to_string();
    }

    let mut out = Vec::new();
    out.push("<project-memory-snapshot>".to_string());

    if !decisions.is_empty() {
        out.push("## Established Decisions & Constraints (Advisory Precedent)".to_string());
        let mut grouped: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
        for (id, title, fact) in decisions {
            grouped
                .entry((id.clone(), title.clone()))
                .or_default()
                .push(fact.clone());
        }
        for ((id, title), facts) in grouped {
            out.push(format!("### [[{id}]] — {title}"));
            for f in facts {
                out.push(format!("- {f}"));
            }
            out.push(String::new());
        }
    }

    if !context.is_empty() {
        out.push("## Historical Context & Rationale".to_string());
        let mut grouped: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
        for (id, title, fact) in context {
            grouped
                .entry((id.clone(), title.clone()))
                .or_default()
                .push(fact.clone());
        }
        for ((id, title), facts) in grouped {
            out.push(format!("### [[{id}]] — {title}"));
            for f in facts {
                out.push(format!("- {f}"));
            }
            out.push(String::new());
        }
    }

    out.push("</project-memory-snapshot>".to_string());
    out.join("\n")
}

async fn collect_initial_candidates(
    query: &str,
    db: &Db,
    dense: Option<&Arc<VoyageClient>>,
    retrieval: &RetrievalConfig,
    reflect_cfg: &ReflectConfig,
) -> Result<(Vec<CandidateNote>, HashSet<String>)> {
    let q_vec = match dense {
        Some(client) => client.embed_query_f16(query).await.ok(),
        None => None,
    };
    let precomputed = dense
        .zip(q_vec.as_deref())
        .map(|(client, v)| PrecomputedDenseQuery {
            vector: v,
            model_id: client.identity(),
            dimension: client.dimension(),
        });
    let dense_ref = precomputed.as_ref().map(|p| p as &dyn DenseRetriever);

    let intent = infer_search_intent(query);
    let initial_hits = db.search_notes_hybrid(
        query,
        reflect_cfg.initial_search_limit,
        0.0,
        intent,
        dense_ref,
        Some(retrieval),
    )?;

    let mut visited_ids = HashSet::new();
    let mut candidate_notes = Vec::new();
    for hit in initial_hits {
        visited_ids.insert(hit.id.clone());
        let facts = extract_fact_evidence_from_body(&hit.content);
        let wikilinks = extract_wikilinks(&hit.content);
        candidate_notes.push(CandidateNote {
            id: hit.id,
            title: hit.title,
            category: hit.category.unwrap_or_default(),
            status: hit.status,
            facts,
            wikilinks,
        });
    }
    Ok((candidate_notes, visited_ids))
}

fn expand_digest_neighbors(
    db: &Db,
    candidate_notes: &mut Vec<CandidateNote>,
    visited_ids: &mut HashSet<String>,
    reflect_cfg: &ReflectConfig,
) -> Result<()> {
    if reflect_cfg.max_expansion_passes == 0 || candidate_notes.len() >= 5 {
        return Ok(());
    }

    let mut unvisited_digest_links = Vec::new();
    for n in candidate_notes.iter() {
        for link in &n.wikilinks {
            if link.starts_with("digest/")
                && !visited_ids.contains(link)
                && !unvisited_digest_links.contains(link)
            {
                unvisited_digest_links.push(link.clone());
            }
        }
    }

    let max_to_add = 5usize.saturating_sub(candidate_notes.len());
    for link in unvisited_digest_links.into_iter().take(max_to_add) {
        visited_ids.insert(link.clone());
        if let Some(detail) = db.get_note(&link)? {
            if is_current(&detail.status) {
                let facts = extract_fact_evidence_from_body(&detail.body);
                let wikilinks = extract_wikilinks(&detail.body);
                candidate_notes.push(CandidateNote {
                    id: detail.id,
                    title: detail.title,
                    category: detail.category,
                    status: detail.status,
                    facts,
                    wikilinks,
                });
            }
        }
    }
    Ok(())
}

type EvidenceEntry = (String, String, String);

fn classify_and_budget_evidence(
    candidate_notes: &[CandidateNote],
) -> (Vec<EvidenceEntry>, Vec<EvidenceEntry>) {
    let mut decisions: Vec<EvidenceEntry> = Vec::new();
    let mut context: Vec<EvidenceEntry> = Vec::new();

    for note in candidate_notes {
        for fact in &note.facts {
            let role = classify_evidence_deterministic(
                &note.id,
                &note.category,
                fact.section_heading.as_deref(),
                &fact.text,
                &note.status,
            );
            match authority_disposition(role, &note.category, &note.status) {
                AuthorityDisposition::Established => {
                    decisions.push((note.id.clone(), note.title.clone(), fact.text.clone()));
                }
                AuthorityDisposition::Context => {
                    context.push((note.id.clone(), note.title.clone(), fact.text.clone()));
                }
                AuthorityDisposition::Drop => {}
            }
        }
    }

    let mut seen_decisions = HashSet::new();
    decisions.retain(|(_, _, text)| seen_decisions.insert(text.clone()));
    decisions.truncate(12);

    let mut seen_context = HashSet::new();
    context.retain(|(_, _, text)| seen_context.insert(text.clone()));
    context.truncate(8);

    (decisions, context)
}

/// Extracts candidate facts together with meaningful source section headings.
fn extract_fact_evidence_from_body(body: &str) -> Vec<CandidateFact> {
    let lines: Vec<&str> = body.lines().collect();
    let mut facts = Vec::new();
    let mut in_facts_section = false;
    let mut section_heading = None;

    for line in &lines {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            let level = trimmed.chars().take_while(|c| *c == '#').count();
            let heading = trimmed[level..].trim();
            if level == 2 {
                in_facts_section = heading.eq_ignore_ascii_case("Facts");
            }
            section_heading = classify_meaningful_heading(heading);
            continue;
        }

        if in_facts_section && (trimmed.starts_with("- ") || trimmed.starts_with("* ")) {
            let fact = trimmed[2..].trim();
            if !fact.is_empty() {
                facts.push(CandidateFact {
                    text: fact.to_string(),
                    section_heading: section_heading.clone(),
                });
            }
        }
    }

    if facts.is_empty() {
        section_heading = None;
        for line in &lines {
            let trimmed = line.trim();
            if trimmed.starts_with('#') {
                let level = trimmed.chars().take_while(|c| *c == '#').count();
                section_heading = classify_meaningful_heading(trimmed[level..].trim());
            } else if trimmed.starts_with("- ") || trimmed.starts_with("* ") {
                let item = trimmed[2..].trim();
                if item.len() > 10
                    && !item.starts_with("Related:")
                    && !item.starts_with("Links:")
                    && !item.starts_with("Sources:")
                    && !item.starts_with("This entry cites observations")
                {
                    facts.push(CandidateFact {
                        text: item.to_string(),
                        section_heading: section_heading.clone(),
                    });
                }
            }
        }
    }

    if facts.is_empty() {
        for paragraph in body.split("\n\n") {
            let trimmed = paragraph.trim();
            if !trimmed.is_empty()
                && !trimmed.starts_with('#')
                && !trimmed.starts_with("---")
                && trimmed.len() > 20
            {
                facts.push(CandidateFact {
                    text: trimmed.to_string(),
                    section_heading: None,
                });
            }
        }
    }

    facts.truncate(8);
    facts
}

fn classify_meaningful_heading(heading: &str) -> Option<String> {
    let normalized = heading.trim().trim_start_matches('#').trim();
    (HeadingKind::classify_heading(Some(normalized)) != HeadingKind::None)
        .then(|| normalized.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_meaningful_section_headings_only() {
        let body = r#"---
title: "Test Note"
---
# Test Note

## Invariants & Rules
- SQLite WAL mode is required.

## Proposals
- Consider using DuckDB.

## Generic Section
- Just some text.
"#;
        let facts = extract_fact_evidence_from_body(body);
        assert_eq!(facts.len(), 3);
        assert_eq!(
            facts[0].section_heading.as_deref(),
            Some("Invariants & Rules")
        );
        assert_eq!(facts[1].section_heading.as_deref(), Some("Proposals"));
        assert_eq!(facts[2].section_heading, None);
    }

    #[test]
    fn test_authority_policy_representative_cases() {
        let cases = [
            (
                "P1",
                EvidenceRole::ProposalOrOption,
                "daily",
                AuthorityDisposition::Context,
            ),
            (
                "P2",
                EvidenceRole::ProposalOrOption,
                "digest",
                AuthorityDisposition::Context,
            ),
            (
                "A1",
                EvidenceRole::ProposalOrOption,
                "daily",
                AuthorityDisposition::Context,
            ),
            (
                "D3",
                EvidenceRole::ProposalOrOption,
                "daily",
                AuthorityDisposition::Context,
            ),
            (
                "D1",
                EvidenceRole::AdoptedConstraintOrDecision,
                "daily",
                AuthorityDisposition::Context,
            ),
            (
                "digest invariant",
                EvidenceRole::AdoptedConstraintOrDecision,
                "digest",
                AuthorityDisposition::Established,
            ),
        ];

        for (case, role, source_kind, expected) in cases {
            assert_eq!(
                authority_disposition(role, source_kind, "active"),
                expected,
                "unexpected authority for {case}"
            );
        }
        assert_eq!(
            authority_disposition(EvidenceRole::WorkspaceStatusClaim, "digest", "active"),
            AuthorityDisposition::Drop
        );
        assert_eq!(
            authority_disposition(EvidenceRole::Irrelevant, "daily", "active"),
            AuthorityDisposition::Drop
        );
        // Superseded invariant must ALWAYS be Drop regardless of role or category
        assert_eq!(
            authority_disposition(
                EvidenceRole::AdoptedConstraintOrDecision,
                "digest",
                "superseded"
            ),
            AuthorityDisposition::Drop
        );
    }

    #[test]
    fn test_deterministic_classification_invariants() {
        // 1. Workspace status claim must be dropped
        let role = classify_evidence_deterministic(
            "daily/2026-09-29/test",
            "daily",
            Some("Facts"),
            "All 18 nextest tests passed in 0.05s.",
            "active",
        );
        assert_eq!(role, EvidenceRole::WorkspaceStatusClaim);
        assert_eq!(
            authority_disposition(role, "daily", "active"),
            AuthorityDisposition::Drop
        );

        // 2. Proposal heading must produce ProposalOrOption -> Context
        let role = classify_evidence_deterministic(
            "digest/wiki/storage",
            "digest",
            Some("Proposals"),
            "DuckDB for analytical queries.",
            "active",
        );
        assert_eq!(role, EvidenceRole::ProposalOrOption);
        assert_eq!(
            authority_disposition(role, "digest", "active"),
            AuthorityDisposition::Context
        );

        // 3. Digest Invariant must produce AdoptedConstraintOrDecision -> Established
        let role = classify_evidence_deterministic(
            "digest/wiki/storage",
            "digest",
            Some("Invariants & Rules"),
            "Use SQLite WAL mode.",
            "active",
        );
        assert_eq!(role, EvidenceRole::AdoptedConstraintOrDecision);
        assert_eq!(
            authority_disposition(role, "digest", "active"),
            AuthorityDisposition::Established
        );

        // 4. Daily Invariant must be demoted to Context
        let role = classify_evidence_deterministic(
            "daily/2026-09-29/storage",
            "daily",
            Some("Invariants & Rules"),
            "Use SQLite WAL mode.",
            "active",
        );
        assert_eq!(role, EvidenceRole::HistoricalContext);
        assert_eq!(
            authority_disposition(role, "daily", "active"),
            AuthorityDisposition::Context
        );
    }

    #[test]
    fn test_extract_facts_from_body() {
        let body = r#"---
title: "Sample Note"
---

# Sample Note

## Facts
- Added thiserror = "2" to Cargo.toml.
- Created error.rs with ContinuityError variants.
- Removed 164 map_err occurrences.
- All 18 nextest tests passed.
"#;
        let facts: Vec<String> = extract_fact_evidence_from_body(body)
            .into_iter()
            .map(|fact| fact.text)
            .collect();
        assert_eq!(facts.len(), 4);
        assert_eq!(facts[0], "Added thiserror = \"2\" to Cargo.toml.");
        assert_eq!(facts[1], "Created error.rs with ContinuityError variants.");
    }

    #[test]
    fn test_render_snapshot_structure() {
        let decisions = vec![(
            "digest/wiki/error-handling".to_string(),
            "Error Handling Invariants".to_string(),
            "Use ContinuityError with thiserror = \"2\".".to_string(),
        )];
        let context = vec![(
            "daily/2026-09-20/rebuild-1".to_string(),
            "Compaction Decoupling".to_string(),
            "Decoupled dsh-continuity from compaction-basic to prevent dual-write.".to_string(),
        )];

        let snapshot = render_snapshot(&decisions, &context);
        assert!(snapshot.contains("<project-memory-snapshot>"));
        assert!(snapshot.contains("## Established Decisions & Constraints (Advisory Precedent)"));
        assert!(snapshot.contains("### [[digest/wiki/error-handling]] — Error Handling Invariants"));
        assert!(snapshot.contains("- Use ContinuityError with thiserror = \"2\"."));
        assert!(snapshot.contains("## Historical Context & Rationale"));
        assert!(snapshot.contains("### [[daily/2026-09-20/rebuild-1]] — Compaction Decoupling"));
        assert!(snapshot
            .contains("- Decoupled dsh-continuity from compaction-basic to prevent dual-write."));
        assert!(snapshot.contains("</project-memory-snapshot>"));
    }

    #[test]
    fn test_render_snapshot_empty() {
        let decisions = Vec::new();
        let context = Vec::new();
        let snapshot = render_snapshot(&decisions, &context);
        assert_eq!(
            snapshot,
            "No established project decisions or durable context found in memory for this query."
        );
    }

    #[tokio::test]
    async fn test_execute_semantic_reflect_deterministic() {
        let db = Db::open_in_memory().expect("open memory db");
        db.save_note(
            "digest/wiki/storage-engine",
            "Storage Engine",
            "digest",
            "## Invariants & Rules\n- The memory subsystem uses SQLite WAL in notes.db.\n- Hybrid search combines BM25 and Voyage embeddings.\n\nLinks: [[digest/wiki/vector-client]].\n",
            None,
        )
        .expect("save note");

        db.save_note(
            "digest/wiki/vector-client",
            "Vector Client",
            "digest",
            "## Invariants & Rules\n- SIMD f16 vector representations are used for fast search.\n",
            None,
        )
        .expect("save vector client");

        let retrieval_cfg = RetrievalConfig::default();
        let reflect_cfg = ReflectConfig {
            max_expansion_passes: 1,
            initial_search_limit: 2,
        };

        // Reflect succeeds deterministically without any Jev configuration!
        let resp = execute_semantic_reflect(
            "storage-engine SQLite WAL",
            &db,
            None,
            &retrieval_cfg,
            &reflect_cfg,
        )
        .await
        .expect("deterministic reflection should succeed");

        assert_eq!(resp.termination, EvidenceTermination::Sufficient);
        assert!(resp.answer.contains("<project-memory-snapshot>"));
        assert!(resp
            .answer
            .contains("The memory subsystem uses SQLite WAL in notes.db."));
        // Check that 1-hop expansion picked up vector-client
        assert!(resp
            .cited_notes
            .iter()
            .any(|id| id == "digest/wiki/storage-engine"));
        assert!(resp
            .cited_notes
            .iter()
            .any(|id| id == "digest/wiki/vector-client"));
        assert!(resp
            .answer
            .contains("SIMD f16 vector representations are used"));
    }

    #[tokio::test]
    async fn test_reflect_drops_superseded_hits_and_cites_only_surviving_notes() {
        let db = Db::open_in_memory().expect("open memory db");
        db.save_note_with_embedding(
            "digest/wiki/old-protocol",
            "Legacy Protocol",
            "digest",
            "## Invariants & Rules\n- Legacy protocol uses deprecated HTTP polling.\n",
            None,
            "superseded",
            Some("digest/wiki/new-protocol"),
            None,
        )
        .unwrap();

        let hist_resp = execute_semantic_reflect(
            "previous deprecated Legacy Protocol",
            &db,
            None,
            &RetrievalConfig::default(),
            &ReflectConfig {
                max_expansion_passes: 0,
                initial_search_limit: 4,
            },
        )
        .await
        .unwrap();
        assert!(hist_resp.cited_notes.is_empty());
        assert_eq!(hist_resp.evidence_count, 0);

        // Create 3 active digest notes with 6 unique facts each (18 total > 12 truncation cap).
        for idx in 0..3 {
            let body = (0..6)
                .map(|f| format!("- Unique truncatable invariant note-{idx} rule-{f} alpha."))
                .collect::<Vec<_>>()
                .join("\n");
            db.save_note(
                &format!("digest/wiki/trunc-{idx}"),
                &format!("Truncatable Note {idx}"),
                "digest",
                &format!("## Invariants & Rules\n{body}\n"),
                None,
            )
            .unwrap();
        }
        let resp = execute_semantic_reflect(
            "truncatable invariant alpha",
            &db,
            None,
            &RetrievalConfig::default(),
            &ReflectConfig {
                max_expansion_passes: 0,
                initial_search_limit: 3,
            },
        )
        .await
        .unwrap();
        assert_eq!(resp.evidence_count, resp.cited_notes.len());
        for cited in &resp.cited_notes {
            assert!(
                resp.answer.contains(&format!("[[{cited}]]")),
                "cited note {cited} missing from rendered snapshot"
            );
        }
        // 12 facts from 6-fact notes can cite at most 2 notes, never the truncated 3rd.
        assert_eq!(resp.cited_notes.len(), 2);
    }
}
