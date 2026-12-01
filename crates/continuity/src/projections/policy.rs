//! Deterministic memory classification and authority disposition policy.
//!
//! Guarantees that provisional (`daily`), proposal, workspace-status, and
//! superseded memory can never be surfaced as an established constraint.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceMaturity {
    Digest,
    Daily,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoteStatus {
    Active,
    Superseded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvidenceRole {
    AdoptedConstraintOrDecision,
    ProposalOrOption,
    HistoricalContext,
    WorkspaceStatusClaim,
    Irrelevant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadingKind {
    InvariantOrRule,
    ProposalOrOption,
    HistoricalContext,
    WorkspaceStatus,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthorityDisposition {
    Established,
    Context,
    Drop,
}

impl SourceMaturity {
    pub fn from_category_str(s: &str) -> Self {
        if s == "digest" {
            SourceMaturity::Digest
        } else {
            SourceMaturity::Daily
        }
    }
}

impl NoteStatus {
    pub fn from_status_str(s: &str) -> Self {
        if s == "superseded" {
            NoteStatus::Superseded
        } else {
            NoteStatus::Active
        }
    }
}

impl HeadingKind {
    pub fn classify_heading(heading: Option<&str>) -> Self {
        let Some(h) = heading else {
            return HeadingKind::None;
        };
        let h_lower = h.to_ascii_lowercase();
        if [
            "proposal",
            "option",
            "alternative",
            "candidate",
            "recommendation",
            "suggestion",
            "consideration",
            "mitigation",
            "future",
            "todo",
            "unconfirmed",
            "unverified",
            "hypothesis",
            "hypotheses",
        ]
        .iter()
        .any(|p| h_lower.contains(p))
        {
            HeadingKind::ProposalOrOption
        } else if [
            "status",
            "report",
            "verification",
            "run",
            "measurement",
            "benchmark result",
        ]
        .iter()
        .any(|p| h_lower.contains(p))
        {
            HeadingKind::WorkspaceStatus
        } else if [
            "rationale",
            "trade-off",
            "tradeoff",
            "why",
            "background",
            "context",
            "history",
            "source",
            "sources",
            "caveat",
            "failure mode",
            "observation",
            "historical observation",
        ]
        .iter()
        .any(|p| h_lower.contains(p))
        {
            HeadingKind::HistoricalContext
        } else if [
            "invariant",
            "rule",
            "decision",
            "constraint",
            "convention",
            "step",
            "requirement",
            "policy",
            "how to apply",
            "trigger",
            "pre-condition",
            "empirical fact",
            "empirical facts",
            "preference",
            "preferences",
        ]
        .iter()
        .any(|p| h_lower.contains(p))
        {
            HeadingKind::InvariantOrRule
        } else {
            HeadingKind::None
        }
    }
}

pub fn classify_role(
    status: NoteStatus,
    source: SourceMaturity,
    has_status_marker: bool,
    heading_kind: HeadingKind,
    has_proposal_marker: bool,
    has_historical_marker: bool,
) -> EvidenceRole {
    match status {
        NoteStatus::Superseded => EvidenceRole::Irrelevant,
        NoteStatus::Active => {
            if has_status_marker {
                EvidenceRole::WorkspaceStatusClaim
            } else {
                match heading_kind {
                    HeadingKind::WorkspaceStatus => EvidenceRole::WorkspaceStatusClaim,
                    HeadingKind::ProposalOrOption => EvidenceRole::ProposalOrOption,
                    HeadingKind::HistoricalContext => EvidenceRole::HistoricalContext,
                    HeadingKind::InvariantOrRule => match source {
                        SourceMaturity::Digest => EvidenceRole::AdoptedConstraintOrDecision,
                        SourceMaturity::Daily => EvidenceRole::HistoricalContext,
                    },
                    HeadingKind::None => {
                        if has_proposal_marker {
                            EvidenceRole::ProposalOrOption
                        } else if has_historical_marker {
                            EvidenceRole::HistoricalContext
                        } else {
                            match source {
                                SourceMaturity::Digest => EvidenceRole::AdoptedConstraintOrDecision,
                                SourceMaturity::Daily => EvidenceRole::HistoricalContext,
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn authority_disposition(
    role: EvidenceRole,
    source: SourceMaturity,
    status: NoteStatus,
) -> AuthorityDisposition {
    match status {
        NoteStatus::Superseded => AuthorityDisposition::Drop,
        NoteStatus::Active => match role {
            EvidenceRole::AdoptedConstraintOrDecision => match source {
                SourceMaturity::Digest => AuthorityDisposition::Established,
                SourceMaturity::Daily => AuthorityDisposition::Context,
            },
            EvidenceRole::ProposalOrOption | EvidenceRole::HistoricalContext => {
                AuthorityDisposition::Context
            }
            EvidenceRole::WorkspaceStatusClaim | EvidenceRole::Irrelevant => {
                AuthorityDisposition::Drop
            }
        },
    }
}

pub fn is_workspace_status_text(fact_text: &str) -> bool {
    let text_lower = fact_text.to_ascii_lowercase();
    text_lower.contains("tests passed")
        || text_lower.contains("checks passed")
        || text_lower.contains("test passed")
        || text_lower.contains("passed in ")
        || text_lower.contains("failed with ")
        || text_lower.contains("git status")
        || text_lower.contains("git commit")
        || text_lower.contains("git diff")
        || text_lower.contains("git checkout")
        || (text_lower.contains("modified ") && text_lower.contains(" files"))
        || text_lower.contains("lines modified")
        || (text_lower.contains("turn ")
            && fact_text
                .split_whitespace()
                .any(|w| w.starts_with("turn") || w.chars().all(|c| c.is_ascii_digit())))
        || fact_text.contains("session-")
        || text_lower.contains("exit code ")
        || text_lower.contains("currently in progress")
}

pub fn is_proposal_prefix_text(fact_text: &str) -> bool {
    let text_lower = fact_text.to_ascii_lowercase();
    [
        "proposed",
        "proposal:",
        "option:",
        "consider ",
        "could be ",
        "candidate:",
        "alternative:",
        "a proposed",
        "might be",
        "suggested",
    ]
    .iter()
    .any(|p| text_lower.starts_with(p))
}

pub fn is_historical_prefix_text(fact_text: &str) -> bool {
    let text_lower = fact_text.to_ascii_lowercase();
    [
        "historically,",
        "in earlier versions,",
        "previously,",
        "was replaced by",
        "deprecated in favor of",
        "used before",
    ]
    .iter()
    .any(|p| text_lower.starts_with(p))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhaustive_authority_invariants() {
        let roles = [
            EvidenceRole::AdoptedConstraintOrDecision,
            EvidenceRole::ProposalOrOption,
            EvidenceRole::HistoricalContext,
            EvidenceRole::WorkspaceStatusClaim,
            EvidenceRole::Irrelevant,
        ];
        for status in [NoteStatus::Active, NoteStatus::Superseded] {
            for source in [SourceMaturity::Digest, SourceMaturity::Daily] {
                for role in roles {
                    let d = authority_disposition(role, source, status);
                    if status == NoteStatus::Superseded {
                        assert_eq!(d, AuthorityDisposition::Drop);
                    }
                    if source == SourceMaturity::Daily {
                        assert_ne!(d, AuthorityDisposition::Established);
                    }
                    if matches!(
                        role,
                        EvidenceRole::ProposalOrOption | EvidenceRole::HistoricalContext
                    ) {
                        assert_ne!(d, AuthorityDisposition::Established);
                    }
                    if matches!(
                        role,
                        EvidenceRole::WorkspaceStatusClaim | EvidenceRole::Irrelevant
                    ) {
                        assert_eq!(d, AuthorityDisposition::Drop);
                    }
                }
            }
        }
    }
}
