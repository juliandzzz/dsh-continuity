//! Semantic DBSCAN and topic-fallback clustering for Dream consolidation packages.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::error::{ContinuityError, Result};
use crate::memory::lifecycle::is_current;
use crate::memory::models::{slugify_topic, NoteDetail};
use crate::memory::Db;
use crate::retrieval::voyage::{EmbeddingProvider, VoyageClient};

pub const DEFAULT_CLUSTER_EPS: f64 = 0.85;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DreamPackage {
    pub domain: String,
    pub notes: Vec<NoteDetail>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SelectDreamPackagesParams {
    #[serde(default)]
    pub force_all: bool,
    pub batch_size: Option<usize>,
    #[serde(default)]
    pub offset: usize,
    pub max_domains: Option<usize>,
    pub cluster_eps: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DreamPackagesResult {
    pub scanned_daily_count: usize,
    pub total_unconsolidated: usize,
    pub packages: Vec<DreamPackage>,
}

/// Select unconsolidated (or all active, when `force_all`) daily notes and cluster into Dream packages.
pub async fn select_dream_packages(
    db: &Db,
    params: SelectDreamPackagesParams,
    dense: Option<Arc<VoyageClient>>,
) -> Result<DreamPackagesResult> {
    let force_all = params.force_all;
    let batch_size = params.batch_size.unwrap_or(25).clamp(1, 200);
    let offset = params.offset;
    let cluster_eps = params.cluster_eps.unwrap_or(DEFAULT_CLUSTER_EPS);

    if !force_all && offset > 0 {
        return Err(ContinuityError::InvalidInput(
            "offset is only supported when forceAll is true".to_string(),
        ));
    }

    let db_clone = db.clone();
    let (selected, total_remaining): (Vec<NoteDetail>, usize) =
        tokio::task::spawn_blocking(move || -> Result<_> {
            if force_all {
                let mut all = db_clone.get_notes_by_prefix("daily/")?;
                all.retain(|n| is_current(&n.status));
                let total = all.len();
                let slice: Vec<NoteDetail> =
                    all.into_iter().skip(offset).take(batch_size).collect();
                Ok((slice, total))
            } else {
                let total = db_clone.count_unconsolidated_daily_notes()?;
                let slice: Vec<NoteDetail> = db_clone
                    .get_unconsolidated_daily_notes()?
                    .into_iter()
                    .take(batch_size)
                    .collect();
                Ok((slice, total))
            }
        })
        .await??;

    let scanned_daily_count = selected.len();
    let mut packages =
        cluster_daily_notes_with_eps(&selected, batch_size, dense.as_deref(), Some(cluster_eps))
            .await;
    if let Some(max_d) = params.max_domains {
        packages.truncate(max_d);
    }

    Ok(DreamPackagesResult {
        scanned_daily_count,
        total_unconsolidated: total_remaining,
        packages,
    })
}

/// Voyage 256-dim topic embedding + DBSCAN clustering with topic-prefix fallback.
pub async fn cluster_daily_notes_with_eps(
    notes: &[NoteDetail],
    batch_size: usize,
    dense: Option<&VoyageClient>,
    eps: Option<f64>,
) -> Vec<DreamPackage> {
    if notes.is_empty() {
        return Vec::new();
    }

    if let Some(client) = dense {
        let topic_texts: Vec<String> = notes.iter().map(extract_topic_representation).collect();
        let client_256 = client.with_dimension(256);
        if let Ok(vectors) = client_256.embed_documents(&topic_texts).await {
            return cluster_with_vectors(notes, &vectors, batch_size, eps);
        }
    }

    cluster_daily_notes_fallback(notes, batch_size)
}

/// Cluster notes given precomputed embeddings using DBSCAN clustering.
///
/// Vectors are normalized to unit L2 norm, then clustered with dbscan (default eps=0.85, min_points=2).
/// Resulting clusters are sliced into packages of at most `batch_size` notes,
/// sorted chronologically by `(created_at, id)`.
/// Outliers/noise form fallback package(s) with domain "misc".
pub fn cluster_with_vectors(
    notes: &[NoteDetail],
    vectors: &[Vec<f32>],
    batch_size: usize,
    eps: Option<f64>,
) -> Vec<DreamPackage> {
    if notes.is_empty() {
        return Vec::new();
    }
    if notes.len() != vectors.len() {
        return cluster_daily_notes_fallback(notes, batch_size);
    }
    let batch_size = if batch_size == 0 { 25 } else { batch_size };

    let mut normalized_vectors: Vec<Vec<f32>> = vectors.to_vec();
    for v in &mut normalized_vectors {
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            let inv = 1.0 / norm;
            for x in v {
                *x *= inv;
            }
        }
    }

    let eps = eps.unwrap_or(DEFAULT_CLUSTER_EPS);
    let min_points = 2;
    let classifications = dbscan::cluster(eps, min_points, &normalized_vectors);

    let mut cluster_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut outlier_indices: Vec<usize> = Vec::new();

    for (idx, classification) in classifications.into_iter().enumerate() {
        match classification {
            dbscan::Classification::Core(c) | dbscan::Classification::Edge(c) => {
                cluster_map.entry(c).or_default().push(idx);
            }
            dbscan::Classification::Noise => {
                outlier_indices.push(idx);
            }
        }
    }

    let mut domain_packages = Vec::new();
    let mut sorted_clusters: Vec<Vec<usize>> = Vec::new();

    for (_, indices) in cluster_map {
        if indices.len() >= 2 {
            sorted_clusters.push(indices);
        } else {
            outlier_indices.extend(indices);
        }
    }

    sorted_clusters.sort_by_key(|indices| {
        indices
            .iter()
            .map(|&i| (notes[i].created_at, notes[i].id.clone()))
            .min()
    });

    for indices in sorted_clusters {
        let cluster_notes: Vec<NoteDetail> = indices.iter().map(|&i| notes[i].clone()).collect();
        let domain_name = determine_domain_name(&cluster_notes);
        domain_packages.extend(package_notes(cluster_notes, domain_name, batch_size));
    }

    domain_packages.sort_by(|a, b| {
        let a_key = (a.notes[0].created_at, &a.notes[0].id);
        let b_key = (b.notes[0].created_at, &b.notes[0].id);
        a_key.cmp(&b_key)
    });

    let misc_packages = if !outlier_indices.is_empty() {
        let outlier_notes: Vec<NoteDetail> =
            outlier_indices.iter().map(|&i| notes[i].clone()).collect();
        package_notes(outlier_notes, "misc".to_string(), batch_size)
    } else {
        Vec::new()
    };

    let mut packages = domain_packages;
    packages.extend(misc_packages);
    packages
}

/// Fallback clustering when dense embeddings are not available or embedding failed.
/// Groups notes by explicit topic or topic-prefix, slicing to <= batch_size,
/// and collecting singletons/unmatched notes into "misc" packages.
pub fn cluster_daily_notes_fallback(notes: &[NoteDetail], batch_size: usize) -> Vec<DreamPackage> {
    if notes.is_empty() {
        return Vec::new();
    }
    let batch_size = if batch_size == 0 { 25 } else { batch_size };

    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut outliers: Vec<usize> = Vec::new();

    for (idx, note) in notes.iter().enumerate() {
        let (topic_slug, has_explicit) = extract_topic_info(note);
        if topic_slug == "general" {
            outliers.push(idx);
            continue;
        }
        let key = if has_explicit {
            topic_slug
        } else {
            topic_slug
                .split('-')
                .next()
                .unwrap_or(&topic_slug)
                .to_string()
        };
        groups.entry(key).or_default().push(idx);
    }

    let mut domain_packages = Vec::new();
    for (_key, indices) in groups {
        if indices.len() >= 2 {
            let cluster_notes: Vec<NoteDetail> =
                indices.iter().map(|&i| notes[i].clone()).collect();
            let domain_name = determine_domain_name(&cluster_notes);
            domain_packages.extend(package_notes(cluster_notes, domain_name, batch_size));
        } else {
            outliers.extend(indices);
        }
    }

    domain_packages.sort_by(|a, b| {
        let a_key = (a.notes[0].created_at, &a.notes[0].id);
        let b_key = (b.notes[0].created_at, &b.notes[0].id);
        a_key.cmp(&b_key)
    });

    let misc_packages = if !outliers.is_empty() {
        let outlier_notes: Vec<NoteDetail> = outliers.iter().map(|&i| notes[i].clone()).collect();
        package_notes(outlier_notes, "misc".to_string(), batch_size)
    } else {
        Vec::new()
    };

    let mut packages = domain_packages;
    packages.extend(misc_packages);
    packages
}

pub fn determine_domain_name(notes: &[NoteDetail]) -> String {
    let infos: Vec<(String, bool)> = notes.iter().map(extract_topic_info).collect();

    // 1. Explicit metadata topic (most frequent)
    let mut explicit_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (topic, is_explicit) in &infos {
        if *is_explicit && topic != "general" {
            *explicit_counts.entry(topic.clone()).or_insert(0) += 1;
        }
    }
    if let Some((top_topic, _)) = max_count_entry(explicit_counts) {
        return top_topic;
    }

    // 2. Shared topic slug (if count >= 2)
    let mut slug_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (slug, _) in &infos {
        if slug != "general" {
            *slug_counts.entry(slug.clone()).or_insert(0) += 1;
        }
    }
    if let Some((top_slug, count)) = max_count_entry(slug_counts) {
        if count >= 2 {
            return top_slug;
        }
    }

    // 3. Shared prefix (e.g. "redis" from "redis-cache-replication")
    let mut prefix_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (slug, _) in &infos {
        if slug != "general" {
            if let Some(prefix) = slug.split('-').next() {
                if !prefix.is_empty() {
                    *prefix_counts.entry(prefix.to_string()).or_insert(0) += 1;
                }
            }
        }
    }
    if let Some((top_prefix, count)) = max_count_entry(prefix_counts) {
        if count >= 2 {
            return top_prefix;
        }
    }

    // 4. Any non-general slug if available
    for (slug, _) in infos {
        if slug != "general" {
            return slug;
        }
    }

    "domain".to_string()
}

/// Extract topic representation for 256-dim embedding.
/// Format: `"{}: {}", topic_slug.replace('-', " "), note.title`
/// Note: Do NOT embed the full note body!
pub fn extract_topic_representation(note: &NoteDetail) -> String {
    let topic_slug = extract_topic_slug(note);
    format!("{}: {}", topic_slug.replace('-', " "), note.title)
}

pub fn extract_topic_slug(note: &NoteDetail) -> String {
    extract_topic_info(note).0
}

pub fn extract_topic_info(note: &NoteDetail) -> (String, bool) {
    if let Some(ref meta_str) = note.metadata {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(meta_str) {
            if let Some(t) = val.get("topic").and_then(|v| v.as_str()) {
                let trimmed = t.trim();
                if !trimmed.is_empty() {
                    let s = slugify_topic(trimmed);
                    if s != "general" {
                        return (s, true);
                    }
                }
            }
        }
    }
    let title_slug = slugify_topic(&note.title);
    if title_slug.is_empty() {
        ("general".to_string(), false)
    } else {
        (title_slug, false)
    }
}

fn package_notes(
    mut notes: Vec<NoteDetail>,
    domain: String,
    batch_size: usize,
) -> Vec<DreamPackage> {
    if notes.is_empty() {
        return Vec::new();
    }
    let batch_size = if batch_size == 0 { 25 } else { batch_size };
    notes.sort_by(|a, b| (a.created_at, &a.id).cmp(&(b.created_at, &b.id)));
    notes
        .chunks(batch_size)
        .map(|chunk| {
            let chunk_domain = if domain == "misc" {
                "misc".to_string()
            } else if notes.len() > batch_size {
                determine_domain_name(chunk)
            } else {
                domain.clone()
            };
            DreamPackage {
                domain: chunk_domain,
                notes: chunk.to_vec(),
            }
        })
        .collect()
}

fn max_count_entry(counts: BTreeMap<String, usize>) -> Option<(String, usize)> {
    counts
        .into_iter()
        .max_by(|(ka, ca), (kb, cb)| ca.cmp(cb).then_with(|| kb.cmp(ka)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn daily_note(id: &str, title: &str, topic: &str) -> NoteDetail {
        NoteDetail {
            id: id.into(),
            title: title.into(),
            category: "daily".into(),
            body: String::new(),
            metadata: Some(serde_json::json!({ "topic": topic }).to_string()),
            status: "active".into(),
            superseded_by: None,
            created_at: 100,
            updated_at: 100,
            backlinks: vec![],
            wikilinks: vec![],
        }
    }

    #[test]
    fn determine_domain_name_breaks_ties_deterministically() {
        let notes = vec![
            daily_note("daily/1", "Zeta", "zeta-topic"),
            daily_note("daily/2", "Alpha", "alpha-topic"),
        ];
        for _ in 0..20 {
            assert_eq!(determine_domain_name(&notes), "alpha-topic");
        }
    }
}
