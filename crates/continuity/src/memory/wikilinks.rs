//! Markdown `[[wikilink]]` target extraction and deduplication.

use regex::Regex;
use std::sync::LazyLock;

/// Extracts unique wikilink targets from markdown text.
/// Matches `[[target]]` and `[[target|display]]`.
/// Trims whitespace, ignores empty targets, and preserves discovery order.
pub fn extract_wikilinks(text: &str) -> Vec<String> {
    let mut links = Vec::new();

    for cap in WIKILINK_RE.captures_iter(text) {
        if let Some(m) = cap.get(1) {
            let target = m.as_str().trim().to_string();
            if !target.is_empty() && !links.contains(&target) {
                links.push(target);
            }
        }
    }

    links
}

static WIKILINK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\[\[([^\]\|#]+)(?:[\|#][^\]]*)?\]\]").expect("valid wikilink regex")
});

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_simple_wikilink() {
        let text = "Here is a link to [[digest/tooling/ports]] in text.";
        assert_eq!(extract_wikilinks(text), vec!["digest/tooling/ports"]);
    }

    #[test]
    fn test_extract_piped_wikilink() {
        let text = "Check [[daily/2026-09-22|today]] and [[arch/db|Database Specs]].";
        assert_eq!(extract_wikilinks(text), vec!["daily/2026-09-22", "arch/db"]);
    }

    #[test]
    fn test_deduplicate_and_trim() {
        let text = "Link [[ target ]] and [[target|alias]] and again [[target]].";
        assert_eq!(extract_wikilinks(text), vec!["target"]);
    }

    #[test]
    fn test_empty_wikilink() {
        let text = "Ignore [[]] and [[  ]] and [[ | display ]]";
        let links: Vec<String> = extract_wikilinks(text);
        assert!(links.is_empty());
    }

    #[test]
    fn test_extract_anchored_wikilink() {
        let text = "See [[digest/tooling/ports#section]] and [[digest/arch/db#overview|Database]].";
        assert_eq!(
            extract_wikilinks(text),
            vec!["digest/tooling/ports", "digest/arch/db"]
        );
    }
}
