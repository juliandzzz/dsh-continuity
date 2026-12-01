//! Plain-text formatting for listed and single-item history views.

use std::borrow::Cow;
use std::fmt::Write;

/// Render listed history items with role/tool prefix, whitespace collapse, and metadata tags.
pub fn render_history_items(items: &serde_json::Value, max_chars: u32) -> String {
    let Some(list) = items.as_array() else {
        return "No recorded history items match the filter.".to_string();
    };
    if list.is_empty() {
        return "No recorded history items match the filter.".to_string();
    }

    let mut out = String::new();
    let max = max_chars as usize;

    for (i, v) in list.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let role = v.get("role").and_then(|r| r.as_str()).unwrap_or("system");
        let label = match v.get("tool_name").and_then(|t| t.as_str()) {
            Some(t) => format!("{role}/{t}"),
            None => role.to_string(),
        };
        let raw_text = v.get("text").and_then(|t| t.as_str()).unwrap_or("");
        let text = preview_text(raw_text, max);
        let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let item_id = v.get("item").and_then(|id| id.as_str()).unwrap_or("");
        let tags = format_tags(v);
        let _ = write!(out, "- [{label}] {collapsed} [id: {item_id}{tags}]");
    }

    out
}

/// Render one history item returned by history_read_item.
pub fn render_history_read_item(item: &serde_json::Value) -> String {
    let text = item.get("text").and_then(|t| t.as_str()).unwrap_or("");
    let item_id = item.get("item").and_then(|i| i.as_str()).unwrap_or("");
    let tags = format_tags(item);
    format!("{text} [id: {item_id}{tags}]")
}

fn preview_text(text: &str, max_chars: usize) -> Cow<'_, str> {
    match text.char_indices().nth(max_chars) {
        Some((end, _)) => {
            let mut shortened = text[..end].to_string();
            shortened.push('…');
            Cow::Owned(shortened)
        }
        None => Cow::Borrowed(text),
    }
}

fn format_tags(item: &serde_json::Value) -> String {
    let mut tags = String::new();
    if let Some(res) = item.get("result_item").and_then(|r| r.as_str()) {
        let _ = write!(tags, ", result_id: {res}");
    }
    if let Some(err) = item.get("error").and_then(|e| e.as_str()) {
        let _ = write!(tags, ", error: {err}");
    }
    if let Some(src) = item.get("source").and_then(|s| s.as_str()) {
        if src != "user" {
            let _ = write!(tags, ", source: {src}");
        }
    }
    if let Some(score) = item.get("score").and_then(|s| s.as_f64()) {
        let _ = write!(tags, " score: {score:.3}");
    }
    tags
}

#[cfg(test)]
mod tests {
    use super::preview_text;

    #[test]
    fn preview_truncation_preserves_unicode_and_whitespace_boundaries() {
        let cases = [
            ("你好🌱x", 2, "你好…"),
            ("你好🌱x", 4, "你好🌱x"),
            ("你好🌱x", 8, "你好🌱x"),
            ("你好", 0, "…"),
            ("", 0, ""),
            ("a \tb c", 3, "a …"),
        ];
        for (text, max, expected) in cases {
            let actual = preview_text(text, max)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            assert_eq!(actual, expected);
        }
    }
}
