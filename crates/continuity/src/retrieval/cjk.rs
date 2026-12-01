//! CJK character segmentation for SQLite FTS5 `unicode61` indexing and querying.

/// Insert a space between adjacent CJK characters and across CJK/alphanumeric boundaries.
///
/// SQLite FTS5 `unicode61` has no built-in CJK word segmentation, so an unpunctuated
/// CJK run like `固化模型的意图驱动工具调用能力` is indexed as a single contiguous token,
/// making substring search for middle-of-sentence terms (e.g. `意图驱动`) impossible.
///
/// Segmenting CJK into character unigrams separated by spaces turns every contiguous
/// CJK term into an exact FTS5 phrase query (`"向 量 搜 索"*`), restoring lexical recall
/// for arbitrary substrings while preserving word order and adjacency.
///
/// Additionally, inserting a space between CJK characters and adjacent alphanumeric
/// characters (e.g. `BM25优化` -> `BM25 优 化`, `SQLite向量` -> `SQLite 向 量`) ensures
/// that `unicode61` does not merge Latin/digit identifiers and CJK ideographs into a single
/// mixed token.
///
/// Non-CJK text (ASCII words, technical identifiers, underscores, punctuation) is left
/// untouched. Text containing no CJK characters is returned unchanged.
pub fn cjk_segment(text: &str) -> String {
    if !text.chars().any(is_cjk_char) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len() + text.len() / 2);
    let mut prev_char: Option<char> = None;
    for ch in text.chars() {
        let is_cjk = is_cjk_char(ch);
        if let Some(prev) = prev_char {
            let prev_cjk = is_cjk_char(prev);
            let need_space = (is_cjk && prev_cjk)
                || (is_cjk && is_non_cjk_word_char(prev))
                || (is_non_cjk_word_char(ch) && prev_cjk);
            if need_space {
                out.push(' ');
            }
        }
        out.push(ch);
        prev_char = Some(ch);
    }
    out
}

/// The character ranges the `unicode61` tokenizer treats as one CJK blob:
/// Han (compatibility and extension A included), kana, and hangul.
pub fn is_cjk_char(ch: char) -> bool {
    matches!(
      ch as u32,
      0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x3040..=0x30FF | 0xAC00..=0xD7AF
    )
}

/// Returns true if `ch` is a non-CJK word character (ASCII/Latin alphanumeric or underscore).
fn is_non_cjk_word_char(ch: char) -> bool {
    (ch.is_alphanumeric() || ch == '_') && !is_cjk_char(ch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cjk_segment_pure_cjk() {
        assert_eq!(cjk_segment("向量搜索模块"), "向 量 搜 索 模 块");
        assert_eq!(
            cjk_segment("固化模型的意图驱动工具调用能力"),
            "固 化 模 型 的 意 图 驱 动 工 具 调 用 能 力"
        );
        assert_eq!(cjk_segment("内存缓存命中率"), "内 存 缓 存 命 中 率");
        assert_eq!(cjk_segment("形式化验证工具"), "形 式 化 验 证 工 具");
    }

    #[test]
    fn test_cjk_segment_mixed_alphanumeric() {
        assert_eq!(cjk_segment("BM25优化"), "BM25 优 化");
        assert_eq!(cjk_segment("SQLite向量缓存"), "SQLite 向 量 缓 存");
        assert_eq!(cjk_segment("Rust内存模型"), "Rust 内 存 模 型");
        assert_eq!(cjk_segment("优化BM25"), "优 化 BM25");
        assert_eq!(cjk_segment("C++向量"), "C++向 量");
    }

    #[test]
    fn test_cjk_segment_non_cjk_untouched() {
        assert_eq!(cjk_segment("note_embeddings"), "note_embeddings");
        assert_eq!(cjk_segment("dot_neon_f16_native"), "dot_neon_f16_native");
        assert_eq!(cjk_segment("MAX_TIE_OVERFETCH"), "MAX_TIE_OVERFETCH");
        assert_eq!(
            cjk_segment("Arc<Mutex<Connection>>"),
            "Arc<Mutex<Connection>>"
        );
        assert_eq!(cjk_segment("fmla.8h"), "fmla.8h");
        assert_eq!(cjk_segment("sqlite3"), "sqlite3");
        assert_eq!(cjk_segment("db"), "db");
        assert_eq!(cjk_segment("C++"), "C++");
    }

    #[test]
    fn test_cjk_segment_preserves_existing_spaces() {
        assert_eq!(cjk_segment("SQLite 向量"), "SQLite 向 量");
        assert_eq!(cjk_segment("BM25 优化 策略"), "BM25 优 化 策 略");
    }
}
