//! Input files: JSON lines.

use serde::de::DeserializeOwned;
use serde::Deserialize;

/// `{"id": "...", "text": "...", "title": "...", "section": "..."}`; title and section are optional.
#[derive(Deserialize, Clone, Debug)]
pub struct Doc {
    pub id: String,
    pub text: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub section: Option<String>,
}

impl Doc {
    /// What the embedding model reads: `Title — Section | text`, exactly the shape it was trained
    /// and scored on. A title with no section keeps the separator (`Title —  | text`), as in
    /// training; a section with no title is `Section | text`; neither is the text alone.
    pub fn dense_text(&self) -> String {
        let title = self.title.as_deref().unwrap_or("");
        let section = self.section.as_deref().unwrap_or("");
        match (title.is_empty(), section.is_empty()) {
            (false, _) => format!("{title} — {section} | {}", self.text),
            (true, false) => format!("{section} | {}", self.text),
            (true, true) => self.text.clone(),
        }
    }

    pub fn fields(&self) -> [&str; 3] {
        [
            self.title.as_deref().unwrap_or(""),
            self.section.as_deref().unwrap_or(""),
            &self.text,
        ]
    }
}

/// `{"text": "...", "relevant": ["id"], "group": "...", "tags": ["..."]}`.
///
/// `group` keeps rewordings of one question in the same fold when tuning (default: none, so each
/// query is its own group). `tags` only label rows in the report.
#[derive(Deserialize, Clone, Debug)]
pub struct Query {
    pub text: String,
    pub relevant: Vec<String>,
    #[serde(default)]
    pub group: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

pub fn read_lines<T: DeserializeOwned>(path: &str) -> Result<Vec<T>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(n, line)| {
            serde_json::from_str(line).map_err(|e| format!("{path} line {}: {e}", n + 1))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_text_uses_the_trained_shape() {
        let d: Doc =
            serde_json::from_str(r#"{"id":"a","text":"Body.","title":"Card","section":"Fees"}"#)
                .unwrap();
        assert_eq!(d.dense_text(), "Card — Fees | Body.");
        let no_section: Doc =
            serde_json::from_str(r#"{"id":"c","text":"Body.","title":"Card"}"#).unwrap();
        assert_eq!(no_section.dense_text(), "Card —  | Body.");
        let plain: Doc = serde_json::from_str(r#"{"id":"b","text":"Just text"}"#).unwrap();
        assert_eq!(plain.dense_text(), "Just text");
        assert_eq!(plain.fields(), ["", "", "Just text"]);
    }
}
