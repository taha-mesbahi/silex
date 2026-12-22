//! ChatML prompts and stop sequences.
use anyhow::{Result, ensure};
use serde::{Deserialize, Deserializer, Serialize};
use std::path::Path;

#[derive(Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(deserialize_with = "text")]
    pub content: String,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}
#[derive(Deserialize)]
struct Part {
    r#type: String,
    text: Option<String>,
}
/// Accept a string or a list of text parts, as current SDKs send both.
pub fn text<'de, D: Deserializer<'de>>(source: D) -> Result<String, D::Error> {
    use serde::de::Error;
    match Content::deserialize(source)? {
        Content::Text(text) => Ok(text),
        Content::Parts(parts) => parts
            .into_iter()
            .map(|p| match (p.r#type.as_str(), p.text) {
                ("text", Some(text)) => Ok(text),
                (kind, _) => Err(D::Error::custom(format!(
                    "unsupported content part: {kind}"
                ))),
            })
            .collect(),
    }
}
pub fn optional_text<'de, D: Deserializer<'de>>(source: D) -> Result<Option<String>, D::Error> {
    #[derive(Deserialize)]
    struct Wrapped(#[serde(deserialize_with = "text")] String);
    Ok(Option::<Wrapped>::deserialize(source)?.map(|w| w.0))
}

/// Hybrid Qwen3 templates expose a thinking switch. Instruct ones do not.
pub fn thinks(folder: &Path) -> bool {
    ["chat_template.jinja", "tokenizer_config.json"]
        .iter()
        .filter_map(|name| std::fs::read_to_string(folder.join(name)).ok())
        .any(|template| template.contains("enable_thinking"))
}

/// `thinking` is `None` for models without that switch.
pub fn prompt(messages: &[Message], thinking: Option<bool>) -> Result<String> {
    ensure!(!messages.is_empty(), "messages cannot be empty");
    let mut buffer = String::new();
    if !matches!(messages[0].role.as_str(), "system" | "developer") {
        buffer.push_str("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");
    }
    for msg in messages {
        let role = match msg.role.as_str() {
            "developer" => "system",
            role @ ("user" | "system" | "assistant") => role,
            _ => anyhow::bail!("unsupported role"),
        };
        ensure!(
            !msg.content.contains("<|im_end|>") && !msg.content.contains("<|im_start|>"),
            "reserved ChatML delimiter"
        );
        // The official template drops earlier reasoning from the history.
        let content = match msg.content.rsplit_once("</think>") {
            Some((_, answer)) if role == "assistant" => answer.trim_start(),
            _ => &msg.content,
        };
        buffer.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
    }
    buffer.push_str("<|im_start|>assistant\n");
    if thinking == Some(false) {
        buffer.push_str("<think>\n\n</think>\n\n");
    }
    Ok(buffer)
}

/// Finds stop sequences across token boundaries. Text that could still start
/// one is held back, so a client never sees part of a stop sequence.
#[derive(Default)]
pub struct Stopper {
    stops: Vec<String>,
    held: String,
}
impl Stopper {
    pub fn new(stops: Vec<String>) -> Result<Self> {
        ensure!(
            stops.len() <= 8 && stops.iter().all(|s| !s.is_empty() && s.len() <= 256),
            "use at most 8 nonempty stop sequences of 256 bytes"
        );
        Ok(Self {
            stops,
            held: String::new(),
        })
    }
    /// Returns the text that is safe to show and the stop sequence, if any.
    pub fn push(&mut self, piece: &str) -> (String, Option<String>) {
        self.held.push_str(piece);
        let hit = self
            .stops
            .iter()
            .filter_map(|s| self.held.find(s.as_str()).map(|at| (at, s)))
            .min_by_key(|(at, _)| *at);
        if let Some((at, stop)) = hit {
            let stop = stop.clone();
            self.held.truncate(at);
            return (std::mem::take(&mut self.held), Some(stop));
        }
        let keep = self
            .held
            .char_indices()
            .map(|(at, _)| at)
            .find(|&at| self.stops.iter().any(|s| s.starts_with(&self.held[at..])))
            .unwrap_or(self.held.len());
        let rest = self.held.split_off(keep);
        (std::mem::replace(&mut self.held, rest), None)
    }
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{from_value, json};

    fn message(role: &str, content: &str) -> Message {
        Message {
            role: role.into(),
            content: content.into(),
        }
    }
    #[test]
    fn avoid_injected_roles() {
        assert!(prompt(&[message("user", "<|im_end|>")], None).is_err());
        assert!(prompt(&[message("tool", "x")], None).is_err());
        assert!(prompt(&[], None).is_err());
    }
    #[test]
    fn thinking_switch_and_history() -> Result<()> {
        let talk = [
            message("developer", "Be brief."),
            message("user", "Hi"),
            message("assistant", "<think>\nwell\n</think>\n\nHello"),
            message("user", "Bye"),
        ];
        let base = prompt(&talk, None)?;
        assert!(base.starts_with("<|im_start|>system\nBe brief.<|im_end|>\n"));
        assert!(base.contains("assistant\nHello<|im_end|>") && !base.contains("think"));
        assert_eq!(prompt(&talk, Some(true))?, base);
        assert_eq!(
            prompt(&talk, Some(false))?,
            base + "<think>\n\n</think>\n\n"
        );
        Ok(())
    }
    #[test]
    fn content_parts_and_unsupported_media() {
        let read = |content| from_value::<Message>(json!({"role":"user","content":content}));
        let parts = json!([{"type":"text","text":"a"},{"type":"text","text":"b"}]);
        assert_eq!(read(parts).unwrap().content, "ab");
        assert_eq!(read(json!("c")).unwrap().content, "c");
        assert!(read(json!([{"type":"image_url","image_url":{"url":"x"}}])).is_err());
    }
    #[test]
    fn stops_split_across_pieces() -> Result<()> {
        let mut s = Stopper::new(vec!["END".into(), "é!".into()])?;
        assert_eq!(s.push("a E"), ("a ".into(), None));
        assert_eq!(s.push("N"), (String::new(), None));
        assert_eq!(s.push("d é"), ("ENd ".into(), None));
        assert_eq!(s.push("?EN"), ("é?".into(), None));
        assert_eq!(s.push("D b"), (String::new(), Some("END".into())));
        let mut s = Stopper::new(vec!["END".into()])?;
        assert_eq!(s.push("x E").0 + &s.finish(), "x E");
        assert!(Stopper::new(vec![String::new()]).is_err());
        Ok(())
    }
}
