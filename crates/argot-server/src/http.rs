//! The shapes of the HTTP API: checking a request and building a response. The transport is in
//! `server.rs`.

use argot_embed::{Embedding, InputType};
use base64::prelude::{Engine, BASE64_STANDARD};
use serde::{Deserialize, Serialize};

pub const MAX_BODY_BYTES: u64 = 1024 * 1024;
pub const MAX_INPUTS: usize = 128;
pub const MAX_INPUT_BYTES: usize = 32 * 1024;

#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct RawRequest {
    input: Input,
    #[serde(default)]
    dimensions: Option<usize>,
    #[serde(default)]
    input_type: Option<String>,
    #[serde(default)]
    encoding_format: Option<String>,
}

#[derive(Debug)]
pub struct EmbeddingsRequest {
    pub texts: Vec<String>,
    pub dims: Option<usize>,
    pub input_type: InputType,
    /// OpenAI client libraries ask for this by default.
    pub base64: bool,
}

#[derive(Debug, PartialEq)]
pub struct Rejection {
    pub status: u16,
    pub message: String,
}

fn reject(status: u16, message: impl Into<String>) -> Rejection {
    Rejection {
        status,
        message: message.into(),
    }
}

/// Check a request body and turn it into something the embedder can take.
pub fn parse(body: &[u8]) -> Result<EmbeddingsRequest, Rejection> {
    if body.len() as u64 > MAX_BODY_BYTES {
        return Err(reject(413, "request body is too large"));
    }
    let raw: RawRequest = serde_json::from_slice(body).map_err(|_| {
        reject(
            400,
            "expected JSON with \"input\" as a string or an array of strings",
        )
    })?;
    let texts = match raw.input {
        Input::One(t) => vec![t],
        Input::Many(t) => t,
    };
    if texts.is_empty() {
        return Err(reject(400, "\"input\" is empty"));
    }
    if texts.len() > MAX_INPUTS {
        return Err(reject(
            400,
            format!("at most {MAX_INPUTS} inputs per request"),
        ));
    }
    if texts.iter().any(|t| t.len() > MAX_INPUT_BYTES) {
        return Err(reject(
            400,
            format!("each input is limited to {MAX_INPUT_BYTES} bytes"),
        ));
    }
    let input_type = match raw.input_type.as_deref() {
        None => InputType::Raw,
        Some("query") => InputType::Query,
        Some("document") => InputType::Document,
        Some(_) => return Err(reject(400, "input_type must be \"query\" or \"document\"")),
    };
    let base64 = match raw.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(_) => {
            return Err(reject(
                400,
                "encoding_format must be \"float\" or \"base64\"",
            ))
        }
    };
    Ok(EmbeddingsRequest {
        texts,
        dims: raw.dimensions,
        input_type,
        base64,
    })
}

#[derive(Serialize)]
#[serde(untagged)]
enum Vector {
    Floats(Vec<f32>),
    Base64(String),
}

/// Little-endian f32 bytes, as the OpenAI API sends them.
fn encode_vector(vector: Vec<f32>, base64: bool) -> Vector {
    if !base64 {
        return Vector::Floats(vector);
    }
    let bytes: Vec<u8> = vector.iter().flat_map(|x| x.to_le_bytes()).collect();
    Vector::Base64(BASE64_STANDARD.encode(bytes))
}

#[derive(Serialize)]
struct Item {
    object: &'static str,
    index: usize,
    embedding: Vector,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct EmbeddingsResponse<'a> {
    object: &'static str,
    data: Vec<Item>,
    model: &'a str,
    usage: Usage,
}

/// The body of a successful `/v1/embeddings` answer, and the number of tokens in it.
pub fn response(embeddings: Vec<Embedding>, model: &str, base64: bool) -> (String, usize) {
    let tokens = embeddings.iter().map(|e| e.tokens).sum();
    let data = embeddings
        .into_iter()
        .enumerate()
        .map(|(index, e)| Item {
            object: "embedding",
            index,
            embedding: encode_vector(e.vector, base64),
        })
        .collect();
    let body = EmbeddingsResponse {
        object: "list",
        data,
        model,
        usage: Usage {
            prompt_tokens: tokens,
            total_tokens: tokens,
        },
    };
    (
        serde_json::to_string(&body).unwrap_or_else(|_| "{}".into()),
        tokens,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(body: &str) -> u16 {
        parse(body.as_bytes()).map_or_else(|r| r.status, |_| 200)
    }

    #[test]
    fn accepts_one_or_many_strings() {
        assert_eq!(parse(br#"{"input":"a"}"#).unwrap().texts, vec!["a"]);
        let many = parse(br#"{"input":["a","b"],"input_type":"query","dimensions":256}"#).unwrap();
        assert_eq!(many.texts.len(), 2);
        assert_eq!(many.input_type, InputType::Query);
        assert_eq!(many.dims, Some(256));
    }

    #[test]
    fn base64_is_little_endian_floats() {
        let request = parse(br#"{"input":"a","encoding_format":"base64"}"#).unwrap();
        assert!(request.base64);
        let Vector::Base64(text) = encode_vector(vec![1.0, -2.0], true) else {
            panic!("expected base64");
        };
        assert_eq!(text, "AACAPwAAAMA=");
    }

    #[test]
    fn mixed_types_are_rejected_not_dropped() {
        assert_eq!(status(r#"{"input":["a",1,"b"]}"#), 400);
        assert_eq!(status(r#"{"input":[null]}"#), 400);
        assert_eq!(status(r#"{"input":5}"#), 400);
    }

    #[test]
    fn limits_and_bad_options_are_rejected() {
        assert_eq!(status(r#"{"input":[]}"#), 400);
        assert_eq!(status("not json"), 400);
        assert_eq!(status(r#"{"input":"a","input_type":"other"}"#), 400);
        assert_eq!(status(r#"{"input":"a","encoding_format":"hex"}"#), 400);
        let too_many = format!(r#"{{"input":[{}"x"]}}"#, r#""x","#.repeat(MAX_INPUTS));
        assert_eq!(status(&too_many), 400);
        let too_long = format!(r#"{{"input":"{}"}}"#, "x".repeat(MAX_INPUT_BYTES + 1));
        assert_eq!(status(&too_long), 400);
        let huge = vec![b' '; MAX_BODY_BYTES as usize + 1];
        assert_eq!(parse(&huge).unwrap_err().status, 413);
    }
}
