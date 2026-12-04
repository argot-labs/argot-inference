//! Compare this engine's vectors with ones from the fp32 PyTorch reference model.

use argot_embed::{Embedder, InputType};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixtures {
    reference: String,
    items: Vec<Item>,
}

#[derive(Deserialize)]
struct Item {
    text: String,
    input_type: String,
    vector: Vec<f32>,
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| -> f64 {
        x.iter()
            .zip(y)
            .map(|(p, q)| f64::from(*p) * f64::from(*q))
            .sum()
    };
    dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt())
}

pub fn run(embedder: &Embedder, path: &str, min_cosine: f64) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let fixtures: Fixtures = serde_json::from_slice(&bytes).map_err(|e| format!("{path}: {e}"))?;
    if fixtures.items.is_empty() {
        return Err(format!("{path}: no items"));
    }
    let (mut lowest, mut total) = (1.0f64, 0.0f64);
    for item in &fixtures.items {
        let input_type = match item.input_type.as_str() {
            "query" => InputType::Query,
            "document" => InputType::Document,
            other => return Err(format!("{path}: unknown input_type {other}")),
        };
        let out = embedder
            .embed(&[item.text.as_str()], input_type, None)
            .map_err(|e| e.to_string())?;
        if out[0].vector.len() != item.vector.len() {
            return Err("vector length differs from the reference".into());
        }
        let c = cosine(&out[0].vector, &item.vector);
        lowest = lowest.min(c);
        total += c;
    }
    println!(
        "{} texts against {}: cosine mean {:.6}, lowest {:.6} (limit {min_cosine})",
        fixtures.items.len(),
        fixtures.reference,
        total / fixtures.items.len() as f64,
        lowest
    );
    // written this way round so that a NaN fails
    if lowest >= min_cosine {
        Ok(())
    } else {
        Err("below the limit".into())
    }
}
