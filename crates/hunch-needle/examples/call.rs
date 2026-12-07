//! Constrained tool calls and typed decisions with option probabilities.
//!
//!     cargo run -p hunch-needle --release --example call [--features wgpu] -- [cpu|wgpu] [depth]

use burn::prelude::*;
use hunch_needle::generate::{Engine, GenOptions};
use hunch_needle::grammar::Ty;
use hunch_needle::prompt::encode_prompt;
use hunch_needle::{Checkpoint, Needle, Tokenizer};
use serde_json::json;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let dir = PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/hunch/needle3");
    let backend = std::env::args().nth(1).unwrap_or_else(|| "cpu".into());
    let depth: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    let device = match backend.as_str() {
        #[cfg(feature = "wgpu")]
        "wgpu" => Device::wgpu(Default::default()),
        _ => Device::flex(),
    };
    let ck = Checkpoint::open(&dir.join("checkpoints/needle3.safetensors")).unwrap();
    let tok = Tokenizer::from_model_bytes(&std::fs::read(dir.join("tokenizer/tokenizer.model")).unwrap()).unwrap();
    let engine = Engine::new(Needle::from_checkpoint(&ck, &device).unwrap(), tok);

    let weather = vec![json!({"name": "get_weather", "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}})];
    let triage = vec![json!({"name": "triage", "description": "Triage a support ticket.",
        "parameters": {"type": "object", "properties": {
            "urgent": {"type": "boolean", "description": "Does this need a reply within the hour?"},
            "team": {"type": "string", "enum": ["payments", "shipping", "account"], "description": "Which team owns it?"},
            "severity": {"type": "string", "enum": ["cosmetic", "degraded", "blocked", "outage"], "description": "How severe is it?"}},
        "required": ["urgent", "team", "severity"]}})];

    let cases = [
        ("What's the weather in Lagos in fahrenheit?", &weather, 0, 4),
        ("Tell me a joke about cats", &weather, 0, 4),
        ("Subject: Charged twice\nMy card was charged twice for one order and I can't check out now.", &triage, 1, 1),
        ("Subject: Parcel late\nMy parcel is a day late, no rush, just curious.", &triage, 1, 1),
    ];
    for think in [false, true] {
        println!("== backend {backend}, depth {depth}, think {think}");
        for (query, tools, min, max) in &cases {
            let prompt = encode_prompt(&engine.tok, None, tools, query);
            let ty = Ty::calls(tools, *min, *max);
            let opts = GenOptions { depth, think, ..Default::default() };
            let _ = engine.complete(&prompt, &ty, &opts); // warm-up
            let t0 = Instant::now();
            let c = engine.complete(&prompt, &ty, &opts).unwrap();
            println!("{:?}\n  -> {}  ({} tokens, {:.0} ms)", query.lines().last().unwrap(), c.text, c.tokens, t0.elapsed().as_secs_f64() * 1e3);
            if let Some(r) = &c.reasoning {
                println!("  think: {r}");
            }
            for d in &c.decisions {
                let opts: Vec<String> = d.options.iter().zip(&d.probs).map(|(o, p)| format!("{o}={p:.3}")).collect();
                println!("  {:?} {}: {}", d.role, d.path.join("."), opts.join(" "));
            }
        }
    }
}
