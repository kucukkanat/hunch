//! Prompt rendering parity with Cactus (goldens from `scripts/needle-ref/dump_render.py` and
//! `dump.py`). Skips when the files are missing.

use hunch_needle::prompt::{canonical_tools, compact, encode_prompt};
use hunch_needle::tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/hunch/needle3")
}

#[test]
fn tools_match_engine() {
    let Ok(text) = std::fs::read_to_string(dir().join("golden/render.json")) else {
        eprintln!("skipping: no golden/render.json");
        return;
    };
    let cases: Vec<Value> = serde_json::from_str(&text).unwrap();
    for c in &cases {
        let tools = c["tools"].as_array().unwrap();
        let ours = compact(&Value::Array(canonical_tools(tools)));
        assert_eq!(ours, c["rendered"].as_str().unwrap());
    }
    println!("{} tool lists match", cases.len());
}

#[test]
fn prompt_ids_match_reference() {
    let (Ok(model), Ok(meta)) = (
        std::fs::read(dir().join("tokenizer/tokenizer.model")),
        std::fs::read_to_string(dir().join("golden/meta.json")),
    ) else {
        eprintln!("skipping: no tokenizer or golden/meta.json");
        return;
    };
    let tok = Tokenizer::from_model_bytes(&model).unwrap();
    let meta: Value = serde_json::from_str(&meta).unwrap();
    let want: Vec<u32> = meta["prompts"]["tool"]["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let tools = vec![json!({
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    })];
    assert_eq!(encode_prompt(&tok, None, &tools, "What's the weather in Lagos?"), want);
}
