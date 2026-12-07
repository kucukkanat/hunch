//! Parity with the `sentencepiece` library on golden encodings from
//! `scripts/needle-ref/dump_tokenizer.py`. Skips when the files are missing.

use hunch_needle::tokenizer::Tokenizer;
use std::path::PathBuf;

#[test]
fn matches_sentencepiece() {
    let dir = PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/hunch/needle3");
    let (Ok(model), Ok(golden)) = (
        std::fs::read(dir.join("tokenizer/tokenizer.model")),
        std::fs::read_to_string(dir.join("golden/tokenizer.json")),
    ) else {
        eprintln!("skipping: no tokenizer model or golden file");
        return;
    };
    let tok = Tokenizer::from_model_bytes(&model).unwrap();
    assert_eq!(tok.vocab_size(), 8192);
    let g: serde_json::Value = serde_json::from_str(&golden).unwrap();
    let cases = g["cases"].as_array().unwrap();
    let decoded = g["decode_check"].as_array().unwrap();
    let mut bad = 0;
    for (c, d) in cases.iter().zip(decoded) {
        let text = c["text"].as_str().unwrap();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let got = tok.encode(text);
        if got != want {
            bad += 1;
            eprintln!("MISMATCH {text:?}\n  want {want:?}\n  got  {got:?}");
        }
        assert_eq!(tok.decode(&want), d.as_str().unwrap(), "decode {text:?}");
    }
    assert_eq!(bad, 0, "{bad}/{} encodings differ", cases.len());
    println!("{} encodings match", cases.len());
}
