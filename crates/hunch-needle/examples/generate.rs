//! Greedy generation on the golden tool-calling prompt, with timings per depth.
//! No KV cache yet: every step re-runs the whole sequence.
//!
//!     cargo run -p hunch-needle --release --example generate [--features wgpu] -- [cpu|wgpu]

use burn::prelude::*;
use hunch_needle::{Checkpoint, Needle};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let dir = PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/hunch/needle3");
    let backend = std::env::args().nth(1).unwrap_or_else(|| "cpu".into());
    let device = match backend.as_str() {
        #[cfg(feature = "wgpu")]
        "wgpu" => Device::wgpu(Default::default()),
        _ => Device::flex(),
    };

    let ck = Checkpoint::open(&dir.join("checkpoints/needle3.safetensors")).unwrap();
    let consts = std::fs::read(dir.join("golden/consts.safetensors")).unwrap();
    let st = safetensors::SafeTensors::deserialize(&consts).unwrap();
    let perm = |n: &str| -> Vec<i32> {
        st.tensor(n).unwrap().data().chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect()
    };
    let model = Needle::load(&ck, (&perm("hada_perm1"), &perm("hada_perm2")), &device).unwrap();

    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("golden/meta.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = meta["prompts"]["tool"]["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let vocab: Vec<String> = std::fs::read_to_string(dir.join("tokenizer/tokenizer.vocab"))
        .unwrap()
        .lines()
        .map(|l| l.split('\t').next().unwrap().replace('\u{2581}', " "))
        .collect();

    println!("backend {backend}, prompt {} tokens", prompt.len());
    for depth in [4, 8, 20] {
        let _ = model.forward(&prompt, depth).into_data(); // warm up
        let t0 = Instant::now();
        let _ = model.forward(&prompt, depth).into_data();
        let prefill = t0.elapsed();

        let mut toks = prompt.clone();
        let t0 = Instant::now();
        let mut out = String::new();
        for _ in 0..64 {
            let logits = model.forward(&toks, depth);
            let [_, t, v] = logits.dims();
            let last = logits.narrow(1, t - 1, 1).reshape([v]);
            let next = last.argmax(0).into_data().convert::<i64>().into_vec::<i64>().unwrap()[0] as u32;
            if next == 1 {
                break; // EOS
            }
            out.push_str(&vocab[next as usize]);
            toks.push(next);
        }
        let n = toks.len() - prompt.len();
        println!(
            "depth {depth:2}: prefill {:>6.1} ms ({:>5.0} tok/s) | {n} tokens in {:.2}s (no KV cache)\n  {out}",
            prefill.as_secs_f64() * 1e3,
            prompt.len() as f64 / prefill.as_secs_f64(),
            t0.elapsed().as_secs_f64(),
        );
    }
}
