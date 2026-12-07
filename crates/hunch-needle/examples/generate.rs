//! Greedy generation on the golden tool-calling prompt with the KV cache: one padded prefill
//! chunk, then fixed-shape single-token steps.
//!
//!     cargo run -p hunch-needle --release --example generate [--features wgpu] -- [cpu|wgpu] [capacity]

use burn::prelude::*;
use hunch_needle::{Checkpoint, Needle, Output};
use std::path::PathBuf;
use std::time::Instant;

const EOS: u32 = 1;

fn main() {
    let dir = PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/hunch/needle3");
    let backend = std::env::args().nth(1).unwrap_or_else(|| "cpu".into());
    let capacity: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(256);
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
        .map(|l| l.split('\t').next().unwrap().replace('\u{2581}', " ").replace("<0x0A>", "\n"))
        .collect();
    let bucket = prompt.len().next_power_of_two().max(16);

    println!("backend {backend}, prompt {} tokens (bucket {bucket}), cache capacity {capacity}", prompt.len());
    for depth in [4, 8, 20] {
        for round in 0..2 {
            let mut state = model.new_state(depth, capacity);
            let t0 = Instant::now();
            let logits = model.extend(&mut state, &prompt, bucket, Output::Last).logits;
            let mut next = argmax(logits);
            let prefill = t0.elapsed();

            let mut out = String::new();
            let mut steps = Vec::new();
            while next != EOS && state.pos < capacity && steps.len() < 64 {
                out.push_str(&vocab[next as usize]);
                let t = Instant::now();
                next = argmax(model.extend(&mut state, &[next], 1, Output::Last).logits);
                steps.push(t.elapsed().as_secs_f64() * 1e3);
            }
            let first = steps.first().copied().unwrap_or(0.0);
            let mut rest = steps[1..].to_vec();
            rest.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = rest.get(rest.len() / 2).copied().unwrap_or(0.0);
            println!(
                "depth {depth:2} {}: prefill {:>7.1} ms | {} steps, first {first:.1} ms, median {med:.2} ms = {:.0} tok/s",
                if round == 0 { "cold" } else { "warm" },
                prefill.as_secs_f64() * 1e3,
                steps.len(),
                1e3 / med,
            );
            if round == 1 && depth == 20 {
                println!("  {}", out.replace('\n', "\\n"));
            }
        }
    }
}

fn argmax(logits: Tensor<3>) -> u32 {
    let v = logits.dims()[2];
    logits.reshape([v]).argmax(0).into_data().convert::<i64>().try_to_vec::<i64>().unwrap()[0] as u32
}
