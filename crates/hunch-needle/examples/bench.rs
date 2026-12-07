//! Prefill throughput: median of several full forward passes per (depth, length).
//!
//!     cargo run -p hunch-needle --release --features wgpu --example bench -- wgpu
//!     cargo run -p hunch-needle --release --example bench -- cpu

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

    println!("backend {backend}  (prefill tok/s, median of 5)");
    println!("{:>6} {:>10} {:>10} {:>10}", "len", "depth 4", "depth 8", "depth 20");
    for len in lens() {
        // Deterministic pseudo-text token ids.
        let toks: Vec<u32> = (0..len as u32).map(|i| 4 + (i * 2654435761u32 >> 19) % 8000).collect();
        let mut row = format!("{len:>6}");
        for depth in [4, 8, 20] {
            let _ = model.forward(&toks, depth).into_data(); // warm-up / compile
            let mut times: Vec<f64> = (0..reps())
                .map(|_| {
                    let t0 = Instant::now();
                    let _ = model.forward(&toks, depth).into_data();
                    t0.elapsed().as_secs_f64()
                })
                .collect();
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times[times.len() / 2];
            row += &format!(" {:>10}", format!("{:.0} ({:.1}ms)", len as f64 / med, med * 1e3));
        }
        println!("{row}");
    }
}

fn lens() -> Vec<usize> {
    std::env::var("LENS").ok().map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![1, 64, 256, 1024])
}

fn reps() -> usize {
    std::env::var("REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(5)
}
