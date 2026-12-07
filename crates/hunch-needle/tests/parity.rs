//! Parity with the JAX reference. Needs the checkpoint and golden files in `~/.cache/hunch/needle3`
//! (see `scripts/needle-ref/dump.py`); skips when they are missing.
//!
//!     cargo test -p hunch-needle --release --test parity -- --nocapture

use burn::prelude::*;
use hunch_needle::model::engram_indices;
use hunch_needle::weights::HostTensor;
use hunch_needle::{Checkpoint, Needle, Output};
use std::path::PathBuf;

fn cache() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/hunch/needle3")
}

fn golden(name: &str) -> Option<Checkpoint> {
    let p = cache().join("golden").join(format!("{name}.safetensors"));
    let bytes = std::fs::read(p).ok()?;
    // Golden files carry no config metadata; read tensors only.
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let mut tensors = std::collections::HashMap::new();
    for (n, v) in st.tensors() {
        let data: Vec<f32> = match v.dtype() {
            safetensors::Dtype::F32 => v.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
            safetensors::Dtype::I32 => v.data().chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as f32).collect(),
            d => panic!("{n}: {d:?}"),
        };
        tensors.insert(n, HostTensor { shape: v.shape().to_vec(), data });
    }
    Some(Checkpoint { config: serde_json::from_str(CFG).unwrap(), tensors })
}

const CFG: &str = r#"{"vocab_size":8192,"d_model":768,"num_heads":12,"num_kv_heads":2,"num_layers":20,"qk_head_dim":48,"v_head_dim":64,"max_seq_len":8192,"engram_slots":18432,"engram_layers":[3,7,11,15,19],"sliding_window":1024,"global_layers":[4,9,14,19],"mhc_lanes":4,"qkv_conv_taps":3}"#;

fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
}

/// Max |a - b| relative to max |b|.
fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-6);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::MIN), |(bi, bv), (i, &x)| if x > bv { (i, x) } else { (bi, bv) }).0
}

fn check(device: Device) {
    let ckpt_path = cache().join("checkpoints/needle3.safetensors");
    let (Some(consts), true) = (golden("consts"), ckpt_path.exists()) else {
        eprintln!("skipping: no checkpoint/golden files in {}", cache().display());
        return;
    };
    let ck = Checkpoint::open(&ckpt_path).unwrap();
    let p1: Vec<i32> = consts.tensors["hada_perm1"].data.iter().map(|&x| x as i32).collect();
    let p2: Vec<i32> = consts.tensors["hada_perm2"].data.iter().map(|&x| x as i32).collect();
    let model = Needle::load(&ck, (&p1, &p2), &device).unwrap();

    for name in ["plain", "tool"] {
        let g = golden(name).unwrap();
        let tokens: Vec<u32> = g.tensors["tokens"].data.iter().map(|&x| x as u32).collect();
        let t = tokens.len();

        let idx: Vec<f32> = engram_indices(&tokens, 3, 18432).into_iter().flatten().map(|x| x as f32).collect();
        assert_eq!(idx, g.tensors["engram_indices"].data, "{name}: engram indices");

        let tr = model.trace(&tokens, 20);
        let e = rel_err(&host(tr.input_embeddings), &g.tensors["input_embeddings"].data);
        println!("{name} ({t} tok): embeddings rel {e:.2e}");
        let d = 768;
        let ek = &g.tensors["engram_k"].data;
        let ev = &g.tensors["engram_v"].data;
        for s in 0..5 {
            let k = rel_err(&host(tr.engram_k[s].clone()), &ek[s * t * d..(s + 1) * t * d]);
            let v = rel_err(&host(tr.engram_v[s].clone()), &ev[s * t * d..(s + 1) * t * d]);
            println!("  engram site {s}: k rel {k:.2e}, v rel {v:.2e}");
            assert!(k < 1e-4 && v < 1e-4);
        }
        let lh = &g.tensors["layer_hidden"].data;
        let mut worst = 0f32;
        for (l, h) in tr.layer_hidden.into_iter().enumerate() {
            let r = rel_err(&host(h), &lh[l * t * d..(l + 1) * t * d]);
            println!("  layer {l:2}: rel {r:.2e}");
            worst = worst.max(r);
        }
        let fh = rel_err(&host(tr.final_hidden), &g.tensors["final_hidden"].data);
        let ours = host(tr.logits);
        let theirs = &g.tensors["logits"].data;
        let lg = rel_err(&ours, theirs);
        let v = 8192;
        let agree = (0..t).filter(|&i| argmax(&ours[i * v..(i + 1) * v]) == argmax(&theirs[i * v..(i + 1) * v])).count();
        println!("  final hidden rel {fh:.2e}, logits rel {lg:.2e}, argmax agree {agree}/{t}");
        assert!(worst < 1e-3, "{name}: layer drift {worst}");
        assert!(lg < 1e-3, "{name}: logits drift {lg}");
        assert_eq!(agree, t, "{name}: argmax disagreement");
    }
}

/// Incremental decoding must reproduce the reference logits at every position, whatever the
/// chunking: token by token, and padded chunks of mixed sizes.
fn check_decode(device: Device) {
    let ckpt_path = cache().join("checkpoints/needle3.safetensors");
    let (Some(consts), true) = (golden("consts"), ckpt_path.exists()) else {
        eprintln!("skipping: no checkpoint/golden files in {}", cache().display());
        return;
    };
    let ck = Checkpoint::open(&ckpt_path).unwrap();
    let p1: Vec<i32> = consts.tensors["hada_perm1"].data.iter().map(|&x| x as i32).collect();
    let p2: Vec<i32> = consts.tensors["hada_perm2"].data.iter().map(|&x| x as i32).collect();
    let model = Needle::load(&ck, (&p1, &p2), &device).unwrap();
    let g = golden("tool").unwrap();
    let tokens: Vec<u32> = g.tensors["tokens"].data.iter().map(|&x| x as u32).collect();
    let theirs = &g.tensors["logits"].data;
    let v = 8192;

    // (chunk sizes, bucket for each chunk)
    let plans: [(&str, Vec<(usize, usize)>); 2] = [
        ("token by token", vec![(1, 1); tokens.len()]),
        ("mixed chunks", {
            let mut p = vec![(20, 32), (7, 8), (8, 8), (3, 8)];
            p.extend(vec![(1, 1); tokens.len() - 38]);
            p
        }),
    ];
    for (name, plan) in plans {
        let mut st = model.new_state(20, 96);
        let mut at = 0;
        let mut worst = 0f32;
        let mut agree = 0;
        for (n, bucket) in plan {
            let chunk = &tokens[at..at + n];
            let ours = host(model.extend(&mut st, chunk, bucket, Output::All).logits);
            for i in 0..n {
                let o = &ours[i * v..(i + 1) * v];
                let t = &theirs[(at + i) * v..(at + i + 1) * v];
                worst = worst.max(rel_err(o, t));
                agree += (argmax(o) == argmax(t)) as usize;
            }
            at += n;
        }
        println!("decode {name}: logits rel {worst:.2e}, argmax agree {agree}/{}", tokens.len());
        assert_eq!(at, tokens.len());
        assert!(worst < 1e-3, "{name}: drift {worst}");
        assert_eq!(agree, tokens.len(), "{name}: argmax disagreement");
    }
}

#[test]
fn decode_cpu() {
    check_decode(Device::flex());
}

#[cfg(feature = "wgpu")]
#[test]
fn decode_wgpu() {
    check_decode(Device::wgpu(Default::default()));
}

#[test]
fn parity_cpu() {
    check(Device::flex());
}

#[cfg(feature = "wgpu")]
#[test]
fn parity_wgpu() {
    check(Device::wgpu(Default::default()));
}

/// Embeddings (probe pool) against the float32 reference, at full depth and a sliced depth.
fn check_embed(device: Device) {
    let dir = cache();
    let (Some(consts), Ok(golden)) = (golden("consts"), std::fs::read_to_string(dir.join("golden/embed.json"))) else {
        eprintln!("skipping: no golden/embed.json");
        return;
    };
    let ck = Checkpoint::open(&dir.join("checkpoints/needle3.safetensors")).unwrap();
    let p1: Vec<i32> = consts.tensors["hada_perm1"].data.iter().map(|&x| x as i32).collect();
    let p2: Vec<i32> = consts.tensors["hada_perm2"].data.iter().map(|&x| x as i32).collect();
    let model = Needle::load(&ck, (&p1, &p2), &device).unwrap();
    let cases: Vec<serde_json::Value> = serde_json::from_str(&golden).unwrap();
    for c in cases {
        let ids: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let want: Vec<f32> = c["embedding"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let depth = c["depth"].as_u64().unwrap() as usize;
        let got = model.embed(&ids, depth).unwrap();
        let cos: f32 = got.iter().zip(&want).map(|(a, b)| a * b).sum();
        let err = rel_err(&got, &want);
        println!("embed {:?} depth {depth}: cos {cos:.6}, rel {err:.2e}", c["text"]);
        assert!(err < 1e-3, "embedding drift {err}");
    }
}

#[test]
fn embed_cpu() {
    check_embed(Device::flex());
}

#[cfg(feature = "wgpu")]
#[test]
fn embed_wgpu() {
    check_embed(Device::wgpu(Default::default()));
}

#[test]
fn builtin_perms_match_reference() {
    let Some(consts) = golden("consts") else { return };
    let want: Vec<u16> = consts.tensors["hada_perm1"].data.iter().chain(&consts.tensors["hada_perm2"].data).map(|&x| x as u16).collect();
    let got: Vec<u16> = include_bytes!("../src/hada_perms.bin").chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    assert_eq!(got, want);
}
