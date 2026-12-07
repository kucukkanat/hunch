//! Bundles: a depth-sliced bundle reproduces the full model at that depth, and quantised
//! bundles stay close to f16. Prints sizes and agreement.
//!
//!     cargo test -p hunch-needle --release --test bundle -- --nocapture

use burn::prelude::*;
use hunch_needle::bundle::{Bundle, Quant};
use hunch_needle::{Checkpoint, Needle};
use std::path::PathBuf;

fn host(t: Tensor<3>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
}

#[test]
fn sliced_and_quantised() {
    let dir = PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/hunch/needle3");
    let (Ok(ck), Ok(tok), Ok(meta)) = (
        Checkpoint::open(&dir.join("checkpoints/needle3.safetensors")),
        std::fs::read(dir.join("tokenizer/tokenizer.model")),
        std::fs::read_to_string(dir.join("golden/meta.json")),
    ) else {
        eprintln!("skipping: no checkpoint");
        return;
    };
    let meta: serde_json::Value = serde_json::from_str(&meta).unwrap();
    let ids: Vec<u32> = meta["prompts"]["tool"]["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let dev = Device::flex();
    let full = Needle::from_checkpoint(&ck, &dev).unwrap();
    let v = 8192;

    for depth in [20, 8, 4] {
        let reference = host(full.forward(&ids, depth));
        for quant in [Quant::F16, Quant::Q8, Quant::Q4, Quant::Cq4, Quant::Cq2] {
            let bytes = Bundle::from_checkpoint(&ck, tok.clone(), depth).unwrap().to_bytes(quant).unwrap();
            let b = Bundle::from_bytes(&bytes).unwrap();
            assert_eq!(b.tokenizer, tok);
            let m = Needle::from_checkpoint(&b.checkpoint(), &dev).unwrap();
            let got = host(m.forward(&ids, depth));
            let scale = reference.iter().fold(0f32, |a, x| a.max(x.abs()));
            let rel = got.iter().zip(&reference).fold(0f32, |a, (x, y)| a.max((x - y).abs())) / scale;
            let argmax = |s: &[f32]| s.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
            let agree = (0..ids.len()).filter(|&i| argmax(&got[i * v..(i + 1) * v]) == argmax(&reference[i * v..(i + 1) * v])).count();
            println!("depth {depth:2} {quant:?}: {:6.1} MB, logits rel {rel:.2e}, argmax agree {agree}/{}", bytes.len() as f64 / 1e6, ids.len());
            match quant {
                Quant::F16 => assert!(rel < 1e-5 && agree == ids.len(), "sliced f16 bundle must match"),
                Quant::Q8 => assert!(agree * 100 >= ids.len() * 95),
                Quant::Q4 => {}
                Quant::Cq4 => assert!(agree * 100 >= ids.len() * 90),
                Quant::Cq2 => assert!(agree * 100 >= ids.len() * 75),
            }
        }
    }
}
