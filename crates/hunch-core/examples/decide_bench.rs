//! Repeat one decision to separate compilation from steady-state cost.
//!
//! cargo run --release -p hunch-core --features wgpu --example decide_bench -- model.hunch request.json [gpu]
use hunch_core::{DecisionRequest, Model};
use std::time::Instant;

fn main() -> hunch_core::Result<()> {
    let mut args = std::env::args().skip(1);
    let model_path = args.next().expect("model");
    let req: DecisionRequest = hunch_core::serde_json::from_str(&std::fs::read_to_string(args.next().expect("request"))?)?;
    let gpu = args.next().as_deref() == Some("gpu");
    #[cfg(feature = "wgpu")]
    let device = if gpu { hunch_core::burn::prelude::Device::wgpu(Default::default()) } else { hunch_core::burn::prelude::Device::flex() };
    #[cfg(not(feature = "wgpu"))]
    let device = { let _ = gpu; hunch_core::burn::prelude::Device::flex() };
    let model = Model::from_bytes_on(&std::fs::read(model_path)?, device)?;
    for i in 0..5 {
        let t = Instant::now();
        let r = model.decide(&req)?;
        println!("run {i}: {:.0} ms ({} in, {} out)", t.elapsed().as_secs_f64() * 1e3, r.usage.input_tokens, r.usage.output_tokens);
    }
    Ok(())
}
