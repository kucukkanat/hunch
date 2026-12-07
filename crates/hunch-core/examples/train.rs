//! Post-train a task on labeled rows and save the bundle.
//!
//! cargo run --release -p hunch-core --example train -- needle.hunch datasets/ticket-triage
use hunch_core::{serde_json, Example, Model, TrainOptions};

fn main() -> hunch_core::Result<()> {
    let mut args = std::env::args().skip(1);
    let model_path = args.next().unwrap_or_else(|| "needle.hunch".into());
    let dir = args.next().unwrap_or_else(|| "datasets/ticket-triage".into());
    let mut model = Model::from_bytes(&std::fs::read(&model_path)?)?;

    let task: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/task.json"))?)?;
    let questions = task["questions"].as_object().unwrap().clone();
    let rows: Vec<Example> = std::fs::read_to_string(format!("{dir}/data.jsonl"))?
        .lines()
        .take(200)
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    let opts = TrainOptions { epochs: Some(2), ..Default::default() };
    let report = hunch_core::train::train_task(&mut model, "triage", &questions, &rows, &opts, |p| {
        println!("step {}/{} loss {:.4}", p.step, p.total, p.loss);
        true
    })?;
    println!("{}", serde_json::to_string_pretty(&report.metrics)?);
    std::fs::write("triage.hunch", model.to_bytes()?)?;
    Ok(())
}
