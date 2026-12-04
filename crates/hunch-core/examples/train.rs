//! Train a task, inspect metrics, save the bundle.
//!
//! cargo run --release -p hunch-core --example train -- models/hunch-small.hunch datasets/ticket-triage
use hunch_core::train::{evaluate, train_task};
use hunch_core::{serde_json, Example, Model, TrainOptions};

fn main() -> hunch_core::Result<()> {
    let mut args = std::env::args().skip(1);
    let model_path = args
        .next()
        .unwrap_or_else(|| "models/hunch-small.hunch".into());
    let dir = args
        .next()
        .unwrap_or_else(|| "datasets/ticket-triage".into());

    let task: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/task.json"))?)?;
    let questions = task["questions"].as_object().unwrap().clone();
    let examples: Vec<Example> = std::fs::read_to_string(format!("{dir}/data.jsonl"))?
        .lines()
        .take(300)
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;

    let mut model = Model::from_bytes(&std::fs::read(model_path)?)?;
    let opts = TrainOptions {
        epochs: 30,
        validation: 0.2,
        ..Default::default()
    };
    let report = train_task(
        &mut model,
        "triage",
        &questions,
        &examples,
        &opts,
        &mut |p| {
            if p.question != "(encoding)" && p.epoch == p.epochs {
                println!("{:<10} final loss {:.4}", p.question, p.loss);
            }
        },
    )?;
    for (q, m) in &report.metrics {
        println!(
            "{q:<10} zero-shot {} -> trained {}",
            report.zero_shot[q]["accuracy"], m["accuracy"]
        );
    }

    // Evaluate on rows the model never saw.
    let holdout: Vec<Example> = examples.iter().rev().take(50).cloned().collect();
    let m = evaluate(&model, &questions, &holdout, false)?;
    println!("holdout team accuracy {}", m["team"]["accuracy"]);

    std::fs::write("triage.hunch", model.to_bytes()?)?;
    println!("saved triage.hunch with tasks {:?}", model.task_names());
    Ok(())
}
