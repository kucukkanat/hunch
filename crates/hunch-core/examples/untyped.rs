//! Raw Jev requests, batches and error codes.
//!
//! cargo run --release -p hunch-core --example untyped -- models/hunch-small.hunch
use hunch_core::{serde_json::json, DecisionRequest, Model};

fn main() -> hunch_core::Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/hunch-small.hunch".into());
    let model = Model::from_bytes(&std::fs::read(path)?)?;

    let req: DecisionRequest = hunch_core::serde_json::from_value(json!({
        "state": "Where is my parcel? Tracking has not moved in a week.",
        "questions": {
            "team": { "type": "choice", "instructions": "Which team?",
                      "criteria": { "payments": "Charges and refunds", "shipping": "Parcels and delivery" } }
        }
    }))?;
    let res = model.decide(&req)?;
    println!(
        "{}",
        hunch_core::serde_json::to_string(&res.answers["team"])?
    );

    // Same questions, many states: one encoder pass per batch.
    let states = vec![
        json!("Charged twice"),
        json!("Parcel arrived crushed"),
        json!("Refund missing"),
    ];
    for r in model.decide_batch(&states, &req)? {
        println!("{}", r.answers["team"]["choice"]);
    }

    // Every error has a stable code.
    let bad: DecisionRequest = hunch_core::serde_json::from_value(json!({
        "state": "x", "questions": { "t": { "type": "choice", "criteria": { "only": "one" } } }
    }))?;
    if let Err(e) = model.decide(&bad) {
        println!("{}: {e}", e.code());
    }
    Ok(())
}
