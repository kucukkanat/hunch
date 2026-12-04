# Rust

`hunch-core` is the engine behind every runtime. Add it as a git dependency:

```toml
[dependencies]
hunch-core = { git = "https://github.com/kucukkanat/hunch" }
```

## Typed tasks

```rust
use hunch_core::{Choice, Model, Noul, Score, Spans, Task};

#[derive(Choice, Debug, PartialEq)]
enum Team {
    #[criteria("Charges, refunds and invoices")] Payments,
    #[criteria("Parcels, tracking and delivery")] Shipping,
}

#[derive(Task, Debug)]
struct Triage {
    #[noul("Does this need a reply within the hour?", yes = "Customer is blocked", no = "Can wait")]
    urgent: Noul,
    #[choice("Which team owns it?")]
    team: Choice<Team>,
    #[score("How severe?", levels("cosmetic", "degraded", "blocked", "outage"))]
    severity: Score,
    #[spans("Extract people", person = "A person's name", threshold = 0.5)]
    people: Spans,
}

let model = Model::from_bytes(&std::fs::read("triage.hunch")?)?;
let a = model.ask::<Triage>(&serde_json::json!({ "body": "Ana here, charged twice" }))?;
if a.answers.urgent.is_yes() && a.answers.team.choice == Team::Payments { /* ... */ }
```

Variant names become snake_case option names; override one with `#[name = "..."]`.

## Untyped

```rust
let req: hunch_core::DecisionRequest = serde_json::from_str(body)?;
let res = model.decide(&req)?;
let many = model.decide_batch(&states, &req)?;
```

## Training

```rust
use hunch_core::{train::train_task, Example, TrainOptions};

let mut model = Model::from_bytes(&bytes)?;
let report = train_task(&mut model, "triage", &questions, &examples, &TrainOptions::default(), &mut |p| {
    eprintln!("{} epoch {} loss {:.4}", p.question, p.epoch, p.loss);
})?;
std::fs::write("triage.hunch", model.to_bytes()?)?;
```

Errors are `hunch_core::HunchError`; `err.code()` returns the stable code listed in [Errors and warnings](../reference/errors).
