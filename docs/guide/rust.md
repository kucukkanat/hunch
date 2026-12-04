# Rust

`hunch-core` is the engine behind every runtime. Add it as a git dependency:

```toml
[dependencies]
hunch-core = { git = "https://github.com/kucukkanat/hunch" }
```

The examples on this page are compiled in CI from [`crates/hunch-core/examples`](https://github.com/kucukkanat/hunch/tree/main/crates/hunch-core/examples). Run them with:

```sh
cargo run --release -p hunch-core --example typed -- models/hunch-nano.hunch
```

## `#[derive(Task)]` and `#[derive(Choice)]`

Fields are answers: `Noul`, `Choice<E>`, `Score`, `Spans`. Each field's attribute is its question.

```rust
use hunch_core::{serde_json::json, Choice, Model, Noul, Score, Spans, Task};

#[derive(Choice, Debug, PartialEq)]
enum Team {
    #[criteria("Charges, refunds, invoices and subscriptions")]
    Payments,
    #[criteria("Deliveries, parcels, tracking and addresses")]
    Shipping,
    #[criteria("Login, passwords and profile settings")]
    Account,
}

#[derive(Task, Debug)]
struct Triage {
    #[noul("Does this need a reply within the hour?", yes = "The customer is blocked or losing money", no = "A question or minor issue")]
    urgent: Noul,
    #[choice("Which team owns this ticket?")]
    team: Choice<Team>,
    #[score("How severe is the impact?", levels("Cosmetic or a question", "Degraded with a workaround", "Customer is blocked", "Outage or data loss"))]
    severity: Score,
    #[spans("Who is mentioned?", person = "A person's name")]
    people: Spans,
}

fn main() -> hunch_core::Result<()> {
    let model = Model::from_bytes(&std::fs::read("models/hunch-nano.hunch")?)?;
    let state = json!({ "subject": "Card declined", "body": "Hi, Ana here. My card is declined every time and I cannot finish my order." });

    let a = model.ask::<Triage>(&state)?;
    let t = &a.answers;
    println!("team      {:?} (confidence {:.2})", t.team.choice, t.team.confidence);
    println!("urgent    {} (p = {:.2})", t.urgent.is_yes(), t.urgent.p);
    println!("severity  {:.2} {:?}", t.severity.score, t.severity.probabilities);
    println!("people    {:?}", t.people.iter().map(|s| &s.text).collect::<Vec<_>>());

    if t.team.choice == Team::Payments && t.urgent.is_yes() {
        println!("-> page the payments on-call");
    }
    Ok(())
}
```
```
team      Payments (confidence 0.41)
urgent    true (p = 0.50)
severity  1.47 [0.1317, 0.3886, 0.3559, 0.1238]
people    []
-> page the payments on-call
```

Zero-shot, nano is barely sure (`urgent` sits at 0.50, and the span head finds no person). That is the cue to [train](#training).

Attribute reference:

| attribute | arguments |
|---|---|
| `#[noul("…")]` | `yes = "…"`, `no = "…"` (optional criteria) |
| `#[choice("…")]` | options come from the enum's `#[criteria("…")]` |
| `#[score("…", levels("…", "…"))]` | ordered levels, first = 0 |
| `#[spans("…", label = "…", …)]` | one `label = "description"` per entity type, optional `threshold = 0.4` |
| `#[name = "…"]` on a variant | override the snake_case option name |

The task's name is the struct name in snake_case (`Triage` → `"triage"`), which is how trained heads are matched. `a.warnings` carries `ZERO_SHOT_FALLBACK`, `NO_SPAN_HEAD` and `TRUNCATED`.

## `Model::decide` and `Model::decide_batch`

Untyped, Jev-compatible requests, for questions that come from config or a database.

```rust
use hunch_core::{serde_json::json, DecisionRequest, Model};

let model = Model::from_bytes(&std::fs::read("models/hunch-small.hunch")?)?;
let req: DecisionRequest = hunch_core::serde_json::from_value(json!({
    "state": "Where is my parcel? Tracking has not moved in a week.",
    "questions": {
        "team": { "type": "choice", "instructions": "Which team?",
                  "criteria": { "payments": "Charges and refunds", "shipping": "Parcels and delivery" } }
    }
}))?;

let res = model.decide(&req)?;
println!("{}", hunch_core::serde_json::to_string(&res.answers["team"])?);

let states = vec![json!("Charged twice"), json!("Parcel arrived crushed"), json!("Refund missing")];
for r in model.decide_batch(&states, &req)? {
    println!("{}", r.answers["team"]["choice"]);
}
```
```
{"type":"choice","choice":"shipping","probabilities":{"payments":0.0015,"shipping":0.9985},"confidence":0.997}
"payments"
"shipping"
"payments"
```

## Errors

`hunch_core::Result<T>` uses `HunchError`; `code()` returns a stable string.

```rust
let bad: DecisionRequest = hunch_core::serde_json::from_value(json!({
    "state": "x", "questions": { "t": { "type": "choice", "criteria": { "only": "one" } } }
}))?;
if let Err(e) = model.decide(&bad) {
    println!("{}: {e}", e.code());
}
```
```
INVALID_CRITERIA: invalid criteria for question `t`: choice needs at least two options
```

## Training

`train_task` trains every question of a task in place and installs it in the model; `evaluate` scores any labeled rows.

```rust
use hunch_core::train::{evaluate, train_task};
use hunch_core::{serde_json, Example, Model, TrainOptions};

let task: serde_json::Value = serde_json::from_str(&std::fs::read_to_string("datasets/ticket-triage/task.json")?)?;
let questions = task["questions"].as_object().unwrap().clone();
let examples: Vec<Example> = std::fs::read_to_string("datasets/ticket-triage/data.jsonl")?
    .lines()
    .take(300)
    .map(serde_json::from_str)
    .collect::<Result<_, _>>()?;

let mut model = Model::from_bytes(&std::fs::read("models/hunch-small.hunch")?)?;
let opts = TrainOptions { epochs: 30, validation: 0.2, ..Default::default() };
let report = train_task(&mut model, "triage", &questions, &examples, &opts, &mut |p| {
    if p.question != "(encoding)" && p.epoch == p.epochs {
        println!("{:<10} final loss {:.4}", p.question, p.loss);
    }
})?;
for (q, m) in &report.metrics {
    println!("{q:<10} zero-shot {} -> trained {}", report.zero_shot[q]["accuracy"], m["accuracy"]);
}

let holdout: Vec<Example> = examples.iter().rev().take(50).cloned().collect();
println!("holdout team accuracy {}", evaluate(&model, &questions, &holdout, false)?["team"]["accuracy"]);

std::fs::write("triage.hunch", model.to_bytes()?)?;
println!("saved triage.hunch with tasks {:?}", model.task_names());
```
```
urgent     final loss 0.0005
team       final loss 0.0001
severity   final loss 0.0723
urgent     zero-shot 0.75 -> trained 0.9667
team       zero-shot 0.95 -> trained 1.0
severity   zero-shot 0.4167 -> trained 0.8667
holdout team accuracy 1.0
saved triage.hunch with tasks ["triage"]
```

The progress callback also reports encoding as `question == "(encoding)"`, with `epoch`/`epochs` meaning examples done and total.

`TrainOptions` fields: `method` (`"head"`), `epochs` (30), `lr` (0.005), `batch_size` (32), `validation` (0.2), `seed` (42), `weight_decay` (0.001), `span_pos_weight` (4.0), `span_batch_size` (8), `span_epochs` (`Some(12)`).

## Bundles

```rust
let header = hunch_core::Bundle::read_header(&bytes)?; // cheap: no weights loaded
println!("{} {} {:?}", header.name, header.tier, header.tasks.keys().collect::<Vec<_>>());

let model = Model::from_bytes(&bytes)?;
println!("{}", model.info()); // same JSON as `hunch inspect`
std::fs::write("copy.hunch", model.to_bytes()?)?;
```
