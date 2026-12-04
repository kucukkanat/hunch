# Rust

`hunch-core` is the engine behind every runtime. Every example on this page is a complete `src/main.rs` for a crate with this `Cargo.toml`:

```toml
[package]
name = "hunch-example"
version = "0.1.0"
edition = "2021"

[dependencies]
hunch-core = { git = "https://github.com/kucukkanat/hunch" }
```

Run with `cargo run --release`. `Model::load("hunch-small")` reads `~/.cache/hunch/hunch-small.hunch` (see [Install](./install)); pass a path to load any other file.

## Typed tasks: `#[derive(Task)]` and `#[derive(Choice)]`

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
    let model = Model::load("hunch-small")?;
    let state = json!({
        "subject": "Card declined",
        "body": "Hi, Ana here. My card is declined every time and I cannot finish my order."
    });

    let a = model.ask::<Triage>(&state)?;
    let t = &a.answers;
    println!("team      {:?} (confidence {:.2})", t.team.choice, t.team.confidence);
    println!("urgent    {} (p = {:.2})", t.urgent.is_yes(), t.urgent.p);
    println!("severity  {:.2} {:?}", t.severity.score, t.severity.probabilities);
    println!("people    {:?}", t.people.iter().map(|s| &s.text).collect::<Vec<_>>());
    for w in &a.warnings {
        println!("warning   {}: {}", w.code, w.message);
    }

    if t.team.choice == Team::Payments && t.urgent.is_yes() {
        println!("-> page the payments on-call");
    }
    Ok(())
}
```

Attribute reference:

| attribute | arguments |
|---|---|
| `#[noul("…")]` | `yes = "…"`, `no = "…"` (optional criteria) |
| `#[choice("…")]` | options come from the enum's `#[criteria("…")]` |
| `#[score("…", levels("…", "…"))]` | ordered levels, first = 0 |
| `#[spans("…", label = "…", …)]` | one `label = "description"` per entity type, optional `threshold = 0.4` |
| `#[name = "…"]` on a variant | override the snake_case option name |

The task's name is the struct name in snake_case (`Triage` → `"triage"`), which is how trained heads are matched. `a.warnings` carries `ZERO_SHOT_FALLBACK`, `NO_SPAN_HEAD` and `TRUNCATED`.

## Untyped requests: `decide` and `decide_batch`

For questions that come from config or a database. The request is Jev's JSON.

```rust
use hunch_core::serde_json::{self, json};
use hunch_core::{DecisionRequest, Model};

fn main() -> hunch_core::Result<()> {
    let model = Model::load("hunch-small")?;
    let req: DecisionRequest = serde_json::from_value(json!({
        "state": "Where is my parcel? Tracking has not moved in a week.",
        "questions": {
            "team": { "type": "choice", "instructions": "Which team?",
                      "criteria": { "payments": "Charges and refunds", "shipping": "Parcels and delivery" } }
        }
    }))?;

    let res = model.decide(&req)?;
    println!("{}", serde_json::to_string_pretty(&res)?);

    // Same questions, many states: one encoder pass per batch.
    let states = vec![json!("Charged twice"), json!("Parcel arrived crushed"), json!("Refund missing")];
    for r in model.decide_batch(&states, &req)? {
        println!("{}", r.answers["team"]["choice"]);
    }
    Ok(())
}
```

## Errors

`hunch_core::Result<T>` uses `HunchError`; `code()` returns a stable string.

```rust
use hunch_core::serde_json::{self, json};
use hunch_core::{DecisionRequest, Model};

fn main() -> hunch_core::Result<()> {
    let model = Model::load("hunch-small")?;
    let bad: DecisionRequest = serde_json::from_value(json!({
        "state": "x",
        "questions": { "t": { "type": "choice", "criteria": { "only": "one" } } }
    }))?;
    match model.decide(&bad) {
        Ok(_) => println!("unexpected success"),
        Err(e) => println!("{}: {e}", e.code()), // INVALID_CRITERIA: ... choice needs at least two options
    }

    if let Err(e) = Model::load("does-not-exist") {
        println!("{}: {e}", e.code()); // IO_ERROR: ... model not found at ~/.cache/hunch/does-not-exist.hunch
    }
    Ok(())
}
```

## Training

`train_task` trains every question of a task in place and installs it in the model; `evaluate` scores any labeled rows. This program trains on the ticket-triage sample data (downloaded with `curl`, so add nothing to `Cargo.toml`):

```rust
use hunch_core::serde_json::{self, Map, Value};
use hunch_core::train::{evaluate, train_task};
use hunch_core::{Example, Model, TrainOptions};
use std::process::Command;

fn fetch(url: &str) -> String {
    let out = Command::new("curl").args(["-fsSL", url]).output().expect("curl");
    String::from_utf8(out.stdout).expect("utf-8")
}

fn main() -> hunch_core::Result<()> {
    let base = "https://kucukkanat.com/hunch/playground/datasets/ticket-triage";
    let task: Value = serde_json::from_str(&fetch(&format!("{base}/task.json")))?;
    let questions: Map<String, Value> = task["questions"].as_object().unwrap().clone();
    let rows: Vec<Example> = fetch(&format!("{base}/data.jsonl"))
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let (train, holdout) = (&rows[..300], &rows[500..]);

    let mut model = Model::load("hunch-small")?;
    let opts = TrainOptions { epochs: 30, validation: 0.2, ..Default::default() };
    let report = train_task(&mut model, "triage", &questions, train, &opts, &mut |p| {
        if p.question != "(encoding)" && p.epoch == p.epochs {
            println!("{:<10} final loss {:.4}", p.question, p.loss);
        }
    })?;
    for (q, m) in &report.metrics {
        println!("{q:<10} zero-shot {} -> trained {}", report.zero_shot[q]["accuracy"], m["accuracy"]);
    }

    let m = evaluate(&model, &questions, holdout, false)?;
    println!("holdout team accuracy {}", m["team"]["accuracy"]);

    std::fs::write("triage.hunch", model.to_bytes()?)?;
    println!("saved triage.hunch with tasks {:?}", model.task_names());
    Ok(())
}
```

The progress callback also reports encoding as `question == "(encoding)"`, with `epoch`/`epochs` meaning examples done and total.

`TrainOptions` fields: `method` (`"head"`), `epochs` (30), `lr` (0.005), `batch_size` (32), `validation` (0.2), `seed` (42), `weight_decay` (0.001), `span_pos_weight` (4.0), `span_batch_size` (8), `span_epochs` (`Some(12)`).

## Bundles

```rust
use hunch_core::{model::resolve_model_path, Bundle, Model};

fn main() -> hunch_core::Result<()> {
    let path = resolve_model_path("hunch-small");
    let bytes = std::fs::read(&path)?;

    // cheap: reads only the header, no weights
    let header = Bundle::read_header(&bytes)?;
    println!("{} {} from {} ({})", header.name, header.tier, header.source, header.source_license);

    let model = Model::from_bytes(&bytes)?;
    println!("{}", model.info()); // same JSON as `hunch inspect`
    std::fs::write("copy.hunch", model.to_bytes()?)?;
    Ok(())
}
```
