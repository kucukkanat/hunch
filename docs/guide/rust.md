# Rust

`hunch-core` is the engine behind every runtime. Every example on this page is a complete `src/main.rs` for a crate with this `Cargo.toml`:

```toml
[package]
name = "hunch-example"
version = "0.1.0"
edition = "2021"

[dependencies]
hunch-core = { git = "https://github.com/kucukkanat/hunch" }
# GPU support (Metal, Vulkan, DirectX through wgpu):
# hunch-core = { git = "https://github.com/kucukkanat/hunch", features = ["wgpu", "autotune"] }
```

Run with `cargo run --release`. `Model::load("needle-8")` reads `~/.cache/hunch/needle-8.hunch` (see [Install](./install)); pass a path to load any other file.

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
    let model = Model::load("needle-8")?;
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

`a.warnings` carries `ZERO_SHOT_FALLBACK` for questions outside the trained task.

## Raw requests, tool calls and embeddings

```rust
use hunch_core::{serde_json::json, DecisionRequest, Model, ToolRequest};

fn main() -> hunch_core::Result<()> {
    let model = Model::load("needle-8")?;

    let req: DecisionRequest = hunch_core::serde_json::from_value(json!({
        "state": "Where is my parcel? Tracking has not moved in a week.",
        "questions": {"team": {"type": "choice", "instructions": "Which team?",
            "criteria": {"payments": "Charges and refunds", "shipping": "Parcels and delivery"}}}
    }))?;
    println!("{}", model.decide(&req)?.answers["team"]);

    let call = model.call_tools(&ToolRequest {
        query: "Weather in Oslo in celsius?".into(),
        tools: vec![json!({"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}})],
        ..Default::default()
    })?;
    println!("{} ({})", call.calls, call.reasoning.unwrap_or_default());

    let e = model.embed_texts(&["refund please".into(), "money back".into()])?;
    println!("cosine {:.3}", e[0].iter().zip(&e[1]).map(|(a, b)| a * b).sum::<f32>());
    Ok(())
}
```

## Training

```rust
use hunch_core::{serde_json, Example, Model, TrainOptions};

fn main() -> hunch_core::Result<()> {
    let mut model = Model::load("needle-4")?;
    let questions = serde_json::json!({
        "mood": {"type": "choice", "instructions": "How does the customer feel?", "criteria": {"happy": "Pleased", "angry": "Upset"}}
    });
    let rows: Vec<Example> = serde_json::from_value(serde_json::json!([
        {"state": "Love it", "answers": {"mood": "happy"}},
        {"state": "Broken again", "answers": {"mood": "angry"}},
        {"state": "Great service", "answers": {"mood": "happy"}},
        {"state": "Refund me now", "answers": {"mood": "angry"}}
    ]))?;
    let opts = TrainOptions { epochs: Some(2), validation: 0.0, ..Default::default() };
    let report = hunch_core::train::train_task(&mut model, "mood", questions.as_object().unwrap(), &rows, &opts, |p| {
        println!("step {}/{} loss {:.3}", p.step, p.total, p.loss);
        true
    })?;
    println!("trained on {} rows", report.train_examples);
    std::fs::write("mood.hunch", model.to_bytes()?)?;
    Ok(())
}
```

## GPU

```rust
use hunch_core::Model;

fn main() -> hunch_core::Result<()> {
    let bytes = std::fs::read(hunch_core::model::resolve_model_path("needle-8"))?;
    // With the `wgpu` feature: let device = hunch_core::burn::prelude::Device::wgpu(Default::default());
    let device = hunch_core::burn::prelude::Device::flex();
    let model = Model::from_bytes_on(&bytes, device)?;
    println!("{}", model.info());
    Ok(())
}
```

## The engine: `hunch-needle`

`hunch-core` builds on `hunch-needle`, the Needle 3 port, which you can use directly: `Needle` (forward pass, KV-cached `extend`, embeddings), `Tokenizer`, `prompt` (Cactus's chat template), `grammar` (the constrained-decoding matcher), `generate::Engine` (constrained decoding with option scoring), `train` (LoRA) and `bundle`. Async variants (`complete_async`, `train_async`, …) exist for the browser, where GPU results can only be read asynchronously.
