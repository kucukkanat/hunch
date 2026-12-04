//! Typed tasks with derive macros.
//!
//! cargo run --release -p hunch-core --example typed -- models/hunch-small.hunch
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
    #[noul(
        "Does this need a reply within the hour?",
        yes = "The customer is blocked or losing money",
        no = "A question or minor issue"
    )]
    urgent: Noul,
    #[choice("Which team owns this ticket?")]
    team: Choice<Team>,
    #[score(
        "How severe is the impact?",
        levels(
            "Cosmetic or a question",
            "Degraded with a workaround",
            "Customer is blocked",
            "Outage or data loss"
        )
    )]
    severity: Score,
    #[spans("Who is mentioned?", person = "A person's name")]
    people: Spans,
}

fn main() -> hunch_core::Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/hunch-small.hunch".into());
    let model = Model::from_bytes(&std::fs::read(path)?)?;

    let state = json!({ "subject": "Card declined", "body": "Hi, Ana here. My card is declined every time and I cannot finish my order." });
    let a = model.ask::<Triage>(&state)?;
    let t = &a.answers;

    println!(
        "team      {:?} (confidence {:.2})",
        t.team.choice, t.team.confidence
    );
    println!("urgent    {} (p = {:.2})", t.urgent.is_yes(), t.urgent.p);
    println!(
        "severity  {:.2} {:?}",
        t.severity.score, t.severity.probabilities
    );
    println!(
        "people    {:?}",
        t.people.iter().map(|s| &s.text).collect::<Vec<_>>()
    );
    for w in &a.warnings {
        println!("warning   {} {}", w.code, w.message);
    }
    if t.team.choice == Team::Payments && t.urgent.is_yes() {
        println!("-> page the payments on-call");
    }
    Ok(())
}
