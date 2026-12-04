use hunch_core::typed::TypedTask;
use hunch_core::{Choice, Noul, Score, Spans, Task};

#[derive(Choice, Debug, PartialEq)]
enum Team {
    #[criteria("Charges, refunds and invoices")]
    Payments,
    #[criteria("Parcels and delivery")]
    #[name = "logistics"]
    Shipping,
}

#[allow(dead_code)]
#[derive(Task, Debug)]
struct Triage {
    #[noul("Is this urgent?", yes = "Customer is blocked", no = "Can wait")]
    urgent: Noul,
    #[choice("Which team owns it?")]
    team: Choice<Team>,
    #[score("How severe?", levels("cosmetic", "degraded", "blocked"))]
    severity: Score,
    #[spans("Extract entities", person = "A person's name", threshold = 0.4)]
    entities: Spans,
}

#[test]
fn derive_builds_jev_questions() {
    let q = Triage::questions();
    assert_eq!(Triage::name(), "triage");
    assert_eq!(q["urgent"]["criteria"]["true"], "Customer is blocked");
    assert_eq!(q["team"]["criteria"]["logistics"], "Parcels and delivery");
    assert_eq!(q["severity"]["criteria"][2], "blocked");
    assert_eq!(q["entities"]["criteria"]["person"], "A person's name");
    for (k, v) in &q {
        hunch_core::Question::parse(k, v).unwrap();
    }
}

#[test]
fn derive_parses_answers() {
    let answers = hunch_core::serde_json::json!({
        "urgent": {"type": "noul", "noul": 0.9},
        "team": {"type": "choice", "choice": "logistics", "probabilities": {"payments": 0.1, "logistics": 0.9}, "confidence": 0.82},
        "severity": {"type": "score", "score": 1.2, "probabilities": {"0": 0.1, "1": 0.6, "2": 0.3}, "confidence": 0.46},
        "entities": {"type": "spans", "spans": [{"label": "person", "text": "Ana", "start": 0, "end": 3, "probability": 0.9}]}
    });
    let t = Triage::from_answers(answers.as_object().unwrap()).unwrap();
    assert!(t.urgent.is_yes());
    assert_eq!(t.team.choice, Team::Shipping);
    assert_eq!(t.severity.probabilities.len(), 3);
    assert_eq!(t.entities[0].text, "Ana");
}
