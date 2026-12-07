//! Typed questions as one Needle tool call.
//!
//! A set of questions becomes a single tool, `answer`, whose arguments hold one value per
//! question, in question order:
//!
//! | question | argument |
//! |---|---|
//! | `noul` | `boolean` |
//! | `choice` | string enum of option names |
//! | `score` | string enum of the levels (or of `"0".."n-1"` when levels are long) |
//! | `spans` | array of `{"label": enum, "text": string quoted from the input}` |
//!
//! Decoding is constrained to that shape, and every closed choice is scored, so the
//! probabilities in Jev answers are the model's own (see `hunch_needle::generate`).

use crate::api::{confidence, r4d, render_state, Answer, Kind, Question, RenderedState, Span};
use crate::util::char_to_utf16;
use hunch_needle::generate::{Completion, Decision};
use hunch_needle::grammar::{Prop, ToolSpec, Ty, MAX_ITEMS};
use serde_json::{json, Map, Value};
use std::rc::Rc;

pub const TOOL_NAME: &str = "answer";
const TOOL_DESCRIPTION: &str = "Answer every question about the input.";
const MAX_LEVEL_CHARS: usize = 48;

/// The values a score question is answered with: the level texts when short, else indices.
pub fn score_values(levels: &[String]) -> Vec<String> {
    let short = levels.iter().all(|l| !l.trim().is_empty() && l.chars().count() <= MAX_LEVEL_CHARS);
    let unique = levels.iter().collect::<std::collections::HashSet<_>>().len() == levels.len();
    if short && unique {
        levels.to_vec()
    } else {
        (0..levels.len()).map(|i| i.to_string()).collect()
    }
}

fn describe(q: &Question) -> String {
    let ins = q.instructions.trim();
    let mut d = if ins.is_empty() { q.name.replace(['_', '-'], " ") } else { ins.to_string() };
    let lines: Vec<String> = match &q.kind {
        Kind::Noul { t, f } => [("true", t), ("false", f)]
            .iter()
            .filter_map(|(k, v)| v.as_ref().filter(|s| !s.trim().is_empty()).map(|s| format!("{k}: {}", s.trim())))
            .collect(),
        Kind::Choice { options } => options
            .iter()
            .filter(|(_, desc)| !desc.trim().is_empty())
            .map(|(n, desc)| format!("{n}: {}", desc.trim()))
            .collect(),
        Kind::Score { levels } => {
            let values = score_values(levels);
            if values == *levels {
                vec![format!("From lowest to highest: {}", levels.join(", "))]
            } else {
                levels.iter().enumerate().map(|(i, l)| format!("{i}: {l}")).collect()
            }
        }
        Kind::Spans { labels, .. } => {
            let mut v = vec!["Quote each one exactly as it appears in the input.".to_string()];
            v.extend(labels.iter().filter(|(_, desc)| !desc.trim().is_empty()).map(|(n, desc)| format!("{n}: {}", desc.trim())));
            v
        }
    };
    if !lines.is_empty() {
        if !d.ends_with(['.', '?', '!']) {
            d.push('.');
        }
        d.push(' ');
        d.push_str(&lines.join(". "));
        if !d.ends_with(['.', '?', '!']) {
            d.push('.');
        }
    }
    d
}

/// JSON-schema property for one question (what the model reads in `<tools>`).
fn property_schema(q: &Question) -> Value {
    let description = describe(q);
    match &q.kind {
        Kind::Noul { .. } => json!({"type": "boolean", "description": description}),
        Kind::Choice { options } => {
            json!({"type": "string", "description": description, "enum": options.iter().map(|o| o.0.clone()).collect::<Vec<_>>()})
        }
        Kind::Score { levels } => json!({"type": "string", "description": description, "enum": score_values(levels)}),
        Kind::Spans { labels, .. } => json!({
            "type": "array",
            "description": description,
            "items": {"type": "object", "properties": {
                "label": {"type": "string", "enum": labels.iter().map(|l| l.0.clone()).collect::<Vec<_>>()},
                "text": {"type": "string"}
            }, "required": ["label", "text"]}
        }),
    }
}

/// The tool the model is shown.
pub fn tool(questions: &[Question]) -> Value {
    let props: Map<String, Value> = questions.iter().map(|q| (q.name.clone(), property_schema(q))).collect();
    json!({
        "name": TOOL_NAME,
        "description": TOOL_DESCRIPTION,
        "parameters": {"type": "object", "properties": props, "required": questions.iter().map(|q| q.name.clone()).collect::<Vec<_>>()}
    })
}

/// JSON-escaped form of `text` (no quotes): what a grounded string must be a substring of.
pub fn escaped(text: &str) -> Vec<u8> {
    let s = serde_json::to_string(text).unwrap();
    s.as_bytes()[1..s.len() - 1].to_vec()
}

/// The decoding grammar: exactly one call to `answer`, span texts grounded in `source`.
pub fn grammar(questions: &[Question], source: &str) -> Ty {
    let src = Rc::new(escaped(source));
    let props = questions
        .iter()
        .map(|q| {
            let ty = match &q.kind {
                Kind::Spans { labels, .. } => {
                    let label = Ty::Enum(Rc::new(labels.iter().map(|l| serde_json::to_vec(&l.0).unwrap()).collect()));
                    let text = Ty::Grounded { source: src.clone(), max: 256 };
                    Ty::Array {
                        item: Rc::new(Ty::Object(Rc::new(vec![
                            Prop { name: "label".into(), ty: label, required: true },
                            Prop { name: "text".into(), ty: text, required: true },
                        ]))),
                        min: 0,
                        max: MAX_ITEMS,
                    }
                }
                _ => Ty::from_schema(&property_schema(q)),
            };
            Prop { name: q.name.clone(), ty, required: true }
        })
        .collect();
    let spec = ToolSpec { name: TOOL_NAME.into(), args: Ty::Object(Rc::new(props)) };
    Ty::Array { item: Rc::new(Ty::Call(Rc::new(vec![spec]))), min: 1, max: 1 }
}

/// The training target: the arguments object for labeled `answers`, or `None` when a question
/// has no usable label.
pub fn target_arguments(questions: &[Question], answers: &Map<String, Value>, rendered: &RenderedState) -> Option<Value> {
    let mut args = Map::new();
    for q in questions {
        let v = answers.get(&q.name)?;
        let v = &unwrap_answer(v);
        let value = match &q.kind {
            Kind::Noul { .. } => json!(as_prob(v)? >= 0.5),
            Kind::Choice { options } => {
                let s = v.as_str()?;
                options.iter().find(|o| o.0 == s)?;
                json!(s)
            }
            Kind::Score { levels } => {
                let values = score_values(levels);
                let i = match v {
                    Value::Number(n) => (n.as_f64()?.round() as usize).min(levels.len() - 1),
                    Value::String(s) => levels.iter().position(|l| l == s).or_else(|| s.parse().ok().filter(|i| *i < levels.len()))?,
                    _ => return None,
                };
                json!(values[i])
            }
            Kind::Spans { labels, .. } => {
                let mut items: Vec<(usize, Value)> = Vec::new();
                for it in span_items(v) {
                    let label = it.get("label").and_then(Value::as_str)?;
                    labels.iter().find(|l| l.0 == label)?;
                    let (start, text) = locate_label(&it, rendered)?;
                    items.push((start, json!({"label": label, "text": text})));
                }
                items.sort_by_key(|(s, _)| *s);
                Value::Array(items.into_iter().map(|(_, v)| v).collect())
            }
        };
        args.insert(q.name.clone(), value);
    }
    Some(Value::Object(args))
}

fn unwrap_answer(v: &Value) -> Value {
    if let Some(p) = v.get("probabilities").and_then(Value::as_object) {
        // Soft labels (from sampled teachers): train on the most likely option.
        let best = p.iter().max_by(|a, b| a.1.as_f64().unwrap_or(0.0).partial_cmp(&b.1.as_f64().unwrap_or(0.0)).unwrap());
        return match best {
            Some((k, _)) => k.parse::<u64>().map(Value::from).unwrap_or_else(|_| Value::String(k.clone())),
            None => Value::Null,
        };
    }
    if let Some(o) = v.as_object() {
        for key in ["noul", "choice", "score", "spans", "answer", "label", "value"] {
            if let Some(x) = o.get(key) {
                return x.clone();
            }
        }
    }
    v.clone()
}

fn as_prob(v: &Value) -> Option<f64> {
    match v {
        Value::Bool(b) => Some(*b as u8 as f64),
        Value::Number(n) => n.as_f64(),
        Value::String(s) if s == "true" || s == "yes" => Some(1.0),
        Value::String(s) if s == "false" || s == "no" => Some(0.0),
        _ => None,
    }
}

fn span_items(v: &Value) -> Vec<Value> {
    match v {
        Value::Array(a) => a.clone(),
        Value::Object(o) => o.get("spans").and_then(Value::as_array).cloned().unwrap_or_default(),
        _ => vec![],
    }
}

/// A labeled span's position (char index in the rendered text) and text. Labels give either
/// UTF-16 `start`/`end` within the segment at `path` (or the string state), or `text`.
fn locate_label(it: &Value, r: &RenderedState) -> Option<(usize, String)> {
    let path = it.get("path").and_then(Value::as_str);
    let segs: Vec<_> = r.segments.iter().filter(|s| path.is_none() || s.path.as_deref() == path).collect();
    if let (Some(s), Some(e)) = (it.get("start").and_then(Value::as_u64), it.get("end").and_then(Value::as_u64)) {
        let seg = segs.first()?;
        let u = char_to_utf16(&seg.text);
        let cs = u.iter().position(|x| *x as u64 >= s)?;
        let ce = u.iter().position(|x| *x as u64 >= e)?;
        let text: String = seg.text.chars().skip(cs).take(ce - cs).collect();
        return (!text.is_empty()).then_some((seg.start + cs, text));
    }
    let text = it.get("text").and_then(Value::as_str)?;
    for seg in &segs {
        if let Some(b) = seg.text.find(text) {
            return Some((seg.start + seg.text[..b].chars().count(), text.to_string()));
        }
    }
    None
}

/// Find `text` in the rendered state's string segments: `(path, utf16 start, utf16 end)`.
pub fn find_span(text: &str, r: &RenderedState, after: usize) -> Option<(Option<String>, usize, usize, usize)> {
    let mut best = None;
    for seg in &r.segments {
        if let Some(b) = seg.text.find(text) {
            let cs = seg.text[..b].chars().count();
            let abs = seg.start + cs;
            let u = char_to_utf16(&seg.text);
            let ce = cs + text.chars().count();
            let cand = (seg.path.clone(), u[cs], u[ce], abs);
            // Prefer the first occurrence at or after the previous span (labels come in order).
            if abs >= after {
                return Some(cand);
            }
            best.get_or_insert(cand);
        }
    }
    best
}

/// Jev answers from a completion.
pub fn answers(questions: &[Question], c: &Completion, rendered: &RenderedState) -> Map<String, Value> {
    let args = c.value.get(0).and_then(|call| call.get("arguments")).cloned().unwrap_or(json!({}));
    let mut out = Map::new();
    for q in questions {
        let decisions: Vec<&Decision> = c.decisions.iter().filter(|d| d.path.get(1) == Some(&q.name)).collect();
        let v = args.get(&q.name).cloned().unwrap_or(Value::Null);
        let answer = match &q.kind {
            Kind::Noul { .. } => {
                let p = match decisions.first() {
                    Some(d) => prob_of(d, &json!(true)),
                    None => (v == json!(true)) as u8 as f32,
                };
                Answer::Noul { noul: r4d(p) }
            }
            Kind::Choice { options } => {
                let names: Vec<Value> = options.iter().map(|o| json!(o.0)).collect();
                let p = dist(decisions.first().copied(), &names, &v);
                let best = argmax(&p);
                Answer::Choice {
                    choice: options[best].0.clone(),
                    probabilities: options.iter().zip(&p).map(|(o, x)| (o.0.clone(), json!(r4d(*x)))).collect(),
                    confidence: r4d(confidence(&p)),
                }
            }
            Kind::Score { levels } => {
                let values: Vec<Value> = score_values(levels).into_iter().map(Value::String).collect();
                let p = dist(decisions.first().copied(), &values, &v);
                Answer::Score {
                    score: r4d(p.iter().enumerate().map(|(i, x)| i as f32 * x).sum()),
                    legend: levels.iter().enumerate().map(|(i, l)| (i.to_string(), json!(l))).collect(),
                    probabilities: p.iter().enumerate().map(|(i, x)| (i.to_string(), json!(r4d(*x)))).collect(),
                    confidence: r4d(confidence(&p)),
                }
            }
            Kind::Spans { threshold, .. } => {
                let items = v.as_array().cloned().unwrap_or_default();
                let mut spans = Vec::new();
                let mut after = 0;
                for (k, it) in items.iter().enumerate() {
                    let (Some(label), Some(text)) = (it.get("label").and_then(Value::as_str), it.get("text").and_then(Value::as_str)) else {
                        continue;
                    };
                    let p = decisions.get(k).map(|d| prob_of(d, &json!(label))).unwrap_or(1.0);
                    if p < *threshold {
                        continue;
                    }
                    if let Some((path, start, end, abs)) = find_span(text, rendered, after) {
                        after = abs + 1;
                        spans.push(Span { label: label.into(), text: text.into(), start, end, probability: r4d(p), path });
                    }
                }
                Answer::Spans { spans }
            }
        };
        out.insert(q.name.clone(), serde_json::to_value(answer).unwrap());
    }
    out
}

fn prob_of(d: &Decision, option: &Value) -> f32 {
    d.options.iter().position(|o| o == option).map(|i| d.probs[i]).unwrap_or(0.0)
}

/// Probabilities over `options`, from the decision when there was one, else one-hot on `chosen`.
fn dist(d: Option<&Decision>, options: &[Value], chosen: &Value) -> Vec<f32> {
    match d {
        Some(d) => options.iter().map(|o| prob_of(d, o)).collect(),
        None => options.iter().map(|o| (o == chosen) as u8 as f32).collect(),
    }
}

fn argmax(p: &[f32]) -> usize {
    p.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
}

/// Render a state for the prompt.
pub fn render(state: &Value) -> RenderedState {
    render_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hunch_needle::grammar::Matcher;

    fn qs() -> Vec<Question> {
        let raw = json!({
            "urgent": {"type": "noul", "instructions": "Does this need a reply within the hour?", "criteria": {"true": "The customer is blocked", "false": "Can wait"}},
            "team": {"type": "choice", "instructions": "Which team owns it?", "criteria": {"payments": "Charges and refunds", "shipping": "Parcels"}},
            "severity": {"type": "score", "instructions": "How severe?", "criteria": ["cosmetic", "degraded", "blocked"]},
            "people": {"type": "spans", "instructions": "Names", "criteria": {"person": "A person's name"}}
        });
        raw.as_object().unwrap().iter().map(|(k, v)| Question::parse(k, v).unwrap()).collect()
    }

    #[test]
    fn targets_fit_the_grammar() {
        let state = json!({"subject": "Charged twice", "body": "Ana Lima here, my card was charged twice"});
        let r = render(&state);
        let answers = json!({"urgent": true, "team": "payments", "severity": 2,
            "people": [{"label": "person", "path": "body", "start": 0, "end": 9}]});
        let args = target_arguments(&qs(), answers.as_object().unwrap(), &r).unwrap();
        assert_eq!(args, json!({"urgent": true, "team": "payments", "severity": "blocked", "people": [{"label": "person", "text": "Ana Lima "}]}));
        let calls = json!([{"name": TOOL_NAME, "arguments": args}]);
        let mut m = Matcher::new(&grammar(&qs(), &r.text));
        assert!(m.feed_all(serde_json::to_string(&calls).unwrap().as_bytes()) && m.is_complete());
    }

    #[test]
    fn soft_labels_train_on_their_mode() {
        let r = render(&json!("x"));
        let answers = json!({"urgent": 0.8, "team": {"probabilities": {"payments": 0.25, "shipping": 0.75}},
            "severity": {"probabilities": {"0": 0.1, "1": 0.9}}, "people": []});
        let args = target_arguments(&qs(), answers.as_object().unwrap(), &r).unwrap();
        assert_eq!(args, json!({"urgent": true, "team": "shipping", "severity": "degraded", "people": []}));
    }

    #[test]
    fn tool_schema_is_canonical() {
        let t = tool(&qs());
        assert_eq!(t["parameters"]["properties"]["team"]["enum"], json!(["payments", "shipping"]));
        assert!(t["parameters"]["properties"]["urgent"]["description"].as_str().unwrap().contains("true: The customer is blocked"));
    }
}
