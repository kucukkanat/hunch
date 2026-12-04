//! Bridge between Jev-style questions and JSON Schema.
//!
//! Used by LLM teachers (the task becomes one structured-output schema) and by the
//! OpenAI/Anthropic-compatible shims in `hunch serve` (a schema becomes questions).

use crate::api::{Kind, Question};
use crate::error::{HunchError, Result};
use serde_json::{json, Map, Value};

/// Compile questions into a strict JSON Schema whose answers are plain values.
pub fn questions_to_schema(questions: &Map<String, Value>) -> Result<Value> {
    let mut props = Map::new();
    let mut required = Vec::new();
    for (name, def) in questions {
        let q = Question::parse(name, def)?;
        let ins = q.instructions.trim();
        let p = match &q.kind {
            Kind::Noul { t, f } => {
                let mut d = ins.to_string();
                if let Some(t) = t {
                    d.push_str(&format!("\ntrue = {t}"));
                }
                if let Some(f) = f {
                    d.push_str(&format!("\nfalse = {f}"));
                }
                json!({"type": "boolean", "description": d})
            }
            Kind::Choice { options } => {
                let mut d = ins.to_string();
                for (k, v) in options {
                    d.push_str(&format!("\n- {k}: {v}"));
                }
                json!({"type": "string", "enum": options.iter().map(|o| o.0.clone()).collect::<Vec<_>>(), "description": d})
            }
            Kind::Score { levels } => {
                let mut d = ins.to_string();
                for (i, l) in levels.iter().enumerate() {
                    d.push_str(&format!("\n{i} = {l}"));
                }
                json!({"type": "integer", "enum": (0..levels.len()).collect::<Vec<_>>(), "description": d})
            }
            Kind::Spans { labels, .. } => {
                let mut d =
                    format!("{ins}\nList every entity as an exact substring of the input. Labels:");
                for (k, v) in labels {
                    d.push_str(&format!("\n- {k}: {v}"));
                }
                json!({
                    "type": "array",
                    "description": d,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["label", "text"],
                        "properties": {
                            "label": {"type": "string", "enum": labels.iter().map(|l| l.0.clone()).collect::<Vec<_>>()},
                            "text": {"type": "string", "description": "Exact substring of the input"}
                        }
                    }
                })
            }
        };
        props.insert(name.clone(), p);
        required.push(name.clone());
    }
    Ok(
        json!({"type": "object", "additionalProperties": false, "required": required, "properties": props}),
    )
}

fn parse_list(desc: &str) -> (String, Vec<(String, String)>) {
    let mut head = Vec::new();
    let mut items = Vec::new();
    for line in desc.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("- ") {
            if let Some((k, v)) = rest.split_once(':') {
                items.push((k.trim().to_string(), v.trim().to_string()));
                continue;
            }
        }
        if let Some((k, v)) = l.split_once(" = ") {
            items.push((k.trim().to_string(), v.trim().to_string()));
            continue;
        }
        if items.is_empty() {
            head.push(l);
        }
    }
    (head.join(" ").trim().to_string(), items)
}

/// Turn a JSON Schema (object with properties) back into questions.
pub fn schema_to_questions(schema: &Value) -> Result<Map<String, Value>> {
    let props = schema
        .get("properties")
        .and_then(|p| p.as_object())
        .ok_or_else(|| HunchError::invalid("schema must be an object with `properties`"))?;
    let mut out = Map::new();
    for (name, p) in props {
        let desc = p.get("description").and_then(|d| d.as_str()).unwrap_or("");
        let (ins, items) = parse_list(desc);
        let ins = if ins.is_empty() {
            name.replace('_', " ")
        } else {
            ins
        };
        let ty = p.get("type").and_then(|t| t.as_str()).unwrap_or("");
        let find = |k: &str| {
            items
                .iter()
                .find(|i| i.0 == k)
                .map(|i| i.1.clone())
                .unwrap_or_default()
        };
        let q = match ty {
            "boolean" => {
                let (t, f) = (find("true"), find("false"));
                let mut q = json!({"type": "noul", "instructions": ins});
                if !t.is_empty() || !f.is_empty() {
                    q["criteria"] = json!({"true": t, "false": f});
                }
                q
            }
            "string" if p.get("enum").is_some() => {
                let opts = p["enum"].as_array().cloned().unwrap_or_default();
                let crit: Map<String, Value> = opts.iter().filter_map(|o| o.as_str()).map(|o| (o.to_string(), json!(find(o)))).collect();
                json!({"type": "choice", "instructions": ins, "criteria": crit})
            }
            "integer" | "number" => {
                let n = p
                    .get("enum")
                    .and_then(|e| e.as_array())
                    .map(|e| e.len())
                    .or_else(|| p.get("maximum").and_then(|m| m.as_u64()).map(|m| m as usize + 1))
                    .unwrap_or(0);
                if n < 2 {
                    return Err(HunchError::invalid(format!("`{name}`: numeric properties need an integer enum or a maximum")));
                }
                let levels: Vec<String> = (0..n).map(|i| {
                    let d = find(&i.to_string());
                    if d.is_empty() { i.to_string() } else { d }
                }).collect();
                json!({"type": "score", "instructions": ins, "criteria": levels})
            }
            "array" => {
                let labels = p.pointer("/items/properties/label/enum").and_then(|e| e.as_array()).cloned().unwrap_or_default();
                if labels.is_empty() {
                    return Err(HunchError::invalid(format!("`{name}`: arrays must be spans with an `items.properties.label.enum`")));
                }
                let crit: Map<String, Value> = labels.iter().filter_map(|o| o.as_str()).map(|o| (o.to_string(), json!(find(o)))).collect();
                json!({"type": "spans", "instructions": ins, "criteria": crit})
            }
            _ => return Err(HunchError::invalid(format!("`{name}`: unsupported schema type `{ty}` (use boolean, string enum, integer enum or span arrays)"))),
        };
        out.insert(name.clone(), q);
    }
    Ok(out)
}

/// Jev answers -> plain values matching [`questions_to_schema`].
pub fn plain_answers(answers: &Map<String, Value>) -> Map<String, Value> {
    answers
        .iter()
        .map(|(k, a)| {
            let v = match a.get("type").and_then(|t| t.as_str()) {
                Some("noul") => json!(a["noul"].as_f64().unwrap_or(0.0) >= 0.5),
                Some("choice") => a["choice"].clone(),
                Some("score") => {
                    let p = a["probabilities"].as_object().cloned().unwrap_or_default();
                    let best = p
                        .iter()
                        .max_by(|x, y| x.1.as_f64().partial_cmp(&y.1.as_f64()).unwrap())
                        .map(|x| x.0.parse::<u64>().unwrap_or(0));
                    json!(best.unwrap_or(0))
                }
                Some("spans") => json!(a["spans"]
                    .as_array()
                    .map(|s| s
                        .iter()
                        .map(|x| json!({"label": x["label"], "text": x["text"]}))
                        .collect::<Vec<_>>())
                    .unwrap_or_default()),
                _ => a.clone(),
            };
            (k.clone(), v)
        })
        .collect()
}

/// Several sampled plain answers (e.g. from an LLM teacher) -> training labels.
/// Choice-like answers become soft distributions; spans keep the majority vote.
pub fn aggregate_samples(
    questions: &Map<String, Value>,
    samples: &[Map<String, Value>],
) -> Result<Map<String, Value>> {
    let mut out = Map::new();
    for (name, def) in questions {
        let q = Question::parse(name, def)?;
        let vals: Vec<&Value> = samples.iter().filter_map(|s| s.get(name)).collect();
        if vals.is_empty() {
            continue;
        }
        let n = vals.len() as f64;
        let label = match &q.kind {
            Kind::Noul { .. } => {
                let yes = vals
                    .iter()
                    .filter(|v| v.as_bool() == Some(true) || v.as_str() == Some("true"))
                    .count() as f64;
                json!(yes / n)
            }
            Kind::Choice { options } => {
                let mut p = Map::new();
                for (o, _) in options {
                    let c = vals.iter().filter(|v| v.as_str() == Some(o)).count() as f64;
                    p.insert(o.clone(), json!(c / n));
                }
                if p.values().all(|x| x.as_f64() == Some(0.0)) {
                    continue;
                }
                json!({"probabilities": p})
            }
            Kind::Score { levels } => {
                let mut p = Map::new();
                for i in 0..levels.len() {
                    let c = vals
                        .iter()
                        .filter(|v| {
                            v.as_u64() == Some(i as u64) || v.as_str() == Some(&i.to_string())
                        })
                        .count() as f64;
                    p.insert(i.to_string(), json!(c / n));
                }
                if p.values().all(|x| x.as_f64() == Some(0.0)) {
                    continue;
                }
                json!({"probabilities": p})
            }
            Kind::Spans { .. } => {
                // keep spans proposed by at least half of the samples
                let mut counts: Vec<(Value, usize)> = Vec::new();
                for v in &vals {
                    for s in v.as_array().cloned().unwrap_or_default() {
                        let key = json!({"label": s["label"], "text": s["text"]});
                        match counts.iter_mut().find(|c| c.0 == key) {
                            Some(c) => c.1 += 1,
                            None => counts.push((key, 1)),
                        }
                    }
                }
                json!(counts
                    .into_iter()
                    .filter(|c| c.1 as f64 >= n / 2.0)
                    .map(|c| c.0)
                    .collect::<Vec<_>>())
            }
        };
        out.insert(name.clone(), label);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_schema() {
        let qs: Map<String, Value> = serde_json::from_value(json!({
            "urgent": {"type":"noul","instructions":"Is it urgent?","criteria":{"true":"blocked","false":"can wait"}},
            "team": {"type":"choice","instructions":"Which team?","criteria":{"payments":"money","shipping":"parcels"}},
            "sev": {"type":"score","instructions":"How bad?","criteria":["low","high"]},
            "ents": {"type":"spans","instructions":"Extract","criteria":{"person":"names"}}
        }))
        .unwrap();
        let s = questions_to_schema(&qs).unwrap();
        let back = schema_to_questions(&s).unwrap();
        for k in ["urgent", "team", "sev", "ents"] {
            let a = Question::parse(k, &qs[k]).unwrap();
            let b = Question::parse(k, &back[k]).unwrap();
            assert_eq!(a.signature(), b.signature(), "{k}");
        }
        assert_eq!(back["team"]["criteria"]["payments"], "money");
        assert_eq!(back["urgent"]["criteria"]["false"], "can wait");
    }

    #[test]
    fn aggregates_soft_labels() {
        let qs: Map<String, Value> = serde_json::from_value(
            json!({"team": {"type":"choice","criteria":{"a":"","b":""}}, "u": {"type":"noul"}}),
        )
        .unwrap();
        let samples: Vec<Map<String, Value>> = vec![
            serde_json::from_value(json!({"team":"a","u":true})).unwrap(),
            serde_json::from_value(json!({"team":"a","u":false})).unwrap(),
            serde_json::from_value(json!({"team":"b","u":true})).unwrap(),
            serde_json::from_value(json!({"team":"a","u":true})).unwrap(),
        ];
        let agg = aggregate_samples(&qs, &samples).unwrap();
        assert_eq!(agg["team"]["probabilities"]["a"], 0.75);
        assert_eq!(agg["u"], 0.75);
    }
}
