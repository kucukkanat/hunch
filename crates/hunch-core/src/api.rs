//! Jev-compatible wire types, plus Hunch's `spans` question type.

use crate::error::{HunchError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// `POST /v1/decisions` request body. Field names match Jev's Decisions API.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DecisionRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default)]
    pub state: Value,
    pub questions: Map<String, Value>,
    /// Hunch extension: fail instead of warning when a question falls back to zero-shot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    /// Hunch extension: pin a trained task by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    /// Jev's image assets. Hunch is text-only: must be empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assets: Option<Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    /// `(true description, false description)`
    Noul {
        t: Option<String>,
        f: Option<String>,
    },
    /// `(option name, description)`
    Choice { options: Vec<(String, String)> },
    /// Ordered level descriptions, index 0 first.
    Score { levels: Vec<String> },
    /// `(label, description)`
    Spans {
        labels: Vec<(String, String)>,
        threshold: f32,
    },
}

impl Kind {
    pub fn type_name(&self) -> &'static str {
        match self {
            Kind::Noul { .. } => "noul",
            Kind::Choice { .. } => "choice",
            Kind::Score { .. } => "score",
            Kind::Spans { .. } => "spans",
        }
    }

    /// Names of the classes a head predicts, in order.
    pub fn class_names(&self) -> Vec<String> {
        match self {
            Kind::Noul { .. } => vec!["true".into(), "false".into()],
            Kind::Choice { options } => options.iter().map(|o| o.0.clone()).collect(),
            Kind::Score { levels } => (0..levels.len()).map(|i| i.to_string()).collect(),
            Kind::Spans { labels, .. } => labels.iter().map(|l| l.0.clone()).collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub name: String,
    pub instructions: String,
    pub kind: Kind,
}

impl Question {
    /// What a trained head must agree on to be reused for this question.
    pub fn signature(&self) -> String {
        format!(
            "{}:{}",
            self.kind.type_name(),
            self.kind.class_names().join("|")
        )
    }

    /// Texts embedded as the zero-shot class prototypes.
    pub fn class_texts(&self) -> Vec<String> {
        let ins = self.instructions.trim();
        match &self.kind {
            Kind::Noul { t, f } => vec![
                t.clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| format!("Yes. {ins}")),
                f.clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| format!("No, not the case. {ins}")),
            ],
            Kind::Choice { options } => options
                .iter()
                .map(|(n, d)| {
                    if d.trim().is_empty() {
                        humanize(n)
                    } else {
                        format!("{}: {}", humanize(n), d)
                    }
                })
                .collect(),
            Kind::Score { levels } => levels.clone(),
            Kind::Spans { labels, .. } => labels
                .iter()
                .map(|(n, d)| {
                    if d.trim().is_empty() {
                        humanize(n)
                    } else {
                        format!("{}: {}", humanize(n), d)
                    }
                })
                .collect(),
        }
    }

    pub fn parse(name: &str, v: &Value) -> Result<Self> {
        let bad = |reason: &str| HunchError::InvalidCriteria {
            question: name.to_string(),
            reason: reason.to_string(),
        };
        let obj = v
            .as_object()
            .ok_or_else(|| bad("question must be an object"))?;
        let ty = obj
            .get("type")
            .and_then(|t| t.as_str())
            .ok_or_else(|| bad("missing `type`"))?;
        let instructions = obj
            .get("instructions")
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string();
        let criteria = obj.get("criteria");
        let kind = match ty {
            "noul" => {
                let (mut t, mut f) = (None, None);
                if let Some(c) = criteria.filter(|c| !c.is_null()) {
                    let c = c.as_object().ok_or_else(|| {
                        bad("noul criteria must be {\"true\": ..., \"false\": ...}")
                    })?;
                    t = c.get("true").and_then(|x| x.as_str()).map(String::from);
                    f = c.get("false").and_then(|x| x.as_str()).map(String::from);
                }
                Kind::Noul { t, f }
            }
            "choice" => {
                let c = criteria
                    .and_then(|c| c.as_object())
                    .ok_or_else(|| bad("choice criteria must be an object of options"))?;
                if c.len() < 2 {
                    return Err(bad("choice needs at least two options"));
                }
                Kind::Choice {
                    options: c
                        .iter()
                        .map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string()))
                        .collect(),
                }
            }
            "score" => {
                let c = criteria
                    .and_then(|c| c.as_array())
                    .ok_or_else(|| bad("score criteria must be an ordered array"))?;
                if c.len() < 2 {
                    return Err(bad("score needs at least two levels"));
                }
                Kind::Score {
                    levels: c
                        .iter()
                        .map(|x| x.as_str().unwrap_or("").to_string())
                        .collect(),
                }
            }
            "spans" => {
                let c = criteria
                    .and_then(|c| c.as_object())
                    .ok_or_else(|| bad("spans criteria must be an object of entity labels"))?;
                if c.is_empty() {
                    return Err(bad("spans needs at least one label"));
                }
                let threshold = obj.get("threshold").and_then(|t| t.as_f64()).unwrap_or(0.5) as f32;
                Kind::Spans {
                    labels: c
                        .iter()
                        .map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string()))
                        .collect(),
                    threshold,
                }
            }
            "box" => {
                return Err(HunchError::NotImplemented(
                    "`box` questions need images; Hunch is text-only".into(),
                ))
            }
            other => return Err(bad(&format!("unknown question type `{other}`"))),
        };
        Ok(Self {
            name: name.to_string(),
            instructions,
            kind,
        })
    }
}

fn humanize(s: &str) -> String {
    s.replace(['_', '-'], " ")
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Span {
    pub label: String,
    pub text: String,
    /// UTF-16 offset (JS string index) into the value at `path` (or into `state` if it is a string).
    pub start: usize,
    pub end: usize,
    pub probability: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Answer {
    Noul {
        noul: f64,
    },
    Choice {
        choice: String,
        probabilities: Map<String, Value>,
        confidence: f64,
    },
    Score {
        score: f64,
        legend: Map<String, Value>,
        probabilities: Map<String, Value>,
        confidence: f64,
    },
    Spans {
        spans: Vec<Span>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Warning {
    pub code: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question: Option<String>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct Usage {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub cost: f64,
    /// Hunch extension: where the time went (prefill, model steps, masking), in ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DecisionResponse {
    pub id: String,
    pub model: String,
    pub provider: String,
    pub answers: Map<String, Value>,
    pub usage: Usage,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Warning>,
}

/// Round to 4 decimals for stable, readable JSON.
pub fn r4(x: f32) -> f32 {
    (x * 10000.0).round() / 10000.0
}

/// Concentration of a distribution: probability that two draws agree (sum of p^2).
pub fn confidence(p: &[f32]) -> f32 {
    p.iter().map(|x| x * x).sum()
}

// ---------------------------------------------------------------------------------------------
// State rendering
// ---------------------------------------------------------------------------------------------

/// A leaf string of the state and where it sits in the rendered text (char indices).
#[derive(Debug, Clone)]
pub struct Segment {
    pub path: Option<String>,
    pub start: usize,
    pub end: usize,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct RenderedState {
    pub text: String,
    pub segments: Vec<Segment>,
}

/// Render any JSON state as text. Strings are used as-is; objects become `path: value` lines.
pub fn render_state(state: &Value) -> RenderedState {
    match state {
        Value::String(s) => RenderedState {
            text: s.clone(),
            segments: vec![Segment {
                path: None,
                start: 0,
                end: s.chars().count(),
                text: s.clone(),
            }],
        },
        Value::Null => RenderedState {
            text: String::new(),
            segments: vec![],
        },
        other => {
            let mut text = String::new();
            let mut segments = Vec::new();
            let mut nchars = 0usize;
            walk(other, String::new(), &mut text, &mut nchars, &mut segments);
            RenderedState { text, segments }
        }
    }
}

fn walk(v: &Value, path: String, text: &mut String, nchars: &mut usize, segs: &mut Vec<Segment>) {
    let push = |s: &str, text: &mut String, nchars: &mut usize| {
        text.push_str(s);
        *nchars += s.chars().count();
    };
    match v {
        Value::Object(m) => {
            for (k, child) in m {
                let p = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                walk(child, p, text, nchars, segs);
            }
        }
        Value::Array(a) => {
            for (i, child) in a.iter().enumerate() {
                walk(child, format!("{path}[{i}]"), text, nchars, segs);
            }
        }
        leaf => {
            if !text.is_empty() {
                push("\n", text, nchars);
            }
            let label = if path.is_empty() {
                String::new()
            } else {
                format!("{}: ", humanize_path(&path))
            };
            push(&label, text, nchars);
            let val = match leaf {
                Value::String(s) => s.clone(),
                Value::Null => "null".into(),
                x => x.to_string(),
            };
            let start = *nchars;
            push(&val, text, nchars);
            if matches!(leaf, Value::String(_)) {
                segs.push(Segment {
                    path: Some(path),
                    start,
                    end: *nchars,
                    text: val,
                });
            }
        }
    }
}

fn humanize_path(p: &str) -> String {
    p.replace('_', " ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn renders_objects_with_segments() {
        let r = render_state(
            &json!({"ticket": {"title": "Card declined", "body": "Ana here"}, "n": 3}),
        );
        assert_eq!(
            r.text,
            "ticket.title: Card declined\nticket.body: Ana here\nn: 3"
        );
        assert_eq!(r.segments.len(), 2);
        let s = &r.segments[1];
        let chars: Vec<char> = r.text.chars().collect();
        assert_eq!(chars[s.start..s.end].iter().collect::<String>(), "Ana here");
    }

    #[test]
    fn parses_questions() {
        let q = Question::parse("team", &json!({"type":"choice","instructions":"Which team?","criteria":{"payments":"money","frontend":"ui"}})).unwrap();
        assert_eq!(q.kind.class_names(), vec!["payments", "frontend"]);
        assert!(Question::parse("x", &json!({"type":"choice","criteria":{"a":""}})).is_err());
        let s = Question::parse(
            "e",
            &json!({"type":"spans","criteria":{"person":"names"},"threshold":0.3}),
        )
        .unwrap();
        assert_eq!(
            s.kind,
            Kind::Spans {
                labels: vec![("person".into(), "names".into())],
                threshold: 0.3
            }
        );
    }

    #[test]
    fn answer_json_shape_matches_jev() {
        let a = Answer::Noul { noul: 0.96 };
        assert_eq!(
            serde_json::to_value(&a).unwrap(),
            json!({"type":"noul","noul":0.96})
        );
    }
}

/// Round to 4 decimals as f64 (clean JSON numbers).
pub fn r4d(x: f32) -> f64 {
    ((x as f64) * 10000.0).round() / 10000.0
}
