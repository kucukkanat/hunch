//! Typed tasks for Rust. Use with `#[derive(hunch_core::Task)]` / `#[derive(hunch_core::Choice)]`
//! (enable the `derive` feature).

#[cfg(not(target_arch = "wasm32"))]
use crate::api::DecisionRequest;
use crate::api::{Span, Warning};
use crate::error::{HunchError, Result};
use crate::model::Model;
use serde_json::{Map, Value};

/// An enum whose variants are the options of a choice question.
pub trait ChoiceEnum: Sized {
    fn options() -> Vec<(&'static str, &'static str)>;
    fn from_name(name: &str) -> Option<Self>;
    fn name(&self) -> &'static str;
}

/// A struct of typed answers (derive it with `#[derive(Task)]`).
pub trait TypedTask: Sized {
    fn name() -> &'static str;
    fn questions() -> Map<String, Value>;
    fn from_answers(answers: &Map<String, Value>) -> Result<Self>;
}

/// Converts one Jev answer into a typed field.
pub trait FromAnswer: Sized {
    fn from_answer(v: &Value) -> Result<Self>;
    /// Options for choice fields (empty otherwise).
    fn options() -> Vec<(&'static str, &'static str)> {
        vec![]
    }
}

fn f(v: &Value, k: &str) -> f32 {
    v.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32
}

/// Yes/no answer: probability of `true`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Noul {
    pub p: f32,
}

impl Noul {
    pub fn is_yes(&self) -> bool {
        self.p >= 0.5
    }
}

impl FromAnswer for Noul {
    fn from_answer(v: &Value) -> Result<Self> {
        Ok(Self { p: f(v, "noul") })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Choice<E> {
    pub choice: E,
    pub probabilities: Vec<(E, f32)>,
    pub confidence: f32,
}

impl<E: ChoiceEnum> FromAnswer for Choice<E> {
    fn from_answer(v: &Value) -> Result<Self> {
        let name = v.get("choice").and_then(|c| c.as_str()).unwrap_or("");
        let choice = E::from_name(name)
            .ok_or_else(|| HunchError::invalid(format!("unknown option `{name}`")))?;
        let probabilities = v
            .get("probabilities")
            .and_then(|p| p.as_object())
            .map(|p| {
                p.iter()
                    .filter_map(|(k, x)| Some((E::from_name(k)?, x.as_f64()? as f32)))
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self {
            choice,
            probabilities,
            confidence: f(v, "confidence"),
        })
    }
    fn options() -> Vec<(&'static str, &'static str)> {
        E::options()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Score {
    /// Probability-weighted position, 0 = first level.
    pub score: f32,
    pub probabilities: Vec<f32>,
    pub confidence: f32,
}

impl FromAnswer for Score {
    fn from_answer(v: &Value) -> Result<Self> {
        let p = v
            .get("probabilities")
            .and_then(|p| p.as_object())
            .cloned()
            .unwrap_or_default();
        let mut probs: Vec<(usize, f32)> = p
            .iter()
            .filter_map(|(k, x)| Some((k.parse().ok()?, x.as_f64()? as f32)))
            .collect();
        probs.sort_by_key(|x| x.0);
        Ok(Self {
            score: f(v, "score"),
            probabilities: probs.into_iter().map(|x| x.1).collect(),
            confidence: f(v, "confidence"),
        })
    }
}

/// Extracted spans.
pub type Spans = Vec<Span>;

impl FromAnswer for Vec<Span> {
    fn from_answer(v: &Value) -> Result<Self> {
        Ok(serde_json::from_value(
            v.get("spans").cloned().unwrap_or(Value::Array(vec![])),
        )?)
    }
}

/// Typed answers plus warnings.
#[derive(Debug, Clone)]
pub struct Answers<T> {
    pub answers: T,
    pub warnings: Vec<Warning>,
}

impl Model {
    /// Ask a typed task.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn ask<T: TypedTask>(&self, state: &Value) -> Result<Answers<T>> {
        let req = DecisionRequest {
            state: state.clone(),
            questions: T::questions(),
            ..Default::default()
        };
        let res = self.decide(&req)?;
        Ok(Answers {
            answers: T::from_answers(&res.answers)?,
            warnings: res.warnings,
        })
    }
}
