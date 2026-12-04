//! Evaluation metrics: accuracy, macro-F1, expected calibration error, span P/R/F1.

use serde_json::{json, Value};
use std::collections::HashSet;

fn argmax(p: &[f32]) -> usize {
    p.iter()
        .enumerate()
        .fold(
            (0, f32::MIN),
            |a, (i, x)| if *x > a.1 { (i, *x) } else { a },
        )
        .0
}

/// Expected calibration error with 10 equal-width bins on top-class confidence.
pub fn ece(probs: &[Vec<f32>], gold: &[usize]) -> f32 {
    let bins = 10;
    let mut conf = vec![0f32; bins];
    let mut acc = vec![0f32; bins];
    let mut cnt = vec![0f32; bins];
    for (p, g) in probs.iter().zip(gold) {
        let k = argmax(p);
        let c = p[k];
        let b = ((c * bins as f32) as usize).min(bins - 1);
        conf[b] += c;
        acc[b] += (k == *g) as u8 as f32;
        cnt[b] += 1.0;
    }
    let n: f32 = cnt.iter().sum();
    if n == 0.0 {
        return 0.0;
    }
    (0..bins)
        .filter(|b| cnt[*b] > 0.0)
        .map(|b| (cnt[b] / n) * ((acc[b] - conf[b]) / cnt[b]).abs())
        .sum()
}

/// Metrics for a choice-like question. `targets` are distributions; gold = argmax.
pub fn classification(
    probs: &[Vec<f32>],
    targets: &[Vec<f32>],
    classes: &[String],
    ordinal: bool,
) -> Value {
    let n = probs.len();
    if n == 0 {
        return json!({"n": 0});
    }
    let gold: Vec<usize> = targets.iter().map(|t| argmax(t)).collect();
    let pred: Vec<usize> = probs.iter().map(|p| argmax(p)).collect();
    let correct = gold.iter().zip(&pred).filter(|(g, p)| g == p).count();
    let k = classes.len();
    let mut f1s = Vec::new();
    let mut confusion = vec![vec![0usize; k]; k];
    for (g, p) in gold.iter().zip(&pred) {
        confusion[*g][*p] += 1;
    }
    for c in 0..k {
        let tp = confusion[c][c] as f32;
        let fp: f32 = (0..k)
            .filter(|r| *r != c)
            .map(|r| confusion[r][c] as f32)
            .sum();
        let fn_: f32 = (0..k)
            .filter(|p| *p != c)
            .map(|p| confusion[c][p] as f32)
            .sum();
        if tp + fp + fn_ > 0.0 {
            f1s.push(if tp == 0.0 {
                0.0
            } else {
                2.0 * tp / (2.0 * tp + fp + fn_)
            });
        }
    }
    let macro_f1 = if f1s.is_empty() {
        0.0
    } else {
        f1s.iter().sum::<f32>() / f1s.len() as f32
    };
    let mut m = json!({
        "n": n,
        "accuracy": crate::api::r4d(correct as f32 / n as f32),
        "macro_f1": crate::api::r4d(macro_f1),
        "ece": crate::api::r4d(ece(probs, &gold)),
        "classes": classes,
        "confusion": confusion,
    });
    if ordinal {
        let mae: f32 = probs
            .iter()
            .zip(targets)
            .map(|(p, t)| {
                let e: f32 = p.iter().enumerate().map(|(i, x)| i as f32 * x).sum();
                let g: f32 = t.iter().enumerate().map(|(i, x)| i as f32 * x).sum();
                (e - g).abs()
            })
            .sum::<f32>()
            / n as f32;
        m["mae"] = json!(crate::api::r4d(mae));
    }
    m
}

/// Exact-match span metrics. Each item is `(example, word_i, word_j, label)`.
pub fn spans(
    pred: &[(usize, usize, usize, usize)],
    gold: &[(usize, usize, usize, usize)],
    n: usize,
) -> Value {
    let p: HashSet<_> = pred.iter().collect();
    let g: HashSet<_> = gold.iter().collect();
    let tp = p.intersection(&g).count() as f32;
    let precision = if p.is_empty() {
        0.0
    } else {
        tp / p.len() as f32
    };
    let recall = if g.is_empty() {
        0.0
    } else {
        tp / g.len() as f32
    };
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };
    json!({
        "n": n,
        "precision": crate::api::r4d(precision),
        "recall": crate::api::r4d(recall),
        "f1": crate::api::r4d(f1),
        "gold": g.len(),
        "predicted": p.len(),
    })
}
