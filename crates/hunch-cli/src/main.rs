//! `hunch` — convert, train, evaluate, distill and serve tiny decision models. Offline by default.

mod serve;
mod teacher;

use clap::{Parser, Subcommand};
use hunch_core::convert::{convert_hf_bert, ConvertOptions, HfSource};
use hunch_core::train::{evaluate, pretrain_span_head, train_task, Progress};
use hunch_core::{bundle::ZeroShotConfig, DecisionRequest, Example, Model, Quant, TrainOptions};
use serde_json::{json, Map, Value};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "hunch",
    version,
    about = "Tiny models for typed decisions and entity extraction"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Convert a Hugging Face BERT checkpoint directory into a .hunch bundle
    Convert {
        /// Directory with model.safetensors, config.json and vocab.txt
        #[arg(long)]
        hf: PathBuf,
        #[arg(long, default_value = "cls")]
        pooling: String,
        #[arg(long)]
        name: String,
        #[arg(long)]
        tier: String,
        #[arg(long, default_value = "int8")]
        quant: String,
        #[arg(long, default_value = "")]
        source: String,
        #[arg(long, default_value = "")]
        license: String,
        #[arg(long, default_value_t = 512)]
        max_len: usize,
        /// Attach generic heads (span head + zero-shot calibration) exported with `hunch heads`
        #[arg(long)]
        heads: Option<PathBuf>,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Print model metadata
    Inspect { model: PathBuf },
    /// Answer a Jev-compatible request (file or `-` for stdin)
    Decide {
        model: PathBuf,
        #[arg(default_value = "-")]
        request: String,
    },
    /// Train a task's question heads on labeled JSONL examples
    Train {
        model: PathBuf,
        /// task.json with `questions` (Jev format)
        #[arg(long)]
        task: PathBuf,
        /// JSONL rows of {"state": ..., "answers": {...}}
        #[arg(long)]
        data: PathBuf,
        /// Task name stored in the bundle (defaults to task.json `name`)
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value_t = 30)]
        epochs: usize,
        #[arg(long, default_value_t = 5e-3)]
        lr: f64,
        #[arg(long, default_value_t = 0.2)]
        validation: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Evaluate questions on labeled JSONL examples
    Eval {
        model: PathBuf,
        #[arg(long)]
        task: PathBuf,
        #[arg(long)]
        data: PathBuf,
        /// Ignore trained heads
        #[arg(long)]
        zero_shot: bool,
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Label unlabeled states with an LLM teacher (OpenAI- or Anthropic-compatible)
    Distill {
        #[arg(long)]
        task: PathBuf,
        /// JSONL of states (either raw JSON states or {"state": ...})
        #[arg(long)]
        unlabeled: PathBuf,
        /// openai | anthropic
        #[arg(long, default_value = "openai")]
        teacher: String,
        #[arg(long, default_value = "http://localhost:11434/v1")]
        base_url: String,
        #[arg(long)]
        model: String,
        /// API key (or set HUNCH_TEACHER_API_KEY)
        #[arg(long)]
        api_key: Option<String>,
        /// Samples per state; >1 gives soft labels
        #[arg(long, default_value_t = 1)]
        samples: usize,
        /// Required for any non-localhost base URL
        #[arg(long)]
        allow_network: bool,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Pre-train the generic span head (zero-shot extraction) from NER JSONL
    PretrainSpans {
        model: PathBuf,
        #[arg(long)]
        data: PathBuf,
        #[arg(long, default_value_t = 256)]
        hidden: usize,
        #[arg(long, default_value_t = 8)]
        max_width: usize,
        #[arg(long, default_value_t = 8)]
        epochs: usize,
        #[arg(long, default_value_t = 2e-3)]
        lr: f64,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Fit zero-shot logit scales on labeled JSONL from any tasks (noul/choice/score)
    Calibrate {
        model: PathBuf,
        /// Pairs of task.json:data.jsonl
        #[arg(long, num_args = 1..)]
        sets: Vec<String>,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Export generic heads (span head + zero-shot calibration) to a small file
    Heads {
        model: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Serve the model on localhost: Jev, OpenAI and Anthropic compatible routes
    Serve {
        model: PathBuf,
        #[arg(long, default_value_t = 8787)]
        port: u16,
    },
}

fn die(e: impl std::fmt::Display) -> ! {
    eprintln!("error: {e}");
    std::process::exit(1)
}

/// Accepts a path or a model name (`hunch-small` -> `$HUNCH_HOME/hunch-small.hunch`).
pub fn load_model(p: &Path) -> Model {
    Model::load(&p.to_string_lossy()).unwrap_or_else(|e| die(e))
}

pub fn read_task(p: &Path) -> (String, Map<String, Value>) {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap_or_else(|e| die(e)))
        .unwrap_or_else(|e| die(e));
    let name = v
        .get("name")
        .and_then(|n| n.as_str())
        .unwrap_or("task")
        .to_string();
    let q = v
        .get("questions")
        .and_then(|q| q.as_object())
        .cloned()
        .unwrap_or_else(|| die("task.json needs `questions`"));
    (name, q)
}

pub fn read_jsonl(p: &Path) -> Vec<Value> {
    std::fs::read_to_string(p)
        .unwrap_or_else(|e| die(e))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| die(e)))
        .collect()
}

fn read_examples(p: &Path) -> Vec<Example> {
    read_jsonl(p)
        .into_iter()
        .map(|v| serde_json::from_value(v).unwrap_or_else(|e| die(e)))
        .collect()
}

fn print_metrics(title: &str, m: &Map<String, Value>) {
    eprintln!("{title}");
    for (q, v) in m {
        let keys = [
            "accuracy",
            "macro_f1",
            "ece",
            "mae",
            "precision",
            "recall",
            "f1",
            "n",
        ];
        let parts: Vec<String> = keys
            .iter()
            .filter_map(|k| v.get(*k).map(|x| format!("{k}={x}")))
            .collect();
        eprintln!("  {q:<20} {}", parts.join("  "));
    }
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Convert {
            hf,
            pooling,
            name,
            tier,
            quant,
            source,
            license,
            max_len,
            heads,
            out,
        } => {
            let st = std::fs::read(hf.join("model.safetensors")).unwrap_or_else(|e| die(e));
            let cfg = std::fs::read_to_string(hf.join("config.json")).unwrap_or_else(|e| die(e));
            let vocab = std::fs::read_to_string(hf.join("vocab.txt")).unwrap_or_else(|e| die(e));
            let src = HfSource {
                safetensors: &st,
                config_json: &cfg,
                vocab: &vocab,
                pooling: &pooling,
                lowercase: true,
            };
            let opts = ConvertOptions {
                name,
                tier,
                source,
                source_license: license,
                max_len,
                zero_shot: ZeroShotConfig::default(),
            };
            let bundle = convert_hf_bert(&src, &opts).unwrap_or_else(|e| die(e));
            let q: Quant = quant.parse().unwrap_or_else(|e| die(e));
            let mut bytes = bundle.to_bytes(q).unwrap_or_else(|e| die(e));
            if let Some(h) = heads {
                let mut m = Model::from_bytes(&bytes).unwrap_or_else(|e| die(e));
                m.import_heads(&std::fs::read(&h).unwrap_or_else(|e| die(e)))
                    .unwrap_or_else(|e| die(e));
                bytes = m.to_bytes().unwrap_or_else(|e| die(e));
            }
            std::fs::write(&out, &bytes).unwrap_or_else(|e| die(e));
            eprintln!(
                "wrote {} ({:.1} MB)",
                out.display(),
                bytes.len() as f64 / 1e6
            );
        }
        Cmd::Inspect { model } => {
            let m = load_model(&model);
            let size = std::fs::metadata(hunch_core::model::resolve_model_path(
                &model.to_string_lossy(),
            ))
            .map(|m| m.len())
            .unwrap_or(0);
            let mut info = m.info();
            info["file_bytes"] = json!(size);
            println!("{}", serde_json::to_string_pretty(&info).unwrap());
        }
        Cmd::Decide { model, request } => {
            let m = load_model(&model);
            let body = if request == "-" {
                let mut s = String::new();
                std::io::stdin()
                    .read_to_string(&mut s)
                    .unwrap_or_else(|e| die(e));
                s
            } else {
                std::fs::read_to_string(&request).unwrap_or_else(|e| die(e))
            };
            let req: DecisionRequest = serde_json::from_str(&body).unwrap_or_else(|e| die(e));
            let t = Instant::now();
            let res = m
                .decide(&req)
                .unwrap_or_else(|e| die(format!("[{}] {e}", e.code())));
            for w in &res.warnings {
                eprintln!("warning [{}]: {}", w.code, w.message);
            }
            eprintln!("({:?})", t.elapsed());
            println!("{}", serde_json::to_string_pretty(&res).unwrap());
        }
        Cmd::Train {
            model,
            task,
            data,
            name,
            epochs,
            lr,
            validation,
            seed,
            out,
        } => {
            let mut m = load_model(&model);
            let (tname, questions) = read_task(&task);
            let examples = read_examples(&data);
            let opts = TrainOptions {
                epochs,
                lr,
                validation,
                seed,
                ..Default::default()
            };
            let t = Instant::now();
            let mut last = String::new();
            let mut cb = |p: &Progress| {
                if p.question == "(encoding)" {
                    if p.epoch == p.epochs {
                        eprintln!("  encoded {} examples", p.epochs);
                    }
                    return;
                }
                if p.epoch == p.epochs || p.epoch % 10 == 0 {
                    let line = format!(
                        "  {:<20} epoch {:>3}/{} loss {:.4}",
                        p.question, p.epoch, p.epochs, p.loss
                    );
                    if line != last {
                        eprintln!("{line}");
                        last = line;
                    }
                }
            };
            let report = train_task(
                &mut m,
                name.as_deref().unwrap_or(&tname),
                &questions,
                &examples,
                &opts,
                &mut cb,
            )
            .unwrap_or_else(|e| die(e));
            eprintln!(
                "trained on {} examples, validated on {} ({:?})",
                report.train_examples,
                report.validation_examples,
                t.elapsed()
            );
            print_metrics("zero-shot:", &report.zero_shot);
            print_metrics("trained:", &report.metrics);
            let bytes = m.to_bytes().unwrap_or_else(|e| die(e));
            std::fs::write(&out, &bytes).unwrap_or_else(|e| die(e));
            eprintln!(
                "wrote {} ({:.1} MB)",
                out.display(),
                bytes.len() as f64 / 1e6
            );
        }
        Cmd::Eval {
            model,
            task,
            data,
            zero_shot,
            limit,
        } => {
            let m = load_model(&model);
            let (_, questions) = read_task(&task);
            let mut ex = read_examples(&data);
            if let Some(l) = limit {
                ex.truncate(l);
            }
            let t = Instant::now();
            let r = evaluate(&m, &questions, &ex, zero_shot).unwrap_or_else(|e| die(e));
            print_metrics(&format!("{} examples ({:?}):", ex.len(), t.elapsed()), &r);
            println!("{}", serde_json::to_string_pretty(&r).unwrap());
        }
        Cmd::Distill {
            task,
            unlabeled,
            teacher,
            base_url,
            model,
            api_key,
            samples,
            allow_network,
            out,
        } => {
            let (_, questions) = read_task(&task);
            let api_key = api_key.or_else(|| std::env::var("HUNCH_TEACHER_API_KEY").ok());
            let t = teacher::Teacher::new(&teacher, &base_url, &model, api_key, allow_network)
                .unwrap_or_else(|e| die(e));
            let rows = read_jsonl(&unlabeled);
            let mut lines = Vec::new();
            for (i, r) in rows.iter().enumerate() {
                let state = r.get("state").cloned().unwrap_or_else(|| r.clone());
                match t.label(&questions, &state, samples) {
                    Ok(answers) => lines.push(
                        serde_json::to_string(&json!({"state": state, "answers": answers}))
                            .unwrap(),
                    ),
                    Err(e) => eprintln!("  row {i}: {e}"),
                }
                if (i + 1) % 10 == 0 {
                    eprintln!("  labeled {}/{}", i + 1, rows.len());
                }
            }
            std::fs::write(&out, lines.join("\n") + "\n").unwrap_or_else(|e| die(e));
            eprintln!("wrote {} labeled rows to {}", lines.len(), out.display());
        }
        Cmd::PretrainSpans {
            model,
            data,
            hidden,
            max_width,
            epochs,
            lr,
            limit,
            out,
        } => {
            let mut m = load_model(&model);
            let mut ex = read_examples(&data);
            if let Some(l) = limit {
                ex.truncate(l);
            }
            let opts = TrainOptions {
                epochs,
                lr,
                batch_size: 16,
                validation: 0.1,
                ..Default::default()
            };
            let t = Instant::now();
            let mut cb = |p: &Progress| {
                eprintln!(
                    "  epoch {}/{} loss {:.4} ({:?})",
                    p.epoch,
                    p.epochs,
                    p.loss,
                    t.elapsed()
                )
            };
            let r = pretrain_span_head(&mut m, &ex, hidden, max_width, &opts, &mut cb)
                .unwrap_or_else(|e| die(e));
            eprintln!("validation: {}", r["validation"]);
            let bytes = m.to_bytes().unwrap_or_else(|e| die(e));
            std::fs::write(&out, &bytes).unwrap_or_else(|e| die(e));
            eprintln!("wrote {}", out.display());
        }
        Cmd::Calibrate { model, sets, out } => {
            let mut m = load_model(&model);
            let mut data = Vec::new();
            for s in &sets {
                let (t, d) = s
                    .split_once(':')
                    .unwrap_or_else(|| die("--sets expects task.json:data.jsonl"));
                let (_, q) = read_task(Path::new(t));
                data.push((q, read_examples(Path::new(d))));
            }
            let (scale, noul_scale) = calibrate(&mut m, &data);
            eprintln!("zero-shot scale={scale:.1} noul_scale={noul_scale:.1}");
            let bytes = m.to_bytes().unwrap_or_else(|e| die(e));
            std::fs::write(&out, &bytes).unwrap_or_else(|e| die(e));
        }
        Cmd::Heads { model, out } => {
            let m = load_model(&model);
            let bytes = m.export_heads().unwrap_or_else(|e| die(e));
            std::fs::write(&out, &bytes).unwrap_or_else(|e| die(e));
            eprintln!(
                "wrote {} ({:.1} MB)",
                out.display(),
                bytes.len() as f64 / 1e6
            );
        }
        Cmd::Serve { model, port } => {
            let m = load_model(&model);
            serve::run(m, port);
        }
    }
}

/// Grid-search the zero-shot logit scales to minimize NLL across the given sets.
fn calibrate(m: &mut Model, sets: &[(Map<String, Value>, Vec<Example>)]) -> (f32, f32) {
    use hunch_core::api::{Kind, Question};
    use hunch_core::train::choice_target;
    let mut choice_items = Vec::new();
    let mut noul_items = Vec::new();
    for (qs, ex) in sets {
        let states: Vec<Value> = ex.iter().map(|e| e.state.clone()).collect();
        let feats = m.featurize(&states, false);
        for (name, def) in qs {
            let q = Question::parse(name, def).unwrap_or_else(|e| die(e));
            if matches!(q.kind, Kind::Spans { .. }) {
                continue;
            }
            let protos = m.embed_texts(&q.class_texts());
            for (e, f) in ex.iter().zip(&feats) {
                if let Some(t) = e.answers.get(name).and_then(|v| choice_target(&q, v)) {
                    let sims: Vec<f32> = protos
                        .iter()
                        .map(|p| p.iter().zip(&f.pooled).map(|(a, b)| a * b).sum())
                        .collect();
                    let gold = t
                        .iter()
                        .enumerate()
                        .fold(
                            (0, f32::MIN),
                            |a, (i, x)| if *x > a.1 { (i, *x) } else { a },
                        )
                        .0;
                    if matches!(q.kind, Kind::Noul { .. }) {
                        noul_items.push((sims, gold));
                    } else {
                        choice_items.push((sims, gold));
                    }
                }
            }
        }
    }
    let nll = |items: &Vec<(Vec<f32>, usize)>, s: f32| -> f32 {
        items
            .iter()
            .map(|(sims, g)| {
                let mx = sims.iter().fold(f32::MIN, |a, b| a.max(*b));
                let z: f32 = sims.iter().map(|x| ((x - mx) * s).exp()).sum();
                -((sims[*g] - mx) * s - z.ln())
            })
            .sum::<f32>()
            / items.len().max(1) as f32
    };
    let best = |items: &Vec<(Vec<f32>, usize)>| -> f32 {
        let mut b = (30.0, f32::MAX);
        let mut s = 1.0;
        while s <= 200.0 {
            let l = nll(items, s);
            if l < b.1 {
                b = (s, l);
            }
            s += 1.0;
        }
        b.0
    };
    let scale = if choice_items.is_empty() {
        m.header.zero_shot.scale
    } else {
        best(&choice_items)
    };
    let noul_scale = if noul_items.is_empty() {
        m.header.zero_shot.noul_scale
    } else {
        best(&noul_items)
    };
    m.header.zero_shot.scale = scale;
    m.header.zero_shot.noul_scale = noul_scale;
    (scale, noul_scale)
}
