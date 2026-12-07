//! `hunch`: run, post-train and serve Needle 3 models.

mod serve;
mod teacher;

use clap::{Parser, Subcommand};
use hunch_core::hunch_needle::bundle::{Bundle, Quant};
use hunch_core::hunch_needle::Checkpoint;
use hunch_core::{DecisionRequest, Example, Model, ToolRequest, TrainOptions};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "hunch",
    version,
    about = "Typed questions, tool calls and embeddings on Needle 3, post-trained on your data",
    long_about = None
)]
struct Cli {
    /// Run on the GPU (WebGPU / Metal / Vulkan through wgpu)
    #[arg(long, global = true)]
    gpu: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

const HF: &str = "https://huggingface.co/Cactus-Compute/needle3/resolve/main";

#[derive(Subcommand)]
enum Cmd {
    /// Download Cactus Compute's Needle 3 checkpoint and tokenizer (Apache-2.0) from Hugging Face
    Download {
        /// Directory to download into
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Build a .hunch bundle from the Needle 3 checkpoint
    Import {
        /// Directory with checkpoints/needle3.safetensors and tokenizer/tokenizer.model
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Keep this many layers (2-20); smaller is faster and smaller
        #[arg(long, default_value_t = 20)]
        depth: usize,
        /// f16 | q8 | q4 | cq4 | cq2
        #[arg(long, default_value = "cq4")]
        quant: String,
        #[arg(long)]
        name: Option<String>,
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
        /// Let the model reason before answering
        #[arg(long)]
        think: bool,
    },
    /// Call tools: the model picks zero or more calls that fit the tools' JSON schemas
    Call {
        model: PathBuf,
        /// JSON file with an array of tools ({name, description, parameters})
        #[arg(long)]
        tools: PathBuf,
        query: String,
        #[arg(long)]
        system: Option<String>,
        /// Skip the reasoning line (faster, weaker refusals)
        #[arg(long)]
        no_think: bool,
    },
    /// Print text embeddings as JSON
    Embed { model: PathBuf, texts: Vec<String> },
    /// Post-train a LoRA adapter for a task on labeled JSONL rows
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
        /// Passes over the data (default: enough for --steps optimizer steps)
        #[arg(long)]
        epochs: Option<usize>,
        /// Optimizer steps to aim for when --epochs is not given
        #[arg(long, default_value_t = hunch_core::train::DEFAULT_STEPS)]
        steps: usize,
        #[arg(long, default_value_t = 2e-3)]
        lr: f64,
        #[arg(long, default_value_t = 8)]
        batch: usize,
        #[arg(long, default_value_t = 0.2)]
        validation: f32,
        #[arg(long, default_value_t = 16)]
        rank: usize,
        /// Train (and serve) at this depth
        #[arg(long)]
        depth: Option<usize>,
        /// Use at most this many rows
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        skip_baseline: bool,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Evaluate a task's questions on labeled JSONL rows
    Eval {
        model: PathBuf,
        #[arg(long)]
        task: PathBuf,
        #[arg(long)]
        data: PathBuf,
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
    /// Generate labeled training rows for a task with an LLM teacher: invent inputs, then label them
    Generate {
        /// task.json (its `description` steers the inputs)
        #[arg(long)]
        task: PathBuf,
        /// How many rows to write
        #[arg(long, default_value_t = 200)]
        count: usize,
        /// Inputs requested per call
        #[arg(long, default_value_t = 20)]
        batch: usize,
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
        /// Required for any non-localhost base URL
        #[arg(long)]
        allow_network: bool,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Serve on localhost: Jev decisions, tool calls, embeddings, OpenAI and Anthropic routes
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

fn device(gpu: bool) -> burn::prelude::Device {
    if gpu {
        #[cfg(feature = "wgpu")]
        return burn::prelude::Device::wgpu(Default::default());
        #[cfg(not(feature = "wgpu"))]
        die("this build has no GPU support (build with --features wgpu)");
    }
    burn::prelude::Device::flex()
}

/// Accepts a path or a model name (`needle` -> `$HUNCH_HOME/needle.hunch`).
pub fn load_model(p: &Path, gpu: bool) -> Model {
    let path = hunch_core::model::resolve_model_path(&p.to_string_lossy());
    let bytes = std::fs::read(&path).unwrap_or_else(|e| die(format!("{}: {e}", path.display())));
    Model::from_bytes_on(&bytes, device(gpu)).unwrap_or_else(|e| die(e))
}

pub fn read_task(p: &Path) -> (String, Map<String, Value>) {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap_or_else(|e| die(e))).unwrap_or_else(|e| die(e));
    let name = v.get("name").and_then(|n| n.as_str()).unwrap_or("task").to_string();
    let q = v.get("questions").and_then(|q| q.as_object()).cloned().unwrap_or_else(|| die("task.json needs `questions`"));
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

fn read_examples(p: &Path, limit: Option<usize>) -> Vec<Example> {
    let mut v: Vec<Example> = read_jsonl(p).into_iter().map(|v| serde_json::from_value(v).unwrap_or_else(|e| die(e))).collect();
    if let Some(l) = limit {
        v.truncate(l);
    }
    v
}

fn print_metrics(title: &str, m: &Map<String, Value>) {
    eprintln!("{title}");
    for (q, v) in m {
        let keys = ["accuracy", "macro_f1", "ece", "mae", "precision", "recall", "f1", "n"];
        let parts: Vec<String> = keys.iter().filter_map(|k| v.get(*k).map(|x| format!("{k}={x}"))).collect();
        eprintln!("  {q:<20} {}", parts.join("  "));
    }
}

fn default_dir() -> PathBuf {
    let home = std::env::var("HUNCH_HOME").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).unwrap_or_else(|_| ".".into())).join(".cache/hunch")
    });
    home.join("needle3")
}

fn download(dir: &Path) {
    for f in ["checkpoints/needle3.safetensors", "tokenizer/tokenizer.model", "config.json", "LICENSE"] {
        let dest = dir.join(f);
        if dest.exists() {
            eprintln!("  have     {}", dest.display());
            continue;
        }
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap_or_else(|e| die(e));
        eprintln!("  fetch    {f}");
        let mut resp = ureq::get(&format!("{HF}/{f}")).call().unwrap_or_else(|e| die(format!("{f}: {e}")));
        let mut reader = resp.body_mut().with_config().limit(1 << 31).reader();
        let mut file = std::fs::File::create(&dest).unwrap_or_else(|e| die(e));
        std::io::copy(&mut reader, &mut file).unwrap_or_else(|e| die(e));
    }
    eprintln!("Needle 3 by Cactus Compute, Apache-2.0: {}", dir.join("LICENSE").display());
}

fn main() {
    let cli = Cli::parse();
    let gpu = cli.gpu;
    match cli.cmd {
        Cmd::Download { dir } => download(&dir.unwrap_or_else(default_dir)),
        Cmd::Import { dir, depth, quant, name, out } => {
            let dir = dir.unwrap_or_else(default_dir);
            let ck = Checkpoint::open(&dir.join("checkpoints/needle3.safetensors")).unwrap_or_else(|e| die(format!("{e} (run `hunch download` first)")));
            let tok = std::fs::read(dir.join("tokenizer/tokenizer.model")).unwrap_or_else(|e| die(e));
            let quant: Quant = quant.parse().unwrap_or_else(|e| die(e));
            let mut b = Bundle::from_checkpoint(&ck, tok, depth).unwrap_or_else(|e| die(e));
            let name = name.unwrap_or_else(|| out.file_stem().unwrap().to_string_lossy().into_owned());
            b.meta.insert("name".into(), json!(name));
            b.meta.insert("base".into(), json!({"model": "Cactus-Compute/needle3", "license": "Apache-2.0", "layers": depth}));
            let bytes = b.to_bytes(quant).unwrap_or_else(|e| die(e));
            std::fs::write(&out, &bytes).unwrap_or_else(|e| die(e));
            eprintln!("wrote {} ({:.1} MB, depth {depth}, {quant:?})", out.display(), bytes.len() as f64 / 1e6);
        }
        Cmd::Inspect { model } => println!("{}", serde_json::to_string_pretty(&load_model(&model, gpu).info()).unwrap()),
        Cmd::Decide { model, request, think } => {
            let mut m = load_model(&model, gpu);
            m.decode.think = think;
            let raw = if request == "-" {
                let mut s = String::new();
                std::io::Read::read_to_string(&mut std::io::stdin(), &mut s).unwrap();
                s
            } else {
                std::fs::read_to_string(&request).unwrap_or_else(|e| die(e))
            };
            let req: DecisionRequest = serde_json::from_str(&raw).unwrap_or_else(|e| die(e));
            match m.decide(&req) {
                Ok(r) => println!("{}", serde_json::to_string_pretty(&r).unwrap()),
                Err(e) => die(format!("{}: {e}", e.code())),
            }
        }
        Cmd::Call { model, tools, query, system, no_think } => {
            let m = load_model(&model, gpu);
            let tools: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(&tools).unwrap_or_else(|e| die(e))).unwrap_or_else(|e| die(e));
            let req = ToolRequest { query, tools, system, think: Some(!no_think), ..Default::default() };
            match m.call_tools(&req) {
                Ok(r) => println!("{}", serde_json::to_string_pretty(&r).unwrap()),
                Err(e) => die(format!("{}: {e}", e.code())),
            }
        }
        Cmd::Embed { model, texts } => {
            let m = load_model(&model, gpu);
            let v = m.embed_texts(&texts).unwrap_or_else(|e| die(e));
            println!("{}", serde_json::to_string(&v).unwrap());
        }
        Cmd::Train { model, task, data, name, epochs, steps, lr, batch, validation, rank, depth, limit, seed, skip_baseline, out } => {
            let mut m = load_model(&model, gpu);
            let (tname, questions) = read_task(&task);
            let name = name.unwrap_or(tname);
            let rows = read_examples(&data, limit);
            let opts = TrainOptions { epochs, steps, lr, batch_size: batch, validation, rank, alpha: 2.0 * rank as f32, depth, seed, skip_baseline, ..Default::default() };
            let train_rows = rows.len() - (rows.len() as f32 * validation).round() as usize;
            eprintln!("training `{name}` on {} rows ({} epochs, depth {})", train_rows, opts.epochs_for(train_rows), depth.unwrap_or(m.depth()));
            let t0 = std::time::Instant::now();
            let report = hunch_core::train::train_task(&mut m, &name, &questions, &rows, &opts, |p| {
                if p.step == 1 || p.step % 10 == 0 || p.step == p.total {
                    eprintln!("  step {:>4}/{}  epoch {}  loss {:.4}  ({:.0}s)", p.step, p.total, p.epoch + 1, p.loss, t0.elapsed().as_secs_f64());
                }
                true
            })
            .unwrap_or_else(|e| die(e));
            if !report.zero_shot.is_empty() {
                print_metrics("zero-shot (validation):", &report.zero_shot);
            }
            print_metrics("trained (validation):", &report.metrics);
            let bytes = m.to_bytes().unwrap_or_else(|e| die(e));
            std::fs::write(&out, &bytes).unwrap_or_else(|e| die(e));
            eprintln!("wrote {} ({:.1} MB) in {:.0}s", out.display(), bytes.len() as f64 / 1e6, report.seconds);
        }
        Cmd::Eval { model, task, data, limit } => {
            let m = load_model(&model, gpu);
            let (_, questions) = read_task(&task);
            let rows = read_examples(&data, limit);
            let metrics = hunch_core::train::evaluate(&m, &questions, &rows).unwrap_or_else(|e| die(e));
            print_metrics(&format!("{} rows:", rows.len()), &metrics);
            println!("{}", serde_json::to_string_pretty(&metrics).unwrap());
        }
        Cmd::Distill { task, unlabeled, teacher, base_url, model, api_key, samples, allow_network, out } => {
            let (_, questions) = read_task(&task);
            let api_key = api_key.or_else(|| std::env::var("HUNCH_TEACHER_API_KEY").ok());
            let t = teacher::Teacher::new(&teacher, &base_url, &model, api_key, allow_network).unwrap_or_else(|e| die(e));
            let rows = read_jsonl(&unlabeled);
            let mut lines = Vec::new();
            for (i, r) in rows.iter().enumerate() {
                let state = r.get("state").cloned().unwrap_or_else(|| r.clone());
                match t.label(&questions, &state, samples) {
                    Ok(answers) => lines.push(serde_json::to_string(&json!({"state": state, "answers": answers})).unwrap()),
                    Err(e) => eprintln!("  row {i}: {e}"),
                }
                if (i + 1) % 10 == 0 {
                    eprintln!("  labeled {}/{}", i + 1, rows.len());
                }
            }
            std::fs::write(&out, lines.join("\n") + "\n").unwrap_or_else(|e| die(e));
            eprintln!("wrote {} labeled rows to {}", lines.len(), out.display());
        }
        Cmd::Generate { task, count, batch, teacher, base_url, model, api_key, allow_network, out } => {
            let raw: Value = serde_json::from_str(&std::fs::read_to_string(&task).unwrap_or_else(|e| die(e))).unwrap_or_else(|e| die(e));
            let (_, questions) = read_task(&task);
            let description = raw.get("description").and_then(Value::as_str).unwrap_or("Answer the questions about each input.").to_string();
            let api_key = api_key.or_else(|| std::env::var("HUNCH_TEACHER_API_KEY").ok());
            let t = teacher::Teacher::new(&teacher, &base_url, &model, api_key, allow_network).unwrap_or_else(|e| die(e));
            let mut inputs: Vec<String> = Vec::new();
            let mut tries = 0;
            while inputs.len() < count && tries < count.div_ceil(batch.max(1)) * 3 {
                tries += 1;
                match t.invent(&questions, &description, batch.min(count - inputs.len()), &inputs) {
                    Ok(v) => {
                        for s in v {
                            if !s.trim().is_empty() && !inputs.contains(&s) {
                                inputs.push(s);
                            }
                        }
                        eprintln!("  invented {}/{count}", inputs.len().min(count));
                    }
                    Err(e) => eprintln!("  batch {tries}: {e}"),
                }
            }
            inputs.truncate(count);
            let mut lines = Vec::new();
            for (i, state) in inputs.iter().enumerate() {
                let state = Value::String(state.clone());
                match t.label(&questions, &state, 1) {
                    Ok(answers) => lines.push(serde_json::to_string(&json!({"state": state, "answers": answers})).unwrap()),
                    Err(e) => eprintln!("  row {i}: {e}"),
                }
                if (i + 1) % 20 == 0 {
                    eprintln!("  labeled {}/{}", i + 1, inputs.len());
                }
            }
            std::fs::write(&out, lines.join("\n") + "\n").unwrap_or_else(|e| die(e));
            eprintln!("wrote {} rows to {}", lines.len(), out.display());
        }
        Cmd::Serve { model, port } => serve::run(load_model(&model, gpu), port),
    }
}
