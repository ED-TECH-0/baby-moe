//! Architecture ablations (correction #10).
//!
//! Trains four short-budget variants on the same stage mix and reports dev
//! cross-entropy, dev exact-match, parameter count and throughput:
//!
//! 1. `1-loop MoE`        - 3 shared blocks, applied once
//! 2. `4-loop MoE`        - 3 shared blocks, applied four times (the default)
//! 3. `4-loop dense`      - 3 shared blocks x 4 loops, dense SwiGLU FFN
//! 4. `12-layer unshared` - 12 independent blocks, no weight sharing
//!
//! The numbers are only comparable to each other (same data, seed, budget and
//! batch size), not to a full training run.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::Device;
use serde::Serialize;

use crate::config::Config;
use crate::data::{load_stage, StageMixer};
use crate::evaluate::exact_match;
use crate::loss::forward_loss;
use crate::model::Model;
use crate::optim::{cosine_lr, AdamCfg, AdamW};
use crate::rng::Rng;
use crate::train::eval_samples;

/// CLI options for `ablate`.
#[derive(Debug, Clone)]
pub struct AblateArgs {
    /// Optimizer steps per variant.
    pub steps: usize,
    /// Batch size per step (a single forward/backward).
    pub batch_size: usize,
    /// Dev prompts used for exact-match (0 disables it).
    pub eval_n: usize,
    pub data_dir: PathBuf,
    /// Markdown report path.
    pub out: PathBuf,
    pub seed: u64,
}

#[derive(Debug, Clone, Copy)]
struct Spec {
    name: &'static str,
    blocks: usize,
    loops: usize,
    dense: bool,
}

const SPECS: [Spec; 4] = [
    Spec {
        name: "1-loop MoE",
        blocks: 3,
        loops: 1,
        dense: false,
    },
    Spec {
        name: "4-loop MoE",
        blocks: 3,
        loops: 4,
        dense: false,
    },
    Spec {
        name: "4-loop dense",
        blocks: 3,
        loops: 4,
        dense: true,
    },
    Spec {
        name: "12-layer unshared",
        blocks: 12,
        loops: 1,
        dense: false,
    },
];

#[derive(Debug, Serialize)]
struct Row {
    name: String,
    blocks: usize,
    loops: usize,
    dense: bool,
    effective_depth: usize,
    stored_params: usize,
    effective_params: usize,
    train_ce: f64,
    dev_ce: f64,
    dev_exact: Option<f64>,
    tokens_per_sec: f64,
    expert_load: Vec<f32>,
}

fn spec_config(spec: Spec) -> Config {
    Config {
        n_shared_blocks: spec.blocks,
        n_loops: spec.loops,
        dense_ffn: spec.dense,
        // Smaller context keeps the 12-layer ablation inside 8 GB.
        ctx: 256,
        ..Config::default()
    }
}

fn train_one(
    spec: Spec,
    args: &AblateArgs,
    mixer: &StageMixer,
    dev_set: &[crate::data::Sample],
    dev: &Device,
) -> Result<Row> {
    let cfg = spec_config(spec);
    cfg.validate().map_err(anyhow::Error::msg)?;
    let model = Model::new(cfg.clone(), dev)?;
    let named = model.named_vars()?;
    let adam = AdamCfg {
        lr: 3e-4,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.1,
        max_grad_norm: 1.0,
    };
    let mut optim = AdamW::new(&named, adam, dev)?;
    let mut rng = Rng::new(args.seed);
    let batch_size = args.batch_size.max(1);
    let total_steps = args.steps.max(1) as u64;
    let phase_t = crate::data::padded_len(&mixer.longest_refs(1), cfg.ctx);

    tracing::info!(
        "[{}] stored={} effective depth={}",
        spec.name,
        model.stored_params(),
        cfg.effective_recurrent_depth()
    );

    let mut ce_w = 0.0f64;
    let mut tok = 0usize;
    let mut load_acc = vec![0f32; cfg.n_experts.max(1)];
    let t0 = Instant::now();
    for step in 0..args.steps.max(1) {
        let lr = cosine_lr(step as u64, total_steps, 10, 3e-4, 3e-5);
        optim.set_lr(lr);
        let refs = mixer.sample_refs(batch_size, &mut rng);
        if refs.is_empty() {
            continue;
        }
        let batch = crate::data::build_batch_fixed(&refs, phase_t, dev)?;
        let terms = forward_loss(&model, &batch, &cfg, true, 1.0, &mut rng)?;
        ce_w += terms.ce as f64 * terms.supervised as f64;
        tok += terms.supervised;
        for (i, v) in terms.load.iter().enumerate() {
            if let Some(slot) = load_acc.get_mut(i) {
                *slot += *v;
            }
        }
        let grads = optim.keep_param_grads(terms.total.backward()?);
        optim.step(&grads)?;
        drop(grads);
        dev.synchronize()?;
        if step % 10 == 0 || step + 1 == args.steps.max(1) {
            tracing::info!(
                "[{}] step {}/{} ce={:.4}",
                spec.name,
                step + 1,
                args.steps.max(1),
                terms.ce
            );
        }
    }
    let elapsed = t0.elapsed().as_secs_f64().max(1e-9);

    let (dev_ce, _aux, load) = eval_samples(&model, dev_set, &cfg, dev, 2, phase_t, &mut rng)?;
    let dev_exact = if args.eval_n > 0 {
        let (correct, total) = exact_match(&model, dev_set, args.eval_n, dev, &mut rng)?;
        Some(correct as f64 / total.max(1) as f64)
    } else {
        None
    };
    let train_ce = ce_w / tok.max(1) as f64;
    let tokens_per_sec = tok as f64 / elapsed;
    let _ = load_acc; // per-step loads are logged, dev load is reported below
    Ok(Row {
        name: spec.name.to_string(),
        blocks: spec.blocks,
        loops: spec.loops,
        dense: spec.dense,
        effective_depth: cfg.effective_recurrent_depth(),
        stored_params: model.stored_params(),
        effective_params: model.effective_params(),
        train_ce,
        dev_ce,
        dev_exact,
        tokens_per_sec,
        expert_load: load,
    })
}

fn write_report(path: &Path, rows: &[Row], args: &AblateArgs) -> Result<()> {
    use std::fmt::Write as _;
    let mut md = String::new();
    writeln!(md, "# Ablation report\n")?;
    writeln!(
        md,
        "Same data mix (40% stage 3 / 30% stage 1 / 30% stage 2), seed {}, \
         {} steps, batch {}, ctx 256.\n",
        args.seed, args.steps, args.batch_size
    )?;
    writeln!(
        md,
        "| variant | blocks x loops | effective depth | stored params | effective params | train CE | dev CE | dev exact | tok/s | expert load |"
    )?;
    writeln!(md, "|---|---|---|---|---|---|---|---|---|---|")?;
    for r in rows {
        let exact = r
            .dev_exact
            .map(|v| format!("{:.1}%", 100.0 * v))
            .unwrap_or_else(|| "-".into());
        let load = if r.dense {
            "dense".to_string()
        } else {
            r.expert_load
                .iter()
                .map(|v| format!("{:.0}%", v * 100.0))
                .collect::<Vec<_>>()
                .join(" / ")
        };
        writeln!(
            md,
            "| {} | {} x {} | {} | {:.1}M | {:.1}M | {:.4} | {:.4} | {} | {:.0} | {} |",
            r.name,
            r.blocks,
            r.loops,
            r.effective_depth,
            r.stored_params as f64 / 1e6,
            r.effective_params as f64 / 1e6,
            r.train_ce,
            r.dev_ce,
            exact,
            r.tokens_per_sec,
            load
        )?;
    }
    writeln!(
        md,
        "\nDense rows report no expert load. The 4-loop MoE row is the \
         architecture used for the main run."
    )?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, md)?;
    Ok(())
}

/// Run all four ablations and write the markdown report.
pub fn run(args: AblateArgs) -> Result<()> {
    let dev = match std::env::var("BABY_MOE_DEVICE").as_deref() {
        Ok("cpu") => Device::Cpu,
        _ => Device::new_cuda(0)
            .context("CUDA device unavailable for ablation mode (set BABY_MOE_DEVICE=cpu only for debugging)")?,
    };
    let cfg = Config::default();
    let mixer = StageMixer::load(
        &args.data_dir,
        &[(3u8, 0.4), (1, 0.3), (2, 0.3)],
        &cfg,
    )
    .context("loading stage mix for ablations")?;
    let dev_set = load_stage(&args.data_dir, 3, &cfg)
        .context("loading stage 3 dev split")?
        .val;
    if dev_set.is_empty() {
        anyhow::bail!("stage-3 dev split is empty");
    }

    let mut rows = Vec::with_capacity(SPECS.len());
    for spec in SPECS {
        rows.push(train_one(spec, &args, &mixer, &dev_set, &dev)?);
        // Release this variant's weights before the next one is built.
        dev.synchronize()?;
    }
    write_report(&args.out, &rows, &args)?;
    for r in &rows {
        tracing::info!(
            "{}: dev_ce={:.4} tok/s={:.0}",
            r.name,
            r.dev_ce,
            r.tokens_per_sec
        );
    }
    println!("wrote {}", args.out.display());
    Ok(())
}
