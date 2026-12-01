//! Training loop: curriculum over stages, gradient accumulation, cosine LR,
//! auto micro-batch sizing, per-epoch validation, checkpoints and sampling.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use candle_core::{backprop::GradStore, Device};
use indicatif::{ProgressBar, ProgressStyle};

use crate::checkpoint::{self, CheckpointMeta, EpochLog};
use crate::config::Config;
use crate::data::{build_batch, load_stage, Sample, StageMixer};
use crate::infer::{generate_text, GenOpts};
use crate::loss::forward_loss;
use crate::model::Model;
use crate::optim::{accumulate_grads, cosine_lr, AdamCfg, AdamW};
use crate::rng::Rng;

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Install a Ctrl-C handler that lets the training loop checkpoint cleanly.
pub fn install_ctrlc() {
    let _ = ctrlc::set_handler(|| {
        INTERRUPTED.store(true, Ordering::SeqCst);
    });
}

/// CLI options for `train`.
#[derive(Debug, Clone)]
pub struct TrainArgs {
    /// Training phase: pretrain, sft, align, or "" (legacy staged mode via --stage).
    pub phase: String,
    /// Initialize from this checkpoint directory (for sft/align).
    pub init_from: Option<PathBuf>,
    /// Allow resuming a frozen checkpoint.
    pub unfreeze: bool,
    /// `1`, `2`, `3` or `all` (used when phase is empty or "sft").
    pub stage: String,
    /// Epochs for a single-stage run (ignored by `--stage all`).
    pub epochs: u32,
    /// Epochs per curriculum phase for `--stage all`.
    pub stage_epochs: u32,
    /// Effective batch size (micro * grad-accum).
    pub batch_size: usize,
    /// Micro batch; 0 auto-tunes downward on OOM.
    pub micro_batch: usize,
    /// Gradient accumulation steps; 0 derives it from batch-size/micro.
    pub grad_accum: usize,
    pub lr: f64,
    pub min_lr: f64,
    pub warmup: u64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
    /// Steps per epoch; 0 covers the whole split once.
    pub steps_per_epoch: usize,
    pub seed: u64,
    pub resume: bool,
    pub data_dir: PathBuf,
    pub ckpt_dir: PathBuf,
    pub ctx: Option<usize>,
    pub aux_coef: Option<f32>,
    /// Print this many sampled generations each epoch.
    pub samples_per_epoch: usize,
}

#[derive(Clone)]
struct Phase {
    name: String,
    stages: Vec<(u8, f32)>,
    epochs: u32,
    steps_per_epoch: usize,
}

/// Build the curriculum.
fn build_plan(args: &TrainArgs, sizes: &[(u8, usize)]) -> Result<Vec<Phase>> {
    let steps_for = |stage: u8| -> usize {
        if args.steps_per_epoch > 0 {
            return args.steps_per_epoch;
        }
        let n = sizes
            .iter()
            .find(|(s, _)| *s == stage)
            .map(|(_, n)| *n)
            .unwrap_or(1);
        (n / args.batch_size.max(1)).max(1)
    };
    let mk = |name: &str, stages: Vec<(u8, f32)>, epochs: u32, steps: usize| Phase {
        name: name.to_string(),
        stages,
        epochs,
        steps_per_epoch: steps.max(1),
    };
    match args.stage.as_str() {
        "1" => Ok(vec![mk("stage1", vec![(1, 1.0)], args.epochs, steps_for(1))]),
        "2" => Ok(vec![mk("stage2", vec![(2, 1.0)], args.epochs, steps_for(2))]),
        "3" => Ok(vec![mk(
            "mix3",
            vec![(3, 0.4), (1, 0.3), (2, 0.3)],
            args.epochs,
            steps_for(3),
        )]),
        "all" => {
            let e = args.stage_epochs.max(1);
            Ok(vec![
                mk("stage1", vec![(1, 1.0)], e, steps_for(1)),
                mk("stage2", vec![(2, 1.0)], e, steps_for(2)),
                mk(
                    "mix3",
                    vec![(3, 0.4), (1, 0.3), (2, 0.3)],
                    e,
                    steps_for(3),
                ),
            ])
        }
        other => bail!("unknown --stage {other} (use 1, 2, 3 or all)"),
    }
}

/// Rough activation/optimizer memory estimate in MiB.
pub fn estimate_memory(cfg: &Config, micro_batch: usize, seq_len: usize) -> String {
    let ffn = if cfg.dense_ffn {
        3 * cfg.d_model * cfg.expert_hidden
    } else {
        cfg.n_experts * (3 * cfg.d_model * cfg.expert_hidden)
    };
    let stored = cfg.d_model * 257 + cfg.n_shared_blocks * (4 * cfg.d_model * cfg.d_model + ffn);
    let master = stored * 4;
    let grads = stored * 4;
    let adam = stored * 8;
    let tokens = micro_batch * seq_len;
    let per_token = cfg.d_model * 12 + cfg.expert_hidden * 4;
    let activations = tokens * per_token * 2 * 3; // bf16, ~3x for backward
    let total = master + grads + adam + activations;
    format!(
        "params {:.1}M | master {:.0} MiB | grads {:.0} MiB | adam {:.0} MiB | act ~{:.0} MiB | est ~{:.0} MiB",
        stored as f64 / 1e6,
        master as f64 / 1048576.0,
        grads as f64 / 1048576.0,
        adam as f64 / 1048576.0,
        activations as f64 / 1048576.0,
        total as f64 / 1048576.0,
    )
}

fn gpu_mem_used_mib() -> Option<u64> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()
}

fn oom_like(err: &anyhow::Error) -> bool {
    let s = format!("{err:?}").to_lowercase();
    s.contains("out of memory") || s.contains("cuda_error_out_of_memory") || s.contains("allocation")
}

/// Outcome of one retryable optimizer step: gradient norm, total CE, token
/// count, aux sum, micro-batch count, and the per-expert load sum.
type StepOutcome = (f64, f64, usize, f64, usize, Vec<f32>);

/// Maximum padded tokens in one micro-batch when auto-sizing.
///
/// This is deliberately conservative: the longest stage-2 sample is 403 bytes,
/// so the budget admits one sequence at a time and keeps peak usage well under
/// the 8 GB card. Probing by actually collecting an OOM is avoided because
/// cudaMallocAsync does not reliably return a failed allocation's pool budget.
const AUTO_TOKEN_BUDGET: usize = 768;

/// Pick a micro-batch whose padded token count stays within [`AUTO_TOKEN_BUDGET`].
fn auto_micro_batch(mixer: &StageMixer, cfg: &Config, batch_size: usize) -> (usize, usize) {
    let longest = mixer
        .longest_refs(1)
        .first()
        .map(|s| s.tokens.len().min(cfg.ctx))
        .unwrap_or(1)
        .max(1);
    let cap = (AUTO_TOKEN_BUDGET / longest).max(1);
    (batch_size.clamp(1, 32).min(cap).max(1), longest)
}

/// Evaluate mean CE / aux / load over a sample list.
pub fn eval_samples(
    model: &Model,
    samples: &[Sample],
    cfg: &Config,
    dev: &Device,
    batch_size: usize,
    seq_len: usize,
    rng: &mut Rng,
) -> Result<(f64, f64, Vec<f32>)> {
    let mut ce_w = 0.0f64;
    let mut tok = 0usize;
    let mut aux_sum = 0.0f64;
    let mut n_batches = 0usize;
    let mut load = vec![0f32; cfg.n_experts];
    for chunk in samples.chunks(batch_size.max(1)) {
        let refs: Vec<&Sample> = chunk.iter().collect();
        let batch = crate::data::build_batch_fixed(&refs, seq_len, dev)?;
        let terms = forward_loss(model, &batch, cfg, false, 1.0, rng)?;
        ce_w += terms.ce as f64 * terms.supervised as f64;
        tok += terms.supervised;
        aux_sum += terms.aux as f64;
        n_batches += 1;
        for (i, v) in terms.load.iter().enumerate() {
            if let Some(slot) = load.get_mut(i) {
                *slot += *v;
            }
        }
        drop(terms);
        // Validation builds a full graph per batch; flush before the next one.
        dev.synchronize()?;
    }
    if n_batches > 0 {
        for v in &mut load {
            *v /= n_batches as f32;
        }
    }
    Ok((
        ce_w / tok.max(1) as f64,
        aux_sum / n_batches.max(1) as f64,
        load,
    ))
}

fn sample_generations(model: &Model, cfg: &Config, dev: &Device, rng: &mut Rng, n: usize) {
    const PROMPTS: [&str; 5] = [
        "User: Hello!\nAI:",
        "User: I feel sad today.\nAI:",
        "User: What is 17 plus 25?\nAI:",
        "User: Hi, I need some help.\nAI:",
        "User: What is the first letter of river?\nAI:",
    ];
    let opts = GenOpts {
        max_new_tokens: 48,
        temperature: 0.8,
        top_p: 0.95,
        top_k: 40,
    };
    for prompt in PROMPTS.iter().take(n) {
        match generate_text(model, prompt, &opts, dev, rng) {
            Ok(g) => {
                let one_line = g.text.replace('\n', " ");
                println!("  > {} {}", prompt.replace('\n', " "), one_line);
            }
            Err(e) => println!("  > generation failed: {e}"),
        }
    }
    let _ = cfg;
}

/// Run training.
pub fn run(args: TrainArgs) -> Result<()> {
    install_ctrlc();
    let dev = match std::env::var("BABY_MOE_DEVICE").as_deref() {
        Ok("cpu") => Device::Cpu,
        _ => Device::new_cuda(0).context(
            "CUDA device unavailable. This project targets the GPU; set BABY_MOE_DEVICE=cpu \
             only for debugging (never silent fallback).",
        )?,
    };
    let mut cfg = Config::default();
    if let Some(ctx) = args.ctx {
        cfg.ctx = ctx;
    }
    if let Some(a) = args.aux_coef {
        cfg.aux_coef = a;
    }
    cfg.validate().map_err(anyhow::Error::msg)?;

    let ckpt_dir = args.ckpt_dir.clone();
    std::fs::create_dir_all(&ckpt_dir)
        .with_context(|| format!("creating {}", ckpt_dir.display()))?;
    // --- data ------------------------------------------------------------
    let mut val_sets: Vec<(u8, Vec<Sample>)> = Vec::new();
    let mut sizes: Vec<(u8, usize)> = Vec::new();
    for s in [1u8, 2, 3] {
        let d = load_stage(&args.data_dir, s, &cfg)
            .with_context(|| format!("loading stage {s} (run gen_data.py for stage 3)"))?;
        sizes.push((s, d.train.len()));
        val_sets.push((s, d.val));
    }

    // --- model / optimizer ----------------------------------------------
    let mut rng = Rng::new(args.seed);
    let mut history: Vec<EpochLog> = Vec::new();
    let mut best_val = f64::INFINITY;
    let mut start_epoch_global: u32 = 0;
    let mut global_step: u64 = 0;
    let mut micro_batch = args.micro_batch;
    let mut grad_accum = args.grad_accum;
    let model;
    let mut optim;

    let resume_path = if args.resume {
        Some(checkpoint::latest(&ckpt_dir).with_context(|| {
            format!("--resume given but no checkpoints in {}", ckpt_dir.display())
        })?)
    } else {
        None
    };

    if let Some(path) = &resume_path {
        let loaded = checkpoint::load(path, &dev)?;
        model = loaded.model;
        optim = loaded.optim;
        history = loaded.meta.history.clone();
        best_val = loaded.meta.best_val;
        start_epoch_global = loaded.meta.epoch;
        global_step = loaded.meta.step;
        micro_batch = loaded.meta.micro_batch;
        grad_accum = loaded.meta.grad_accum;
        rng.set_state(loaded.meta.rng_state);
        cfg = loaded.meta.config.clone();
        tracing::info!(
            "resumed {} at step {} epoch {}",
            path.display(),
            global_step,
            start_epoch_global
        );
    } else {
        model = Model::new(cfg.clone(), &dev)?;
        let named = model.named_vars()?;
        let adam = AdamCfg {
            lr: args.lr,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: args.weight_decay,
            max_grad_norm: args.max_grad_norm,
        };
        optim = AdamW::new(&named, adam, &dev)?;
    }

    let plan = build_plan(&args, &sizes)?;
    let total_steps: u64 = plan
        .iter()
        .map(|p| p.steps_per_epoch as u64 * p.epochs as u64)
        .sum();

    tracing::info!(
        "device={:?} stored_params={} effective_params={} effective_depth={}",
        dev,
        model.stored_params(),
        model.effective_params(),
        cfg.effective_recurrent_depth()
    );
    tracing::info!(
        "batch_size={} micro={} accum={} ctx={} total_steps={}",
        args.batch_size,
        micro_batch,
        grad_accum,
        cfg.ctx,
        total_steps
    );

    let mut peak_vram = gpu_mem_used_mib().unwrap_or(0);
    let mut epoch_global = 0u32;
    'outer: for phase in &plan {
        let mixer = StageMixer::load(&args.data_dir, &phase.stages, &cfg)?;
        if args.micro_batch == 0 {
            let (tuned, longest) = auto_micro_batch(&mixer, &cfg, args.batch_size);
            micro_batch = tuned;
            tracing::info!(
                "auto micro-batch = {micro_batch} (longest sample {longest} bytes, token budget {AUTO_TOKEN_BUDGET})"
            );
        }
        if args.grad_accum == 0 {
            grad_accum = (args.batch_size / micro_batch).max(1);
        }
        // One padded length for the whole phase keeps every micro-batch the
        // same shape and lets the allocator reuse its blocks.
        let phase_t = crate::data::padded_len(&mixer.longest_refs(1), cfg.ctx);
        tracing::info!("phase sequence length = {phase_t}");
        tracing::info!(
            "{}: stages={:?} epochs={} steps/epoch={} micro={} accum={}",
            phase.name,
            phase.stages,
            phase.epochs,
            phase.steps_per_epoch,
            micro_batch,
            grad_accum
        );
        println!("{}", estimate_memory(&cfg, micro_batch, cfg.ctx));

        for _ in 0..phase.epochs {
            if epoch_global < start_epoch_global {
                epoch_global += 1;
                continue;
            }
            let t0 = Instant::now();
            let steps = phase.steps_per_epoch;
            let pb = ProgressBar::new(steps as u64);
            pb.set_style(
                ProgressStyle::with_template(
                    "{spinner} [{elapsed_precise}] {bar:30} {pos}/{len} {msg}",
                )
                .unwrap_or_else(|_| ProgressStyle::default_bar()),
            );
            let (mut ce_acc, mut aux_acc, mut tok_acc, mut load_acc) =
                (0f64, 0f64, 0usize, vec![0f32; cfg.n_experts]);
            let mut norm_acc = 0f64;
            let mut steps_done = 0usize;
            let mut micro_count = 0usize;

            for _ in 0..steps {
                if INTERRUPTED.load(Ordering::SeqCst) {
                    tracing::warn!("Ctrl-C: finishing epoch and saving checkpoint");
                    break;
                }
                let lr = cosine_lr(
                    global_step,
                    total_steps.max(global_step + 1),
                    args.warmup,
                    args.lr,
                    args.min_lr,
                );
                optim.set_lr(lr);
                let mut cur_micro = micro_batch.max(1);
                let mut cur_accum = grad_accum.max(1);
                // Forward/backward/optimizer can still exceed memory even when a
                // plain forward+backward probe fits, so an OOM halves the micro
                // batch and retries the whole optimizer step before giving up.
                let (gn, step_ce, step_tok, step_aux, step_micro, step_load) = loop {
                    let want = cur_micro * cur_accum;
                    let refs = mixer.sample_refs(want, &mut rng);
                    if refs.is_empty() {
                        break (0.0, 0.0, 0usize, 0.0, 0usize, vec![0f32; cfg.n_experts]);
                    }
                    let n_micro = refs.chunks(cur_micro).count();
                    // Everything from batch assembly through the optimizer step
                    // is retried at half the micro batch on an OOM.
                    let attempt = (|| -> Result<Option<StepOutcome>> {
                        let mut acc: Option<GradStore> = None;
                        let (mut l_ce, mut l_tok, mut l_aux) = (0f64, 0usize, 0f64);
                        let mut l_micro = 0usize;
                        let mut l_load = vec![0f32; cfg.n_experts];
                        for chunk in refs.chunks(cur_micro) {
                            let c: Vec<&Sample> = chunk.to_vec();
                            let batch = crate::data::build_batch_fixed(&c, phase_t, &dev)?;
                            let terms =
                                forward_loss(&model, &batch, &cfg, true, n_micro as f64, &mut rng)?;
                            l_ce += terms.ce as f64 * terms.supervised as f64;
                            l_tok += terms.supervised;
                            l_aux += terms.aux as f64;
                            for (i, v) in terms.load.iter().enumerate() {
                                if let Some(slot) = l_load.get_mut(i) {
                                    *slot += *v;
                                }
                            }
                            let grads = optim.keep_param_grads(terms.total.backward()?);
                            // Free the activation graph before the next chunk or
                            // the optimizer step allocates its own temporaries.
                            drop(terms);
                            l_micro += 1;
                            match &mut acc {
                                Some(a) => accumulate_grads(a, grads)?,
                                None => acc = Some(grads),
                            }
                            // Let cudaMallocAsync reclaim this micro-batch's
                            // activations before the next one is built.
                            dev.synchronize()?;
                        }
                        let Some(grads) = acc else { return Ok(None) };
                        let gn = optim.step(&grads)?;
                        Ok(Some((gn, l_ce, l_tok, l_aux, l_micro, l_load)))
                    })();
                    match attempt {
                        Ok(Some(v)) => break v,
                        Ok(None) => break (0.0, 0.0, 0usize, 0.0, 0usize, vec![0f32; cfg.n_experts]),
                        Err(e) => {
                            if oom_like(&e) && cur_micro > 1 {
                                tracing::warn!(
                                    "micro-batch {cur_micro} failed ({e}); halving"
                                );
                                dev.synchronize().ok();
                                cur_micro = (cur_micro / 2).max(1);
                                if args.grad_accum == 0 {
                                    cur_accum = (args.batch_size / cur_micro).max(1);
                                }
                                continue;
                            }
                            return Err(e);
                        }
                    }
                };
                micro_batch = cur_micro;
                grad_accum = cur_accum;
                if step_micro == 0 {
                    continue;
                }
                aux_acc += step_aux;
                micro_count += step_micro;
                for (i, v) in step_load.iter().enumerate() {
                    if let Some(slot) = load_acc.get_mut(i) {
                        *slot += *v;
                    }
                }
                // Flush the stream so cudaMallocAsync frees are reclaimed before
                // the next step; without this the memory pool keeps growing.
                dev.synchronize()?;
                norm_acc += gn;
                global_step += 1;
                steps_done += 1;
                ce_acc += step_ce;
                tok_acc += step_tok;
                let mean_ce = if step_tok > 0 {
                    step_ce / step_tok as f64
                } else {
                    0.0
                };
                pb.set_message(format!("ce {:.3} gn {:.2} lr {:.2e}", mean_ce, gn, lr));
                pb.inc(1);
                if let Some(m) = gpu_mem_used_mib() {
                    peak_vram = peak_vram.max(m);
                    tracing::info!("step {steps_done}: vram {m} MiB");
                }
            }
            pb.finish_and_clear();

            let train_ce = if tok_acc > 0 {
                ce_acc / tok_acc as f64
            } else {
                f64::NAN
            };
            let aux = aux_acc / micro_count.max(1) as f64;
            let grad_norm = norm_acc / steps_done.max(1) as f64;
            let n_load = micro_count;
            let load: Vec<f64> = load_acc
                .iter()
                .map(|v| *v as f64 / n_load.max(1) as f64)
                .collect();
            let load_f32: Vec<f32> = load.iter().map(|v| *v as f32).collect();
            if !crate::moe::expert_shares_within_bounds(&load_f32) {
                tracing::warn!(
                    "expert load outside the required 10%..=40% band: {:?}",
                    load.iter().map(|v| (v * 100.0).round()).collect::<Vec<_>>()
                );
            }

            // validation over the stages in this phase
            let mut val_ce_w = 0f64;
            let mut val_n = 0usize;
            let mut by_stage = Vec::new();
            for (s, samples) in &val_sets {
                if !phase.stages.iter().any(|(ps, _)| ps == s) || samples.is_empty() {
                    continue;
                }
                let (ce, _a, _l) = eval_samples(
                    &model,
                    samples,
                    &cfg,
                    &dev,
                    micro_batch.clamp(1, 2),
                    phase_t,
                    &mut rng,
                )
                .with_context(|| format!("validation of stage {s}"))?;
                by_stage.push((*s, ce));
                val_ce_w += ce * samples.len() as f64;
                val_n += samples.len();
            }
            let val_ce = val_ce_w / val_n.max(1) as f64;

            let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
            let tps = tok_acc as f64 / elapsed;
            if let Some(m) = gpu_mem_used_mib() {
                peak_vram = peak_vram.max(m);
            }
            tracing::info!(
                "epoch {} [{}] train_ce={:.4} val_ce={:.4} aux={:.4} gn={:.3} lr={:.2e} tok/s={:.0} load={:?}",
                epoch_global + 1,
                phase.name,
                train_ce,
                val_ce,
                aux,
                grad_norm,
                optim.lr(),
                tps,
                load.iter().map(|v| (v * 100.0).round()).collect::<Vec<_>>()
            );
            for (s, ce) in &by_stage {
                tracing::info!("  val stage {} ce={:.4}", s, ce);
            }
            sample_generations(
                &model,
                &cfg,
                &dev,
                &mut rng,
                args.samples_per_epoch.min(5),
            );

            history.push(EpochLog {
                epoch: epoch_global + 1,
                phase: phase.name.clone(),
                train_ce,
                val_ce,
                val_ce_by_stage: by_stage,
                aux,
                lr: optim.lr(),
                grad_norm,
                tokens_per_sec: tps,
                expert_load: load.clone(),
                step: global_step,
            });
            epoch_global += 1;

            let is_best = val_ce < best_val;
            if is_best {
                best_val = val_ce;
            }
            let meta = CheckpointMeta {
                step: global_step,
                epoch: epoch_global,
                phase: phase.name.clone(),
                frozen: false,
                config: cfg.clone(),
                adam: optim.cfg().clone(),
                rng_state: rng.state(),
                best_val,
                history: history.clone(),
                total_steps,
                warmup_steps: args.warmup,
                peak_lr: args.lr,
                min_lr: args.min_lr,
                micro_batch,
                grad_accum,
            };
            let saved = checkpoint::save(
                &ckpt_dir,
                &format!("ckpt-{global_step:08}"),
                &model,
                &optim,
                &meta,
            )?;
            tracing::info!("saved {}", saved.display());
            let mut protected = None;
            if is_best {
                let best_dir = checkpoint::save(&ckpt_dir, "best", &model, &optim, &meta)?;
                tracing::info!("new best val {:.4} -> {}", best_val, best_dir.display());
                protected = Some(best_dir);
            }
            checkpoint::prune(&ckpt_dir, 3, protected.as_deref())?;

            if INTERRUPTED.load(Ordering::SeqCst) {
                tracing::warn!("stopping after Ctrl-C; checkpoint is saved");
                break 'outer;
            }
        }
    }

    println!(
        "\nfinal: steps={global_step} best_val={:.4} peak_vram={} MiB\nparams stored={} effective={} depth={}",
        best_val,
        peak_vram,
        model.stored_params(),
        model.effective_params(),
        cfg.effective_recurrent_depth()
    );
    Ok(())
}

/// Overfit a handful of samples to prove the optimizer path works.
pub fn overfit(
    data_dir: &Path,
    samples_wanted: usize,
    steps: usize,
    lr: f64,
    dev: &Device,
) -> Result<()> {
    let cfg = Config {
        n_loops: 2,
        n_shared_blocks: 2,
        d_model: 128,
        n_heads: 4,
        expert_hidden: 256,
        n_experts: 4,
        ..Config::default()
    };
    let d = load_stage(data_dir, 1, &cfg)?;
    let picked: Vec<Sample> = d.train.into_iter().take(samples_wanted).collect();
    if picked.len() < samples_wanted {
        bail!("not enough stage-1 samples for overfit test");
    }
    let mut rng = Rng::new(1234);
    let model = Model::new(cfg.clone(), dev)?;
    let named = model.named_vars()?;
    let adam = AdamCfg {
        lr,
        ..AdamCfg::default()
    };
    let mut optim = AdamW::new(&named, adam, dev)?;
    let mut last = f64::INFINITY;
    for step in 0..steps {
        let refs: Vec<&Sample> = picked.iter().collect();
        let batch = build_batch(&refs, cfg.ctx, dev)?;
        let terms = forward_loss(&model, &batch, &cfg, true, 1.0, &mut rng)?;
        let grads = optim.keep_param_grads(terms.total.backward()?);
        optim.step(&grads)?;
        drop(grads);
        dev.synchronize()?;
        last = terms.ce as f64;
        if step % 10 == 0 || step + 1 == steps {
            println!(
                "overfit step {:3} loss {:.4} aux {:.4}",
                step + 1,
                terms.ce,
                terms.aux
            );
        }
    }
    if last < 0.1 {
        println!("OVERFIT OK: final loss {last:.4} < 0.1");
        Ok(())
    } else {
        bail!("overfit failed: final loss {last:.4} >= 0.1")
    }
}

/// Phase 1: PRE-TRAINING on raw text (no User:/AI: labels).
///
/// Documents from `./data_feeds/pretrain/*.txt` are concatenated with EOS
/// separators and cut into random `ctx`-length windows. Every token is
/// supervised (next-byte cross-entropy on ALL tokens) plus the Switch aux
/// loss. Logs train/val loss and perplexity (exp CE).
pub fn run_pretrain(
    args: &TrainArgs,
    dev: &Device,
) -> Result<()> {
    use crate::checkpoint::{self, CheckpointMeta, EpochLog};
    use crate::data::{build_batch_fixed, PretrainMixer, verify_pretrain};
    use crate::loss::forward_loss;
    use crate::model::Model;
    use crate::optim::{accumulate_grads, cosine_lr, AdamCfg, AdamW};
    use crate::rng::Rng;
    use std::time::Instant;

    verify_pretrain(&args.data_dir)?;

    let ckpt_dir = args.ckpt_dir.clone();
    std::fs::create_dir_all(&ckpt_dir)
        .with_context(|| format!("creating {}", ckpt_dir.display()))?;

    let mut cfg = Config::default();
    if let Some(ctx) = args.ctx {
        cfg.ctx = ctx;
    }
    if let Some(a) = args.aux_coef {
        cfg.aux_coef = a;
    }
    cfg.phase = "pretrain".to_string();
    cfg.validate().map_err(anyhow::Error::msg)?;

    // --- data ------------------------------------------------------------
    let mut mixer = PretrainMixer::load(&args.data_dir, cfg.ctx, args.seed)?;
    tracing::info!(
        "pretrain docs: {} train, {} val",
        mixer.train_count(),
        mixer.val_count()
    );

    let mut rng = Rng::new(args.seed);
    let mut history: Vec<EpochLog> = Vec::new();
    let mut best_val = f64::INFINITY;
    let mut start_epoch: u32 = 0;
    let mut global_step: u64 = 0;
    let mut micro_batch = args.micro_batch;
    let mut grad_accum = args.grad_accum;

    let resume_path = if args.resume {
        Some(checkpoint::latest(&ckpt_dir).with_context(|| {
            format!("--resume given but no checkpoints in {}", ckpt_dir.display())
        })?)
    } else {
        None
    };

    let mut model;
    let mut optim;

    if let Some(path) = &resume_path {
        let loaded = checkpoint::load(path, dev)?;
        if loaded.meta.frozen && !args.unfreeze {
            bail!(
                "checkpoint {} is frozen (phase={}). Use --unfreeze to resume training.",
                path.display(),
                loaded.meta.phase
            );
        }
        model = loaded.model;
        optim = loaded.optim;
        history = loaded.meta.history.clone();
        best_val = loaded.meta.best_val;
        start_epoch = loaded.meta.epoch;
        global_step = loaded.meta.step;
        micro_batch = loaded.meta.micro_batch;
        grad_accum = loaded.meta.grad_accum;
        rng.set_state(loaded.meta.rng_state);
        cfg = loaded.meta.config.clone();
        tracing::info!(
            "resumed {} at step {} epoch {} (phase={})",
            path.display(),
            global_step,
            start_epoch,
            loaded.meta.phase
        );
    } else {
        model = Model::new(cfg.clone(), dev)?;
        let named = model.named_vars()?;
        let adam = AdamCfg {
            lr: args.lr,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: args.weight_decay,
            max_grad_norm: args.max_grad_norm,
        };
        optim = AdamW::new(&named, adam, dev)?;
    }

    let epochs = args.epochs.max(1);
    let steps_per_epoch = args.steps_per_epoch.max(1);
    let total_steps = steps_per_epoch as u64 * epochs as u64;

    // Pre-training is more sensitive than SFT; use a conservative default LR.
    let pretrain_lr = if args.lr > 1e-5 { 1e-5 } else { args.lr };
    if pretrain_lr != args.lr {
        tracing::warn!(
            "pretrain LR reduced from {:.2e} to {:.2e} for stability",
            args.lr, pretrain_lr
        );
    }

    if let Some(path) = &resume_path {
        let loaded = checkpoint::load(path, dev)?;
        if loaded.meta.frozen && !args.unfreeze {
            bail!(
                "checkpoint {} is frozen (phase={}). Use --unfreeze to resume training.",
                path.display(),
                loaded.meta.phase
            );
        }
        model = loaded.model;
        optim = loaded.optim;
        history = loaded.meta.history.clone();
        best_val = loaded.meta.best_val;
        start_epoch = loaded.meta.epoch;
        global_step = loaded.meta.step;
        micro_batch = loaded.meta.micro_batch;
        grad_accum = loaded.meta.grad_accum;
        rng.set_state(loaded.meta.rng_state);
        cfg = loaded.meta.config.clone();
        tracing::info!(
            "resumed {} at step {} epoch {} (phase={})",
            path.display(),
            global_step,
            start_epoch,
            loaded.meta.phase
        );
    } else {
        model = Model::new(cfg.clone(), dev)?;
        let named = model.named_vars()?;
        let adam = AdamCfg {
            lr: pretrain_lr,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: args.weight_decay,
            max_grad_norm: args.max_grad_norm,
        };
        optim = AdamW::new(&named, adam, dev)?;
    }

    let mut peak_vram = gpu_mem_used_mib().unwrap_or(0);
    let phase_t = cfg.ctx;
    let mut nan_detected = false;

    for epoch in start_epoch..epochs {
        if INTERRUPTED.load(Ordering::SeqCst) || nan_detected {
            tracing::warn!("stopping pretraining (Ctrl-C or NaN loss)");
            break;
        }
        let t0 = Instant::now();
        let pb = ProgressBar::new(steps_per_epoch as u64);
        pb.set_style(
            ProgressStyle::with_template(
                "{spinner} [{elapsed_precise}] {bar:30} {pos}/{len} {msg}",
            )
            .unwrap_or_else(|_| ProgressStyle::default_bar()),
        );
        let (mut ce_acc, mut aux_acc, mut tok_acc, mut load_acc) =
            (0f64, 0f64, 0usize, vec![0f32; cfg.n_experts]);
        let mut norm_acc = 0f64;
        let mut steps_done = 0usize;
        let mut micro_count = 0usize;
        let mut last_cur_micro = micro_batch.max(1);

        for _ in 0..steps_per_epoch {
            if INTERRUPTED.load(Ordering::SeqCst) {
                break;
            }
            let lr = cosine_lr(
                global_step,
                total_steps.max(global_step + 1),
                args.warmup,
                args.lr,
                args.min_lr,
            );
            optim.set_lr(lr);
            let mut cur_micro = micro_batch.max(1);
            let mut cur_accum = grad_accum.max(1);
            let (gn, step_ce, step_tok, step_aux, step_micro, step_load) = loop {
                let want = cur_micro * cur_accum;
                let samples: Vec<Sample> = mixer.sample_windows(want)?;
                if samples.is_empty() {
                    break (0.0, 0.0, 0usize, 0.0, 0usize, vec![0f32; cfg.n_experts]);
                }
                let refs: Vec<&Sample> = samples.iter().collect();
                let n_micro = refs.chunks(cur_micro).count();
                let attempt = (|| -> Result<Option<StepOutcome>> {
                    let mut acc: Option<GradStore> = None;
                    let (mut l_ce, mut l_tok, mut l_aux) = (0f64, 0usize, 0f64);
                    let mut l_micro = 0usize;
                    let mut l_load = vec![0f32; cfg.n_experts];
                    for chunk in refs.chunks(cur_micro) {
                        let batch = build_batch_fixed(chunk, phase_t, dev)?;
                        let terms =
                            forward_loss(&model, &batch, &cfg, true, n_micro as f64, &mut rng)?;
                        l_ce += terms.ce as f64 * terms.supervised as f64;
                        l_tok += terms.supervised;
                        l_aux += terms.aux as f64;
                        for (i, v) in terms.load.iter().enumerate() {
                            if let Some(slot) = l_load.get_mut(i) {
                                *slot += *v;
                            }
                        }
                        let grads = optim.keep_param_grads(terms.total.backward()?);
                        drop(terms);
                        l_micro += 1;
                        match &mut acc {
                            Some(a) => accumulate_grads(a, grads)?,
                            None => acc = Some(grads),
                        }
                        dev.synchronize()?;
                    }
                    let Some(grads) = acc else { return Ok(None) };
                    let gn = optim.step(&grads)?;
                    Ok(Some((gn, l_ce, l_tok, l_aux, l_micro, l_load)))
                })();
                match attempt {
                    Ok(Some(v)) => break v,
                    Ok(None) => break (0.0, 0.0, 0usize, 0.0, 0usize, vec![0f32; cfg.n_experts]),
                    Err(e) => {
                        if oom_like(&e) && cur_micro > 1 {
                            tracing::warn!(
                                "micro-batch {cur_micro} failed ({e}); halving"
                            );
                            dev.synchronize().ok();
                            cur_micro = (cur_micro / 2).max(1);
                            if args.grad_accum == 0 {
                                cur_accum = (args.batch_size / cur_micro).max(1);
                            }
                            continue;
                        }
                        return Err(e);
                    }
                }
            };
            micro_batch = cur_micro;
            grad_accum = cur_accum;
            if step_micro == 0 {
                continue;
            }
            aux_acc += step_aux;
            micro_count += step_micro;
            for (i, v) in step_load.iter().enumerate() {
                if let Some(slot) = load_acc.get_mut(i) {
                    *slot += *v;
                }
            }
            dev.synchronize()?;
            norm_acc += gn;
            global_step += 1;
            steps_done += 1;
            ce_acc += step_ce;
            tok_acc += step_tok;
            let mean_ce = if step_tok > 0 {
                step_ce / step_tok as f64
            } else {
                0.0
            };
            if !mean_ce.is_finite() {
                tracing::error!("non-finite loss at step {steps_done}; stopping pretraining");
                nan_detected = true;
                break;
            }
            let perplexity = mean_ce.exp();
            pb.set_message(format!(
                "ce {:.3} ppl {:.1} gn {:.2} lr {:.2e}",
                mean_ce, perplexity, gn, lr
            ));
            pb.inc(1);
            if let Some(m) = gpu_mem_used_mib() {
                peak_vram = peak_vram.max(m);
                tracing::info!("step {steps_done}: vram {m} MiB");
            }
            last_cur_micro = cur_micro;
        }
        pb.finish_and_clear();

        // Validation on pretrain val split
        let val_windows = mixer.val_windows(steps_per_epoch * last_cur_micro.max(1))?;
        let (val_ce, _aux, _val_load) = eval_samples(
            &model,
            &val_windows,
            &cfg,
            dev,
            last_cur_micro.clamp(1, 2),
            phase_t,
            &mut rng,
        )?;
        let val_ppl = val_ce.exp();

        let train_ce = if tok_acc > 0 {
            ce_acc / tok_acc as f64
        } else {
            f64::NAN
        };
        let train_ppl = train_ce.exp();
        let aux = aux_acc / micro_count.max(1) as f64;
        let grad_norm = norm_acc / steps_done.max(1) as f64;
        let n_load = micro_count;
        let load: Vec<f64> = load_acc
            .iter()
            .map(|v| *v as f64 / n_load.max(1) as f64)
            .collect();
        let load_f32: Vec<f32> = load.iter().map(|v| *v as f32).collect();
        if !crate::moe::expert_shares_within_bounds(&load_f32) {
            tracing::warn!(
                "expert load outside the required 10%..=40% band: {:?}",
                load.iter().map(|v| (v * 100.0).round()).collect::<Vec<_>>()
            );
        }

        let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
        let tps = tok_acc as f64 / elapsed;
        if let Some(m) = gpu_mem_used_mib() {
            peak_vram = peak_vram.max(m);
        }
        tracing::info!(
            "epoch {} [pretrain] train_ce={:.4} train_ppl={:.1} val_ce={:.4} val_ppl={:.1} aux={:.4} gn={:.3} lr={:.2e} tok/s={:.0} load={:?}",
            epoch + 1,
            train_ce,
            train_ppl,
            val_ce,
            val_ppl,
            aux,
            grad_norm,
            optim.lr(),
            tps,
            load.iter().map(|v| (v * 100.0).round()).collect::<Vec<_>>()
        );

        history.push(EpochLog {
            epoch: epoch + 1,
            phase: "pretrain".to_string(),
            train_ce,
            val_ce,
            val_ce_by_stage: Vec::new(),
            aux,
            lr: optim.lr(),
            grad_norm,
            tokens_per_sec: tps,
            expert_load: load.clone(),
            step: global_step,
        });

        let is_best = val_ce < best_val;
        if is_best {
            best_val = val_ce;
        }
        let meta = CheckpointMeta {
            step: global_step,
            epoch: epoch + 1,
            phase: "pretrain".to_string(),
            frozen: false,
            config: cfg.clone(),
            adam: optim.cfg().clone(),
            rng_state: rng.state(),
            best_val,
            history: history.clone(),
            total_steps,
            warmup_steps: args.warmup,
            peak_lr: args.lr,
            min_lr: args.min_lr,
            micro_batch,
            grad_accum,
        };
        let saved = checkpoint::save(
            &ckpt_dir,
            &format!("ckpt-{global_step:08}"),
            &model,
            &optim,
            &meta,
        )?;
        tracing::info!("saved {}", saved.display());
        let mut protected = None;
        if is_best {
            let best_dir = checkpoint::save(&ckpt_dir, "best", &model, &optim, &meta)?;
            tracing::info!("new best val {:.4} -> {}", best_val, best_dir.display());
            protected = Some(best_dir);
        }
        checkpoint::prune(&ckpt_dir, 3, protected.as_deref())?;

        if INTERRUPTED.load(Ordering::SeqCst) {
            tracing::warn!("stopping after Ctrl-C; checkpoint is saved");
            break;
        }
    }

    println!(
        "\nfinal: steps={global_step} best_val={:.4} best_ppl={:.1} peak_vram={} MiB\nparams stored={} effective={} depth={}",
        best_val,
        best_val.exp(),
        peak_vram,
        model.stored_params(),
        model.effective_params(),
        cfg.effective_recurrent_depth()
    );
    Ok(())
}

/// Phase 2: SUPERVISED FINE-TUNING (SFT).
pub fn run_sft(args: &TrainArgs, dev: &Device) -> Result<()> {
    use crate::checkpoint::{self, CheckpointMeta, EpochLog};
    use crate::data::{build_batch_fixed, load_stage, PretrainMixer, Sample, StageMixer};
    use crate::evaluate;
    use crate::loss::forward_loss;
    use crate::optim::{accumulate_grads, cosine_lr};
    use crate::rng::Rng;
    use std::time::Instant;

    let init_dir = args
        .init_from
        .as_deref()
        .context("--init-from is required for --phase sft")?;
    let loaded = checkpoint::load(init_dir, dev)?;
    let mut cfg = loaded.meta.config.clone();
    cfg.phase = "sft".to_string();
    cfg.frozen = false;
    cfg.validate().map_err(anyhow::Error::msg)?;

    let mut model = loaded.model;
    let mut optim = loaded.optim;
    let mut rng = Rng::new(args.seed ^ 0xC0FFEE);
    rng.set_state(loaded.meta.rng_state);

    let mut history: Vec<EpochLog> = Vec::new();
    let mut best_val = f64::INFINITY;
    let mut global_step = loaded.meta.step;
    let mut micro_batch = loaded.meta.micro_batch;
    let mut grad_accum = loaded.meta.grad_accum;

    let ckpt_dir = args.ckpt_dir.clone();
    std::fs::create_dir_all(&ckpt_dir)
        .with_context(|| format!("creating {}", ckpt_dir.display()))?;

    // --- data: staged curriculum (reply-only mask) -----------------------
    let mut val_sets: Vec<(u8, Vec<Sample>)> = Vec::new();
    for s in [1u8, 2, 3] {
        let d = load_stage(&args.data_dir, s, &cfg)
            .with_context(|| format!("loading stage {s}"))?;
        val_sets.push((s, d.val));
    }
    let mixer = StageMixer::load(&args.data_dir, &[(3, 0.4), (1, 0.3), (2, 0.3)], &cfg)?;

    // --- pretrain mixer for 10% forgetting-reduction windows -------------
    let pretrain_dir = args.data_dir.join("pretrain");
    let mut pretrain_mixer = if pretrain_dir.is_dir() {
        match PretrainMixer::load(&args.data_dir, cfg.ctx, args.seed) {
            Ok(m) => Some(m),
            Err(_) => {
                tracing::warn!("no pretrain data found; SFT without forgetting-reduction mix");
                None
            }
        }
    } else {
        None
    };

    // SFT LR = pretrain peak / 3
    let pretrain_peak_lr = loaded.meta.peak_lr;
    let sft_lr = (pretrain_peak_lr / 3.0).max(1e-6);
    tracing::info!(
        "SFT LR = {:.2e} (pretrain peak {:.2e} / 3)",
        sft_lr, pretrain_peak_lr
    );

    let epochs = args.epochs.max(1);
    let steps_per_epoch = args.steps_per_epoch.max(1);
    let total_steps = steps_per_epoch as u64 * epochs as u64;

    tracing::info!(
        "device={:?} stored_params={} effective_params={} effective_depth={}",
        dev,
        model.stored_params(),
        model.effective_params(),
        cfg.effective_recurrent_depth()
    );
    tracing::info!(
        "phase=sft batch_size={} micro={} accum={} ctx={} epochs={} steps/epoch={} total_steps={}",
        args.batch_size,
        micro_batch,
        grad_accum,
        cfg.ctx,
        epochs,
        steps_per_epoch,
        total_steps
    );

    let mut peak_vram = gpu_mem_used_mib().unwrap_or(0);
    let phase_t = cfg.ctx;
    let mut nan_detected = false;

    // Pretrain val perplexity baseline (measured once, before SFT)
    let pretrain_val_ppl = if let Some(ref mut pm) = pretrain_mixer {
        let val_windows = pm.val_windows(steps_per_epoch * micro_batch.max(1))?;
        let (val_ce, _, _) = eval_samples(
            &model,
            &val_windows,
            &cfg,
            dev,
            micro_batch.clamp(1, 2),
            phase_t,
            &mut rng,
        )?;
        Some(val_ce.exp())
    } else {
        None
    };
    if let Some(ppl) = pretrain_val_ppl {
        tracing::info!("pretrain val perplexity before SFT: {:.1}", ppl);
    }

    for epoch in 0..epochs {
        if INTERRUPTED.load(Ordering::SeqCst) || nan_detected {
            break;
        }
        let t0 = Instant::now();
        let pb = ProgressBar::new(steps_per_epoch as u64);
        pb.set_style(
            ProgressStyle::with_template(
                "{spinner} [{elapsed_precise}] {bar:30} {pos}/{len} {msg}",
            )
            .unwrap_or_else(|_| ProgressStyle::default_bar()),
        );
        let (mut ce_acc, mut aux_acc, mut tok_acc, mut load_acc) =
            (0f64, 0f64, 0usize, vec![0f32; cfg.n_experts]);
        let mut norm_acc = 0f64;
        let mut steps_done = 0usize;
        let mut micro_count = 0usize;
        let mut last_cur_micro = micro_batch.max(1);

        for _ in 0..steps_per_epoch {
            if INTERRUPTED.load(Ordering::SeqCst) {
                break;
            }
            let lr = cosine_lr(
                global_step,
                total_steps.max(global_step + 1),
                args.warmup,
                sft_lr,
                args.min_lr,
            );
            optim.set_lr(lr);

            // 90% staged data + 10% pretrain windows (forgetting reduction)
            let n_staged = (args.batch_size * 9) / 10;
            let n_pretrain = args.batch_size - n_staged;
            let mut all_refs: Vec<&Sample> = Vec::new();

            // Staged samples
            let staged_refs = mixer.sample_refs(n_staged, &mut rng);
            all_refs.extend(staged_refs);

            // Pretrain windows (collect into owned vector to avoid lifetime issues)
            let mut pretrain_owned: Vec<Sample> = Vec::new();
            if let Some(ref mut pm) = pretrain_mixer {
                if n_pretrain > 0 {
                    if let Ok(pretrain_samples) = pm.sample_windows(n_pretrain) {
                        pretrain_owned.extend(pretrain_samples);
                    }
                }
            }
            for ps in &pretrain_owned {
                all_refs.push(ps);
            }

            if all_refs.is_empty() {
                continue;
            }
            let n_micro = all_refs.len() / micro_batch.max(1);
            let cur_micro = micro_batch.max(1);
            let cur_accum = grad_accum.max(1);
            let (gn, step_ce, step_tok, step_aux, step_micro, step_load) = loop {
                let want = cur_micro * cur_accum;
                let refs: Vec<&Sample> = all_refs[..want.min(all_refs.len())].to_vec();
                if refs.is_empty() {
                    break (0.0, 0.0, 0usize, 0.0, 0usize, vec![0f32; cfg.n_experts]);
                }
                let n_micro = refs.chunks(cur_micro).count();
                let attempt = (|| -> Result<Option<StepOutcome>> {
                    let mut acc: Option<GradStore> = None;
                    let (mut l_ce, mut l_tok, mut l_aux) = (0f64, 0usize, 0f64);
                    let mut l_micro = 0usize;
                    let mut l_load = vec![0f32; cfg.n_experts];
                    for chunk in refs.chunks(cur_micro) {
                        let batch = build_batch_fixed(chunk, phase_t, dev)?;
                        let terms =
                            forward_loss(&model, &batch, &cfg, true, n_micro as f64, &mut rng)?;
                        l_ce += terms.ce as f64 * terms.supervised as f64;
                        l_tok += terms.supervised;
                        l_aux += terms.aux as f64;
                        for (i, v) in terms.load.iter().enumerate() {
                            if let Some(slot) = l_load.get_mut(i) {
                                *slot += *v;
                            }
                        }
                        let grads = optim.keep_param_grads(terms.total.backward()?);
                        drop(terms);
                        l_micro += 1;
                        match &mut acc {
                            Some(a) => accumulate_grads(a, grads)?,
                            None => acc = Some(grads),
                        }
                        dev.synchronize()?;
                    }
                    let Some(grads) = acc else { return Ok(None) };
                    let gn = optim.step(&grads)?;
                    Ok(Some((gn, l_ce, l_tok, l_aux, l_micro, l_load)))
                })();
                match attempt {
                    Ok(Some(v)) => break v,
                    Ok(None) => break (0.0, 0.0, 0usize, 0.0, 0usize, vec![0f32; cfg.n_experts]),
                    Err(e) => return Err(e),
                }
            };
            last_cur_micro = cur_micro;
            micro_batch = cur_micro;
            grad_accum = cur_accum;
            if step_micro == 0 {
                continue;
            }
            aux_acc += step_aux;
            micro_count += step_micro;
            for (i, v) in step_load.iter().enumerate() {
                if let Some(slot) = load_acc.get_mut(i) {
                    *slot += *v;
                }
            }
            dev.synchronize()?;
            norm_acc += gn;
            global_step += 1;
            steps_done += 1;
            ce_acc += step_ce;
            tok_acc += step_tok;
            let mean_ce = if step_tok > 0 {
                step_ce / step_tok as f64
            } else {
                0.0
            };
            if !mean_ce.is_finite() {
                tracing::error!("non-finite loss at step {global_step}; stopping SFT");
                nan_detected = true;
                break;
            }
            pb.set_message(format!("ce {:.3} gn {:.2} lr {:.2e}", mean_ce, gn, lr));
            pb.inc(1);
            if let Some(m) = gpu_mem_used_mib() {
                peak_vram = peak_vram.max(m);
            }
        }
        pb.finish_and_clear();

        // Validation: val CE per stage + exact-match on locked test set
        let mut val_ce_w = 0f64;
        let mut val_n = 0usize;
        let mut by_stage = Vec::new();
        for (s, samples) in &val_sets {
            let (ce, _a, _l) = eval_samples(
                &model,
                samples,
                &cfg,
                dev,
                micro_batch.clamp(1, 2),
                phase_t,
                &mut rng,
            )
            .with_context(|| format!("validation of stage {s}"))?;
            by_stage.push((*s, ce));
            val_ce_w += ce * samples.len() as f64;
            val_n += samples.len();
        }
        let val_ce = val_ce_w / val_n.max(1) as f64;

        // Exact-match on locked test set (stage 3 only)
        let test_em = match load_stage(&args.data_dir, 3, &cfg) {
            Ok(d) => {
                let n_test = (args.steps_per_epoch * 4).min(d.test.len());
                let (correct, total) = evaluate::exact_match(
                    &model,
                    &d.test,
                    n_test,
                    dev,
                    &mut rng,
                )?;
                Some((correct, total))
            }
            Err(_) => None,
        };

        let train_ce = if tok_acc > 0 {
            ce_acc / tok_acc as f64
        } else {
            f64::NAN
        };
        let aux = aux_acc / micro_count.max(1) as f64;
        let grad_norm = norm_acc / steps_done.max(1) as f64;
        let n_load = micro_count;
        let load: Vec<f64> = load_acc
            .iter()
            .map(|v| *v as f64 / n_load.max(1) as f64)
            .collect();
        let load_f32: Vec<f32> = load.iter().map(|v| *v as f32).collect();
        if !crate::moe::expert_shares_within_bounds(&load_f32) {
            tracing::warn!(
                "expert load outside 10%..=40% band: {:?}",
                load.iter().map(|v| (v * 100.0).round()).collect::<Vec<_>>()
            );
        }

        let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
        let tps = tok_acc as f64 / elapsed;
        if let Some(m) = gpu_mem_used_mib() {
            peak_vram = peak_vram.max(m);
        }

        let em_pct = test_em.map(|(c, t)| 100.0 * c as f64 / t as f64).unwrap_or(-1.0);
        tracing::info!(
            "epoch {} [sft] train_ce={:.4} val_ce={:.4} test_em={:.1}% aux={:.4} gn={:.3} lr={:.2e} tok/s={:.0} load={:?}",
            epoch + 1,
            train_ce,
            val_ce,
            em_pct,
            aux,
            grad_norm,
            optim.lr(),
            tps,
            load.iter().map(|v| (v * 100.0).round()).collect::<Vec<_>>()
        );
        for (s, ce) in &by_stage {
            tracing::info!("  val stage {} ce={:.4}", s, ce);
        }

        sample_generations(&model, &cfg, dev, &mut rng, args.samples_per_epoch.min(5));

        history.push(EpochLog {
            epoch: epoch + 1,
            phase: "sft".to_string(),
            train_ce,
            val_ce,
            val_ce_by_stage: by_stage,
            aux,
            lr: optim.lr(),
            grad_norm,
            tokens_per_sec: tps,
            expert_load: load.clone(),
            step: global_step,
        });

        let is_best = val_ce < best_val;
        if is_best {
            best_val = val_ce;
        }
        let meta = CheckpointMeta {
            step: global_step,
            epoch: epoch + 1,
            phase: "sft".to_string(),
            frozen: false,
            config: cfg.clone(),
            adam: optim.cfg().clone(),
            rng_state: rng.state(),
            best_val,
            history: history.clone(),
            total_steps,
            warmup_steps: args.warmup,
            peak_lr: sft_lr,
            min_lr: args.min_lr,
            micro_batch,
            grad_accum,
        };
        let saved = checkpoint::save(
            &ckpt_dir,
            &format!("ckpt-{global_step:08}"),
            &model,
            &optim,
            &meta,
        )?;
        tracing::info!("saved {}", saved.display());
        let mut protected = None;
        if is_best {
            let best_dir = checkpoint::save(&ckpt_dir, "best", &model, &optim, &meta)?;
            tracing::info!("new best val {:.4} -> {}", best_val, best_dir.display());
            protected = Some(best_dir);
        }
        checkpoint::prune(&ckpt_dir, 3, protected.as_deref())?;

        if INTERRUPTED.load(Ordering::SeqCst) {
            tracing::warn!("stopping after Ctrl-C; checkpoint is saved");
            break;
        }
    }

    println!(
        "\nfinal: steps={global_step} best_val={:.4} peak_vram={} MiB\nparams stored={} effective={} depth={}",
        best_val,
        peak_vram,
        model.stored_params(),
        model.effective_params(),
        cfg.effective_recurrent_depth()
    );
    Ok(())
}
