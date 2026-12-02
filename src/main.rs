//! CLI entry point: train / chat / evolve / overfit.

use std::path::PathBuf;

use anyhow::{Context, Result};
use candle_core::Device;
use clap::{Args, Parser, Subcommand};
use tracing_subscriber::EnvFilter;

use baby_looped_moe::autogen::{self, EvolveArgs};
use baby_looped_moe::checkpoint;
use baby_looped_moe::infer::GenOpts;
use baby_looped_moe::train::{self, TrainArgs};

/// Baby Looped-MoE: a from-scratch decoder-only Transformer with shared
/// looped blocks and a top-2 mixture-of-experts FFN.
#[derive(Parser, Debug)]
#[command(name = "baby-moe", version, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Train (or resume) on the staged data.
    Train(TrainCli),
    /// Interactive chat with a checkpoint.
    Chat(ChatCli),
    /// Autonomous generate -> gate -> consolid(save discoveries) loop.
    Evolve(EvolveCli),
    /// Overfit a few samples to sanity-check the training path.
    Overfit(OverfitCli),
    /// Report held-out exact-match accuracy on stage-3 arithmetic prompts.
    Eval(EvalCli),
    /// Train the four architecture ablations and write a markdown report.
    Ablate(AblateCli),
}

#[derive(Args, Debug)]
struct TrainCli {
    /// Training phase: pretrain, sft, align, or "" (legacy staged mode via --stage).
    #[arg(long, default_value = "")]
    phase: String,
    /// Initialize from this checkpoint directory (for sft/align phases).
    #[arg(long)]
    init_from: Option<PathBuf>,
    /// Allow resuming a frozen checkpoint.
    #[arg(long)]
    unfreeze: bool,
    /// 1, 2, 3 or all (curriculum)
    #[arg(long, default_value = "all")]
    stage: String,
    /// Epochs for a single-stage run.
    #[arg(long, default_value_t = 2)]
    epochs: u32,
    /// Epochs per curriculum phase for --stage all.
    #[arg(long, default_value_t = 1)]
    stage_epochs: u32,
    /// Effective batch size.
    #[arg(long, default_value_t = 16)]
    batch_size: usize,
    /// Micro batch; 0 = auto-tune downward on OOM.
    #[arg(long, default_value_t = 0)]
    micro_batch: usize,
    /// Gradient accumulation; 0 = batch_size / micro_batch.
    #[arg(long, default_value_t = 0)]
    grad_accum: usize,
    #[arg(long, default_value_t = 3e-4)]
    lr: f64,
    #[arg(long, default_value_t = 3e-5)]
    min_lr: f64,
    #[arg(long, default_value_t = 20)]
    warmup: u64,
    #[arg(long, default_value_t = 0.1)]
    weight_decay: f64,
    #[arg(long, default_value_t = 1.0)]
    max_grad_norm: f64,
    /// Steps per epoch; 0 covers each split once.
    #[arg(long, default_value_t = 0)]
    steps_per_epoch: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    resume: bool,
    #[arg(long, default_value = "./data_feeds")]
    data_dir: PathBuf,
    #[arg(long, default_value = "./checkpoints")]
    checkpoint_dir: PathBuf,
    /// Override context length.
    #[arg(long)]
    ctx: Option<usize>,
    /// Override aux loss coefficient.
    #[arg(long)]
    aux_coef: Option<f32>,
    /// Sampled generations printed per epoch (max 5).
    #[arg(long, default_value_t = 5)]
    samples: usize,
    /// Max problems per exact-match evaluation (0 = no limit). Generating a
    /// reply costs a full forward per byte on this model, so align uses a
    /// smaller dev slice for its rollback gate than SFT's 200-problem test.
    #[arg(long, default_value_t = 200)]
    eval_limit: usize,
}

#[derive(Args, Debug)]
struct ChatCli {
    /// Explicit checkpoint directory; default is the latest under --checkpoint-dir.
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    #[arg(long, default_value = "./checkpoints")]
    checkpoint_dir: PathBuf,
    #[arg(long, default_value_t = 0.8)]
    temperature: f64,
    #[arg(long, default_value_t = 0.95)]
    top_p: f64,
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    #[arg(long, default_value_t = 96)]
    max_new_tokens: usize,
    /// One-shot prompt instead of an interactive loop.
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long, default_value_t = 7)]
    seed: u64,
}

#[derive(Args, Debug)]
struct EvolveCli {
    /// Number of cycles (0 = run forever).
    #[arg(long, default_value_t = 3)]
    cycles: u32,
    /// Generate and score but do not save or train.
    #[arg(long)]
    dry_run: bool,
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    #[arg(long, default_value = "./checkpoints")]
    checkpoint_dir: PathBuf,
    #[arg(long, default_value = "./data_feeds")]
    data_dir: PathBuf,
    #[arg(long, default_value_t = 0.9)]
    temperature: f64,
    #[arg(long, default_value_t = 120)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = 8)]
    candidates: usize,
    #[arg(long, default_value_t = 32)]
    max_discoveries: usize,
    #[arg(long, default_value_t = 0.6)]
    max_ngram_overlap: f64,
    #[arg(long, default_value_t = 1.5)]
    min_entropy: f64,
    #[arg(long, default_value_t = 7.5)]
    max_entropy: f64,
    #[arg(long, default_value_t = 60.0)]
    max_perplexity: f64,
    #[arg(long, default_value_t = 40)]
    consolidate_steps: usize,
    #[arg(long, default_value_t = 1e-4)]
    consolidation_lr: f64,
    /// Roll back if dev CE worsens by more than this fraction.
    #[arg(long, default_value_t = 0.10)]
    rollback_ce_threshold: f64,
    /// Roll back if dev exact-match drops by more than this absolute fraction.
    #[arg(long, default_value_t = 0.02)]
    rollback_em_threshold: f64,
    /// Cap on unverifiable samples queued for human review.
    #[arg(long, default_value_t = 200)]
    max_review: usize,
    #[arg(long, default_value_t = 11)]
    seed: u64,
}

#[derive(Args, Debug)]
struct OverfitCli {
    #[arg(long, default_value_t = 8)]
    samples: usize,
    #[arg(long, default_value_t = 200)]
    steps: usize,
    #[arg(long, default_value_t = 1e-3)]
    lr: f64,
    #[arg(long, default_value = "./data_feeds")]
    data_dir: PathBuf,
}

#[derive(Args, Debug)]
struct AblateCli {
    /// Optimizer steps per variant.
    #[arg(long, default_value_t = 100)]
    steps: usize,
    /// Batch size per step (a single forward/backward).
    #[arg(long, default_value_t = 2)]
    batch_size: usize,
    /// Dev prompts used for exact-match (0 disables it).
    #[arg(long, default_value_t = 50)]
    eval_n: usize,
    #[arg(long, default_value = "./data_feeds")]
    data_dir: PathBuf,
    #[arg(long, default_value = "./ablation_report.md")]
    out: PathBuf,
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

#[derive(Args, Debug)]
struct EvalCli {    /// Explicit checkpoint directory; default is the latest under --checkpoint-dir.
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    #[arg(long, default_value = "./checkpoints")]
    checkpoint_dir: PathBuf,
    /// Number of arithmetic validation prompts to test.
    #[arg(long, default_value_t = 200)]
    n: usize,
    #[arg(long, default_value = "./data_feeds")]
    data_dir: PathBuf,
}

fn pick_device() -> Result<Device> {
    match std::env::var("BABY_MOE_DEVICE").as_deref() {
        Ok("cpu") => Ok(Device::Cpu),
        _ => Device::new_cuda(0).context(
            "CUDA device unavailable; this project targets the GPU. Set BABY_MOE_DEVICE=cpu \
             only for debugging.",
        ),
    }
}

fn run_chat(args: &ChatCli) -> Result<()> {
    let dev = pick_device()?;
    let path = checkpoint::resolve_final(&args.checkpoint_dir, args.checkpoint.as_deref())?;
    let loaded = checkpoint::load(&path, &dev)?;
    let cfg = loaded.model.config().clone();
    tracing::info!(
        "loaded {} (step {}, stored params {})",
        path.display(),
        loaded.meta.step,
        loaded.model.stored_params()
    );
    let opts = GenOpts {
        max_new_tokens: args.max_new_tokens.min(cfg.ctx.saturating_sub(16)),
        temperature: args.temperature,
        top_p: args.top_p,
        top_k: args.top_k,
    };
    let mut rng = baby_looped_moe::rng::Rng::new(args.seed);
    let mut history = String::new();

    let mut respond = |history: &mut String, user: &str| -> Result<()> {
        use std::io::Write;
        let prompt = format!("{history}User: {user}\nAI:");
        let tok = baby_looped_moe::tokenizer::ByteTokenizer::new();
        let ids = tok.encode(&prompt);
        print!("AI: ");
        std::io::stdout().flush().ok();
        let g = baby_looped_moe::infer::generate_stream(
            &loaded.model,
            &ids,
            &opts,
            &dev,
            &mut rng,
            |piece| {
                print!("{piece}");
                let _ = std::io::stdout().flush();
            },
        )?;
        println!();
        // stop at a new turn if the model keeps going
        let reply = g.text.split("\nUser:").next().unwrap_or("").trim_end().to_string();
        println!("{}", baby_looped_moe::infer::format_expert_table(&g.experts));
        history.push_str(&format!("User: {user}\nAI: {reply}\n"));
        // keep the rolling context within ctx bytes (drop whole old turns)
        while history.len() > cfg.ctx.saturating_sub(128) {
            if let Some(pos) = history.find("\nUser:") {
                history.drain(..=pos);
            } else {
                break;
            }
        }
        Ok(())
    };

    if let Some(p) = &args.prompt {
        return respond(&mut history, p);
    }

    println!("baby-moe chat. Ctrl-D to exit.");
    let stdin = std::io::stdin();
    loop {
        use std::io::{BufRead, Write};
        print!("You: ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            println!();
            break;
        }
        let user = line.trim();
        if user.is_empty() {
            continue;
        }
        if user == "/exit" || user == "/quit" {
            break;
        }
        respond(&mut history, user)?;
    }
    Ok(())
}

fn run_eval(args: &EvalCli) -> Result<()> {
    use baby_looped_moe::data::load_stage;
    let dev = pick_device()?;
    let path = checkpoint::resolve(&args.checkpoint_dir, args.checkpoint.as_deref())?;
    let loaded = checkpoint::load(&path, &dev)?;
    let cfg = loaded.meta.config.clone();
    let data = load_stage(&args.data_dir, 3, &cfg)?;
    let mut rng = baby_looped_moe::rng::Rng::new(123);
    let (correct, total) = baby_looped_moe::evaluate::exact_match(
        &loaded.model,
        &data.test,
        args.n,
        &dev,
        &mut rng,
    )?;
    println!(
        "checkpoint {} | step {} | FINAL TEST exact match {correct}/{total} = {:.1}%",
        path.display(),
        loaded.meta.step,
        100.0 * correct as f64 / total as f64
    );
    let (dcorrect, dtotal) = baby_looped_moe::evaluate::exact_match(
        &loaded.model,
        &data.val,
        data.val.len(),
        &dev,
        &mut rng,
    )?;
    println!(
        "dev exact match {dcorrect}/{dtotal} = {:.1}%",
        100.0 * dcorrect as f64 / dtotal as f64
    );
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,baby_looped_moe=info")),
        )
        .with_target(false)
        .init();
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Train(a) => {
            match a.phase.as_str() {
                "pretrain" => {
                    let dev = pick_device()?;
                    return train::run_pretrain(
                        &TrainArgs {
                            phase: a.phase.clone(),
                            init_from: a.init_from.clone(),
                            unfreeze: a.unfreeze,
                            stage: a.stage.clone(),
                            epochs: a.epochs,
                            stage_epochs: a.stage_epochs,
                            batch_size: a.batch_size,
                            micro_batch: a.micro_batch,
                            grad_accum: a.grad_accum,
                            lr: a.lr,
                            min_lr: a.min_lr,
                            warmup: a.warmup,
                            weight_decay: a.weight_decay,
                            max_grad_norm: a.max_grad_norm,
                            steps_per_epoch: a.steps_per_epoch,
                            seed: a.seed,
                            resume: a.resume,
                            data_dir: a.data_dir.clone(),
                            ckpt_dir: a.checkpoint_dir.clone(),
                            ctx: a.ctx,
                            aux_coef: a.aux_coef,
                            samples_per_epoch: a.samples,
                            eval_limit: a.eval_limit,
                        },
                        &dev,
                    );
                }
                "sft" => {
                    let dev = pick_device()?;
                    return train::run_sft(
                        &TrainArgs {
                            phase: a.phase.clone(),
                            init_from: a.init_from.clone(),
                            unfreeze: a.unfreeze,
                            stage: a.stage.clone(),
                            epochs: a.epochs,
                            stage_epochs: a.stage_epochs,
                            batch_size: a.batch_size,
                            micro_batch: a.micro_batch,
                            grad_accum: a.grad_accum,
                            lr: a.lr,
                            min_lr: a.min_lr,
                            warmup: a.warmup,
                            weight_decay: a.weight_decay,
                            max_grad_norm: a.max_grad_norm,
                            steps_per_epoch: a.steps_per_epoch,
                            seed: a.seed,
                            resume: a.resume,
                            data_dir: a.data_dir.clone(),
                            ckpt_dir: a.checkpoint_dir.clone(),
                            ctx: a.ctx,
                            aux_coef: a.aux_coef,
                            samples_per_epoch: a.samples,
                            eval_limit: a.eval_limit,
                        },
                        &dev,
                    );
                }
                "align" => {
                    let dev = pick_device()?;
                    return train::run_align(
                        &TrainArgs {
                            phase: a.phase.clone(),
                            init_from: a.init_from.clone(),
                            unfreeze: a.unfreeze,
                            stage: a.stage.clone(),
                            epochs: a.epochs,
                            stage_epochs: a.stage_epochs,
                            batch_size: a.batch_size,
                            micro_batch: a.micro_batch,
                            grad_accum: a.grad_accum,
                            lr: a.lr,
                            min_lr: a.min_lr,
                            warmup: a.warmup,
                            weight_decay: a.weight_decay,
                            max_grad_norm: a.max_grad_norm,
                            steps_per_epoch: a.steps_per_epoch,
                            seed: a.seed,
                            resume: a.resume,
                            data_dir: a.data_dir.clone(),
                            ckpt_dir: a.checkpoint_dir.clone(),
                            ctx: a.ctx,
                            aux_coef: a.aux_coef,
                            samples_per_epoch: a.samples,
                            eval_limit: a.eval_limit,
                        },
                        &dev,
                    );
                }
                _ => {}
            }
            let args = TrainArgs {
                phase: a.phase.clone(),
                init_from: a.init_from.clone(),
                unfreeze: a.unfreeze,
                stage: a.stage,
                epochs: a.epochs,
                stage_epochs: a.stage_epochs,
                batch_size: a.batch_size,
                micro_batch: a.micro_batch,
                grad_accum: a.grad_accum,
                lr: a.lr,
                min_lr: a.min_lr,
                warmup: a.warmup,
                weight_decay: a.weight_decay,
                max_grad_norm: a.max_grad_norm,
                steps_per_epoch: a.steps_per_epoch,
                seed: a.seed,
                resume: a.resume,
                data_dir: a.data_dir,
                ckpt_dir: a.checkpoint_dir,
                ctx: a.ctx,
                aux_coef: a.aux_coef,
                samples_per_epoch: a.samples,
                eval_limit: a.eval_limit,
            };
            train::run(args)
        }
        Cmd::Chat(a) => run_chat(&a),
        Cmd::Evolve(a) => {
            let args = EvolveArgs {
                cycles: a.cycles,
                dry_run: a.dry_run,
                checkpoint: a.checkpoint,
                checkpoint_dir: a.checkpoint_dir,
                data_dir: a.data_dir,
                temperature: a.temperature,
                max_new_tokens: a.max_new_tokens,
                candidates: a.candidates,
                max_discoveries: a.max_discoveries,
                max_ngram_overlap: a.max_ngram_overlap,
                min_entropy: a.min_entropy,
                max_entropy: a.max_entropy,
                max_perplexity: a.max_perplexity,
                consolidate_steps: a.consolidate_steps,
                consolidation_lr: a.consolidation_lr,
                rollback_ce_threshold: a.rollback_ce_threshold,
                rollback_em_threshold: a.rollback_em_threshold,
                max_review: a.max_review,
                seed: a.seed,
            };
            autogen::run(args)
        }
        Cmd::Overfit(a) => {
            let dev = pick_device()?;
            train::overfit(&a.data_dir, a.samples, a.steps, a.lr, &dev)
        }
        Cmd::Eval(a) => run_eval(&a),
        Cmd::Ablate(a) => {
            let args = baby_looped_moe::ablate::AblateArgs {
                steps: a.steps,
                batch_size: a.batch_size,
                eval_n: a.eval_n,
                data_dir: a.data_dir,
                out: a.out,
                seed: a.seed,
            };
            baby_looped_moe::ablate::run(args)
        }
    }
}
