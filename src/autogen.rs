//! Autonomous "evolve" loop.
//!
//! Corrections applied here:
//! - #3 only samples that pass a deterministic verifier are trained on;
//!   unverifiable samples go to a human-review queue instead.
//! - #4 prompts are created from Rust arithmetic templates.
//! - #5 stage-3 dev/test problems are excluded from training and discoveries.
//! - #6 rollback triggers if dev CE *or* dev exact-match regresses.
//! - #7 expert diversity is logged, never used as an acceptance gate.
//! - #8 novelty is checked only after correctness, and every gate reports a
//!   rejection count so the threshold can be tuned.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use candle_core::Device;
use serde::Serialize;

use crate::checkpoint;
use crate::config::Config;
use crate::data::{self, build_batch, load_stage, Sample};
use crate::evaluate::dev_metrics;
use crate::infer::{generate_text, GenOpts};
use crate::loss::forward_loss;
use crate::model::Model;
use crate::optim::AdamW;
use crate::prompts::{self, Problem};
use crate::rng::Rng;
use crate::tokenizer::ByteTokenizer;
use crate::verify::{self, Verdict};

/// CLI options for `evolve`.
#[derive(Debug, Clone)]
pub struct EvolveArgs {
    pub cycles: u32,
    pub dry_run: bool,
    pub checkpoint: Option<PathBuf>,
    pub checkpoint_dir: PathBuf,
    pub data_dir: PathBuf,
    pub temperature: f64,
    pub max_new_tokens: usize,
    pub candidates: usize,
    pub max_discoveries: usize,
    pub max_ngram_overlap: f64,
    pub min_entropy: f64,
    pub max_entropy: f64,
    pub max_perplexity: f64,
    pub consolidate_steps: usize,
    pub consolidation_lr: f64,
    /// Roll back if dev CE grows by more than this fraction.
    pub rollback_ce_threshold: f64,
    /// Roll back if dev exact-match drops by more than this absolute amount.
    pub rollback_em_threshold: f64,
    /// Cap on queued unverifiable samples awaiting human review.
    pub max_review: usize,
    pub seed: u64,
}

/// Metadata persisted per accepted (verified) discovery.
#[derive(Debug, Serialize)]
struct DiscoveryMeta {
    cycle: u32,
    score: f64,
    entropy: f64,
    perplexity: f64,
    expert_diversity: usize,
    ngram_overlap: f64,
    hash: String,
    text_bytes: usize,
    verified: bool,
}

struct Accepted {
    text: String,
    entropy: f64,
    perplexity: f64,
    diversity: usize,
    overlap: f64,
}

/// Per-gate rejection counters (correction #8).
#[derive(Debug, Default, Clone, Serialize)]
struct GateCounts {
    duplicate: usize,
    format: usize,
    unverifiable: usize,
    incorrect: usize,
    entropy: usize,
    repetition: usize,
    perplexity: usize,
    protected: usize,
    novelty: usize,
    accepted: usize,
}

impl GateCounts {
    fn total_rejected(&self) -> usize {
        self.duplicate
            + self.format
            + self.unverifiable
            + self.incorrect
            + self.entropy
            + self.repetition
            + self.perplexity
            + self.protected
            + self.novelty
    }

    fn merge(&mut self, other: &GateCounts) {
        self.duplicate += other.duplicate;
        self.format += other.format;
        self.unverifiable += other.unverifiable;
        self.incorrect += other.incorrect;
        self.entropy += other.entropy;
        self.repetition += other.repetition;
        self.perplexity += other.perplexity;
        self.protected += other.protected;
        self.novelty += other.novelty;
        self.accepted += other.accepted;
    }
}

impl std::fmt::Display for GateCounts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "accepted={} rejected={} [dup={} format={} unverifiable={} incorrect={} \
             entropy={} repetition={} perplexity={} protected={} novelty={}]",
            self.accepted,
            self.total_rejected(),
            self.duplicate,
            self.format,
            self.unverifiable,
            self.incorrect,
            self.entropy,
            self.repetition,
            self.perplexity,
            self.protected,
            self.novelty
        )
    }
}

/// Shared references needed while gating one candidate.
struct GateCtx<'a> {
    model: &'a Model,
    cfg: &'a Config,
    dev: &'a Device,
    seen_ngrams: &'a HashSet<u64>,
    protected_keys: &'a HashSet<String>,
    args: &'a EvolveArgs,
}

/// Shared references needed for a consolidation pass.
struct ConsolidateCtx<'a> {
    real: &'a [Sample],
    discoveries: &'a [Sample],
    args: &'a EvolveArgs,
    cfg: &'a Config,
    dev: &'a Device,
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub(crate) fn ngram_hashes(bytes: &[u8], n: usize) -> HashSet<u64> {
    let mut out = HashSet::new();
    if bytes.len() < n {
        return out;
    }
    for w in bytes.windows(n) {
        out.insert(fnv(w));
    }
    out
}

/// Shannon entropy of the byte distribution (bits/byte).
pub(crate) fn byte_entropy(bytes: &[u8]) -> f64 {
    if bytes.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; 256];
    for b in bytes {
        counts[*b as usize] += 1;
    }
    let n = bytes.len() as f64;
    counts
        .iter()
        .filter(|c| **c > 0)
        .map(|c| {
            let p = *c as f64 / n;
            -p * p.log2()
        })
        .sum()
}

/// Reject degenerate repetition (long runs or a 4-gram repeated too often).
pub(crate) fn has_repetition_loop(bytes: &[u8]) -> bool {
    let mut run = 1usize;
    for w in bytes.windows(2) {
        if w[0] == w[1] {
            run += 1;
            if run > 8 {
                return true;
            }
        } else {
            run = 1;
        }
    }
    let mut counts: HashMap<u64, usize> = HashMap::new();
    for w in bytes.windows(4) {
        let c = counts.entry(fnv(w)).or_insert(0);
        *c += 1;
        if *c > 6 {
            return true;
        }
    }
    false
}

/// Split a candidate into the prompt it answered and its reply.
pub(crate) fn split_candidate(text: &str) -> Option<(String, String)> {
    let body = text.trim();
    let ai = body.find("AI:")?;
    let user = body.find("User:")?;
    if ai <= user {
        return None;
    }
    let reply = body[ai + 3..].trim();
    if reply.is_empty() {
        return None;
    }
    if reply.contains("User:") {
        return None;
    }
    if reply.bytes().any(|b| b == 0 || (b < 0x09) || (b > 0x0d && b < 0x20)) {
        return None;
    }
    Some((body[..ai].to_string(), reply.to_string()))
}

fn perplexity(
    model: &Model,
    text: &str,
    cfg: &Config,
    dev: &Device,
    rng: &mut Rng,
) -> Result<f64> {
    let tok = ByteTokenizer::new();
    let s = Sample::encode(text, &tok, false);
    let batch = build_batch(&[&s], cfg.ctx, dev)?;
    let terms = forward_loss(model, &batch, cfg, false, 1.0, rng)?;
    let ce = terms.ce;
    drop(terms);
    drop(batch);
    dev.synchronize()?;
    Ok((ce as f64).exp())
}

/// Count distinct top-k expert pairs observed for one generation.
fn expert_diversity(experts: &[Vec<HashMap<Vec<u32>, usize>>]) -> usize {
    let mut pairs: HashSet<&Vec<u32>> = HashSet::new();
    for lb in experts {
        for counts in lb {
            for pair in counts.keys() {
                pairs.insert(pair);
            }
        }
    }
    pairs.len()
}

/// Load open-ended prompts from the *training* splits only (stage 1 and 2),
/// so none of the protected stage-3 dev/test problems can be used.
fn load_file_prompts(data_dir: &Path, cfg: &Config) -> Vec<String> {
    let mut out = Vec::new();
    for stage in [1u8, 2] {
        if let Ok(d) = load_stage(data_dir, stage, cfg) {
            for s in &d.train {
                if let Some(q) = prompts::extract_question(&s.text) {
                    out.push(q.to_string());
                }
            }
        }
    }
    out
}

/// Gate one verified candidate (corrections #8 and #7).
fn gate_after_verification(
    text: &str,
    reply: &str,
    experts: &[Vec<HashMap<Vec<u32>, usize>>],
    ctx: &GateCtx<'_>,
    rng: &mut Rng,
    counts: &mut GateCounts,
) -> Result<Option<Accepted>> {
    let GateCtx {
        model,
        cfg,
        dev,
        seen_ngrams,
        protected_keys,
        args,
    } = ctx;
    let bytes = reply.as_bytes();

    // #5: never discover a protected dev/test problem.
    if let Some(question) = prompts::extract_question(text) {
        if protected_keys.contains(&prompts::normalize(question)) {
            counts.protected += 1;
            return Ok(None);
        }
    }

    let entropy = byte_entropy(bytes);
    if entropy < args.min_entropy || entropy > args.max_entropy {
        counts.entropy += 1;
        return Ok(None);
    }
    if has_repetition_loop(bytes) {
        counts.repetition += 1;
        return Ok(None);
    }
    let ppl = perplexity(model, text, cfg, dev, rng)?;
    if !ppl.is_finite() || ppl > args.max_perplexity {
        counts.perplexity += 1;
        return Ok(None);
    }
    // #8: novelty is only evaluated after correctness (done by the caller).
    let cand_ngrams = ngram_hashes(bytes, 8);
    let overlap = if cand_ngrams.is_empty() {
        1.0
    } else {
        cand_ngrams.iter().filter(|h| seen_ngrams.contains(h)).count() as f64
            / cand_ngrams.len() as f64
    };
    if overlap >= args.max_ngram_overlap {
        counts.novelty += 1;
        return Ok(None);
    }

    // #7: diversity is logged only.
    let diversity = expert_diversity(experts);
    Ok(Some(Accepted {
        text: text.trim().to_string(),
        entropy,
        perplexity: ppl,
        diversity,
        overlap,
    }))
}

fn load_existing_hashes(data_dir: &Path) -> HashSet<u64> {
    let mut out = HashSet::new();
    let meta = data_dir.join("auto_generated/discovered_meta.jsonl");
    if let Ok(text) = std::fs::read_to_string(meta) {
        for line in text.lines() {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                if let Some(h) = v.get("hash").and_then(|h| h.as_str()) {
                    if let Ok(n) = u64::from_str_radix(h, 16) {
                        out.insert(n);
                    }
                }
            }
        }
    }
    out
}

fn consolidate(
    model: &mut Model,
    optim: &mut AdamW,
    ctx: &ConsolidateCtx<'_>,
    rng: &mut Rng,
) -> Result<()> {
    let ConsolidateCtx {
        real,
        discoveries,
        args,
        cfg,
        dev,
    } = ctx;
    let bs = 8usize;
    let n_disc = (bs * 3 / 10).max(1); // <= 30% discoveries => >= 70% real
    let n_real = bs - n_disc;
    let old_lr = optim.lr();
    optim.set_lr(args.consolidation_lr);
    let all: Vec<&Sample> = real.iter().chain(discoveries.iter()).collect();
    let phase_t = crate::data::padded_len(&all, cfg.ctx);
    for step in 0..args.consolidate_steps {
        let mut picked: Vec<&Sample> = Vec::with_capacity(bs);
        for _ in 0..n_real {
            if !real.is_empty() {
                picked.push(&real[rng.gen_range(real.len())]);
            }
        }
        for _ in 0..n_disc {
            if !discoveries.is_empty() {
                picked.push(&discoveries[rng.gen_range(discoveries.len())]);
            }
        }
        if picked.is_empty() {
            break;
        }
        let batch = crate::data::build_batch_fixed(&picked, phase_t, dev)?;
        let terms = forward_loss(model, &batch, cfg, true, 1.0, rng)?;
        let grads = optim.keep_param_grads(terms.total.backward()?);
        optim.step(&grads)?;
        drop(grads);
        dev.synchronize()?;
        if step % 10 == 0 || step + 1 == args.consolidate_steps {
            tracing::info!(
                "consolidate step {}/{} ce={:.4} (real {} / discoveries {})",
                step + 1,
                args.consolidate_steps,
                terms.ce,
                n_real,
                n_disc
            );
        }
    }
    optim.set_lr(old_lr);
    Ok(())
}

/// Append an unverifiable candidate to the human-review queue (capped).
fn queue_for_review(
    args: &EvolveArgs,
    text: &str,
    cycle: u32,
    reason: &str,
    review_written: &mut usize,
) -> Result<()> {
    if args.dry_run || *review_written >= args.max_review {
        return Ok(());
    }
    let out_dir = args.data_dir.join("auto_generated");
    std::fs::create_dir_all(&out_dir)?;
    let txt = out_dir.join("review_queue.txt");
    let meta = out_dir.join("review_meta.jsonl");
    let current = std::fs::metadata(&txt).map(|m| m.len()).unwrap_or(0);
    if current + text.len() as u64 > 1024 * 1024 {
        tracing::warn!("review queue reached 1 MiB; not saving more");
        return Ok(());
    }
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&txt)?;
    f.write_all(text.as_bytes())?;
    f.write_all(b"\n\n")?;
    let entry = serde_json::json!({
        "cycle": cycle,
        "reason": reason,
        "hash": format!("{:016x}", fnv(text.as_bytes())),
        "text_bytes": text.len(),
    });
    let mut mf = std::fs::OpenOptions::new().create(true).append(true).open(&meta)?;
    mf.write_all(serde_json::to_string(&entry)?.as_bytes())?;
    mf.write_all(b"\n")?;
    *review_written += 1;
    Ok(())
}

/// Run the evolve loop.
pub fn run(args: EvolveArgs) -> Result<()> {
    let dev = match std::env::var("BABY_MOE_DEVICE").as_deref() {
        Ok("cpu") => Device::Cpu,
        _ => Device::new_cuda(0).context("CUDA device unavailable for evolve mode")?,
    };
    let path = checkpoint::resolve(&args.checkpoint_dir, args.checkpoint.as_deref())?;
    let loaded = checkpoint::load(&path, &dev)?;
    let mut model = loaded.model;
    let mut optim = loaded.optim;
    let mut meta = loaded.meta;
    let cfg = meta.config.clone();
    let mut rng = Rng::new(args.seed ^ meta.rng_state);
    let bt = ByteTokenizer::new();

    // Stage-3 split: train only from `.train`; `.val` is dev, `.test` untouched.
    let data3 = load_stage(&args.data_dir, 3, &cfg)?;
    if data3.val.is_empty() || data3.test.is_empty() {
        bail!("stage-3 dev/test splits are empty (need >= 400 unique problems)");
    }
    let protected_keys = data::stage3_protected_keys(&args.data_dir, &cfg)?;
    let dev_set = data3.val.clone();
    let mut real_data = data3.train.clone();
    if let Ok(d1) = load_stage(&args.data_dir, 1, &cfg) {
        real_data.extend(d1.train);
    }
    let mut rng2 = Rng::new(args.seed ^ 0xD15C0);
    rng2.shuffle(&mut real_data);
    real_data.truncate(4000);

    // Seen 8-grams for the novelty gate: training text + previous discoveries.
    let mut seen: HashSet<u64> = HashSet::new();
    for s in &real_data {
        seen.extend(ngram_hashes(s.text.as_bytes(), 8));
    }
    for s in &data3.val {
        seen.extend(ngram_hashes(s.text.as_bytes(), 8));
    }
    let out_dir = args.data_dir.join("auto_generated");
    let txt_path = out_dir.join("discovered_patterns.txt");
    let meta_path = out_dir.join("discovered_meta.jsonl");
    let stats_path = out_dir.join("evolve_stats.jsonl");
    if !args.dry_run {
        std::fs::create_dir_all(&out_dir)?;
    }
    if let Ok(t) = std::fs::read_to_string(&txt_path) {
        seen.extend(ngram_hashes(t.as_bytes(), 8));
    }
    let mut hashes = load_existing_hashes(&args.data_dir);
    let mut total_saved = 0usize;
    let mut review_written = 0usize;
    let mut cumulative = GateCounts::default();

    let file_prompts = load_file_prompts(&args.data_dir, &cfg);
    if file_prompts.is_empty() {
        tracing::warn!("no open-ended training prompts found; using arithmetic only");
    }

    let total_cycles = if args.cycles == 0 {
        if args.dry_run {
            1
        } else {
            u32::MAX
        }
    } else {
        args.cycles
    };
    for cycle in 0..total_cycles {
        let mut cycle_counts = GateCounts::default();
        let mut accepted: Vec<Accepted> = Vec::new();
        let per_cycle_cap = 4usize;

        for c in 0..args.candidates {
            // #4: mostly Rust arithmetic templates, plus some open-ended
            // prompts whose output can only be *queued for review*.
            let use_arithmetic = file_prompts.is_empty() || rng.next_f32() < 0.7;
            let (base, question) = if use_arithmetic {
                let p: Problem = prompts::generate_any(&mut rng);
                (p.prompt(), p.question.clone())
            } else {
                let q = &file_prompts[rng.gen_range(file_prompts.len())];
                (format!("User: {q}\nAI:"), q.clone())
            };
            let jitter = 0.85 + 0.30 * (rng.next_f32() as f64);
            let temp = (args.temperature * jitter).clamp(0.05, 2.0);
            let opts = GenOpts {
                max_new_tokens: args.max_new_tokens,
                temperature: temp,
                top_p: 0.95,
                top_k: 40,
            };
            let g = generate_text(&model, &base, &opts, &dev, &mut rng)?;
            let text = format!("User: {question}\nAI: {}", g.text.trim());
            let h = fnv(text.as_bytes());
            if hashes.contains(&h) {
                cycle_counts.duplicate += 1;
                continue;
            }
            let Some((_prompt, reply)) = split_candidate(&text) else {
                cycle_counts.format += 1;
                continue;
            };

            // #3 + #8: correctness is checked *before* novelty/other gates.
            let verdict = verify::verify(&question, &reply);
            match verdict.verdict {
                Verdict::Unverifiable => {
                    cycle_counts.unverifiable += 1;
                    queue_for_review(&args, &text, cycle, "unverifiable", &mut review_written)?;
                    continue;
                }
                Verdict::Incorrect => {
                    cycle_counts.incorrect += 1;
                    tracing::debug!(
                        "cand {c}: incorrect (expected {:?}, got {:?})",
                        verdict.expected.as_deref().unwrap_or(""),
                        reply.lines().next().unwrap_or("")
                    );
                    continue;
                }
                Verdict::Correct => {}
            }

            let gated = gate_after_verification(
                &text,
                &reply,
                &g.experts,
                &GateCtx {
                    model: &model,
                    cfg: &cfg,
                    dev: &dev,
                    seen_ngrams: &seen,
                    protected_keys: &protected_keys,
                    args: &args,
                },
                &mut rng,
                &mut cycle_counts,
            )?;
            if let Some(a) = gated {
                tracing::info!(
                    "cycle {cycle} cand {c}: ACCEPT ppl={:.1} H={:.2} diversity={} overlap={:.2}",
                    a.perplexity,
                    a.entropy,
                    a.diversity,
                    a.overlap
                );
                hashes.insert(h);
                cycle_counts.accepted += 1;
                accepted.push(a);
            }
            if accepted.len() >= per_cycle_cap || total_saved >= args.max_discoveries {
                break;
            }
        }

        tracing::info!("cycle {cycle} gates: {cycle_counts}");
        cumulative.merge(&cycle_counts);
        if !args.dry_run {
            let line = serde_json::json!({
                "cycle": cycle,
                "accepted": cycle_counts.accepted,
                "rejected": cycle_counts.total_rejected(),
                "gates": cycle_counts,
                "review_written": review_written,
            });
            let mut sf = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&stats_path)?;
            sf.write_all(serde_json::to_string(&line)?.as_bytes())?;
            sf.write_all(b"\n")?;
        }

        if args.dry_run {
            println!("[dry-run] cycle {cycle}: {} accepted", accepted.len());
            for a in &accepted {
                println!(
                    "  ppl={:.1} H={:.2} diversity={} overlap={:.2}\n  {}",
                    a.perplexity,
                    a.entropy,
                    a.diversity,
                    a.overlap,
                    a.text.replace('\n', " ")
                );
            }
            continue;
        }
        if accepted.is_empty() {
            tracing::info!("cycle {cycle}: nothing accepted");
            continue;
        }

        // Save verified discoveries (respecting the discovery and file caps).
        let mut txt_append = String::new();
        let mut meta_append = String::new();
        let mut saved_this_cycle = 0usize;
        for a in &accepted {
            if total_saved >= args.max_discoveries {
                break;
            }
            let h = fnv(a.text.as_bytes());
            let m = DiscoveryMeta {
                cycle,
                score: a.diversity as f64 / (1.0 + a.perplexity) + a.entropy - a.overlap,
                entropy: a.entropy,
                perplexity: a.perplexity,
                expert_diversity: a.diversity,
                ngram_overlap: a.overlap,
                hash: format!("{h:016x}"),
                text_bytes: a.text.len(),
                verified: true,
            };
            txt_append.push_str(&a.text);
            txt_append.push_str("\n\n");
            meta_append.push_str(&serde_json::to_string(&m)?);
            meta_append.push('\n');
            seen.extend(ngram_hashes(a.text.as_bytes(), 8));
            total_saved += 1;
            saved_this_cycle += 1;
        }
        let cur_txt = std::fs::metadata(&txt_path).map(|m| m.len()).unwrap_or(0);
        if cur_txt + txt_append.len() as u64 > 2 * 1024 * 1024 {
            tracing::warn!("discovery file would exceed 2 MiB; stopping saves");
            break;
        }
        {
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&txt_path)?;
            f.write_all(txt_append.as_bytes())?;
            let mut mf = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&meta_path)?;
            mf.write_all(meta_append.as_bytes())?;
        }
        tracing::info!(
            "cycle {cycle}: saved {saved_this_cycle} verified discoveries ({total_saved} total)"
        );

        // #6: roll back on dev CE *or* dev exact-match regression.
        let disc_samples: Vec<Sample> = accepted
            .iter()
            .map(|a| Sample::encode(&a.text, &bt, true))
            .collect();
        let (before_ce, before_em) = dev_metrics(&model, &dev_set, &cfg, &dev, &mut rng)?;
        let pre_dir = checkpoint::save(
            &args.checkpoint_dir,
            "pre-consolidate",
            &model,
            &optim,
            &meta,
        )?;
        consolidate(
            &mut model,
            &mut optim,
            &ConsolidateCtx {
                real: &real_data,
                discoveries: &disc_samples,
                args: &args,
                cfg: &cfg,
                dev: &dev,
            },
            &mut rng,
        )?;
        let (after_ce, after_em) = dev_metrics(&model, &dev_set, &cfg, &dev, &mut rng)?;
        tracing::info!(
            "dev CE before={before_ce:.4} after={after_ce:.4} | dev EM before={:.1}% after={:.1}%",
            100.0 * before_em,
            100.0 * after_em
        );
        let ce_limit = before_ce * (1.0 + args.rollback_ce_threshold);
        let em_floor = before_em - args.rollback_em_threshold;
        if after_ce > ce_limit || after_em < em_floor {
            tracing::warn!(
                "dev regression (CE {after_ce:.4} > {ce_limit:.4} or EM {after_em:.3} < {em_floor:.3}); rolling back"
            );
            let restored = checkpoint::load(&pre_dir, &dev)?;
            model = restored.model;
            optim = restored.optim;
            meta = restored.meta;
        } else {
            meta.step += args.consolidate_steps as u64;
            meta.rng_state = rng.state();
            meta.history.push(crate::checkpoint::EpochLog {
                epoch: meta.epoch + cycle + 1,
                phase: format!("evolve-{cycle}"),
                train_ce: f64::NAN,
                val_ce: after_ce,
                val_ce_by_stage: vec![(3, after_ce)],
                aux: f64::NAN,
                lr: args.consolidation_lr,
                grad_norm: f64::NAN,
                tokens_per_sec: f64::NAN,
                expert_load: Vec::new(),
                step: meta.step,
            });
            let saved = checkpoint::save(
                &args.checkpoint_dir,
                &format!("ckpt-{:08}", meta.step),
                &model,
                &optim,
                &meta,
            )?;
            tracing::info!("consolidated checkpoint: {}", saved.display());
            checkpoint::prune(&args.checkpoint_dir, 3, None)?;
        }
        if total_saved >= args.max_discoveries {
            tracing::info!("reached --max-discoveries {total_saved}; stopping");
            break;
        }
    }
    tracing::info!("evolve summary: {}", cumulative);
    Ok(())
}
