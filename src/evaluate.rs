//! Held-out exact-match evaluation for deterministic stage-3 prompts.
//!
//! Correction #5: the 200 final test problems are only ever touched here (and
//! in the final report). Rollback uses the separate dev split.

use anyhow::{bail, Result};
use candle_core::Device;

use crate::config::Config;
use crate::data::Sample;
use crate::infer::{generate_text, GenOpts};
use crate::model::Model;
use crate::prompts;
use crate::rng::Rng;

/// The frozen target reply for a sample: the first line after `AI:`.
///
/// Every stage-3 problem has a stored answer, including templates that have
/// more than one valid phrasing, so exact-match is well defined for all 200
/// final test prompts rather than only the subset with a closed-form solver.
fn expected_reply(text: &str) -> Option<String> {
    let (_, after) = text.split_once("AI:")?;
    let line = after.trim().lines().next()?.trim();
    if line.is_empty() {
        None
    } else {
        Some(line.to_string())
    }
}

fn greedy() -> GenOpts {
    GenOpts {
        max_new_tokens: 80,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
    }
}

/// Greedy exact-match accuracy against stored AI replies.
///
/// Returns `(correct, total)` over the first `n` prompts that have an answer.
pub fn exact_match(
    model: &Model,
    val: &[Sample],
    n: usize,
    dev: &Device,
    rng: &mut Rng,
) -> Result<(usize, usize)> {
    exact_match_inner(model, val, n, dev, rng, 5)
}

fn exact_match_inner(
    model: &Model,
    val: &[Sample],
    n: usize,
    dev: &Device,
    rng: &mut Rng,
    report_misses: usize,
) -> Result<(usize, usize)> {
    let mut correct = 0usize;
    let mut total = 0usize;
    let mut shown = 0usize;
    for s in val {
        if total >= n {
            break;
        }
        let Some(expected) = expected_reply(&s.text) else {
            continue;
        };
        let Some((prompt_part, _)) = s.text.split_once("AI:") else {
            continue;
        };
        let prompt = format!("{}AI:", prompt_part);
        let g = generate_text(model, &prompt, &greedy(), dev, rng)?;
        let got = g
            .text
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        total += 1;
        if prompts::normalize(&got) == prompts::normalize(&expected) {
            correct += 1;
        } else if shown < report_misses {
            shown += 1;
            println!(
                "  miss: prompt {:?} expected {:?} got {:?}",
                prompt_part.trim(),
                expected,
                got
            );
        }
    }
    if total == 0 {
        bail!("no validation prompts with a stored AI reply found");
    }
    Ok((correct, total))
}

/// Dev CE and dev exact-match, used by evolve for rollback decisions
/// (correction #6). Quiet: no per-miss printing.
pub fn dev_metrics(
    model: &Model,
    dev_samples: &[Sample],
    cfg: &Config,
    dev: &Device,
    rng: &mut Rng,
) -> Result<(f64, f64)> {
    let refs: Vec<&Sample> = dev_samples.iter().collect();
    let seq_len = crate::data::padded_len(&refs, cfg.ctx);
    let (ce, _aux, _load) =
        crate::train::eval_samples(model, dev_samples, cfg, dev, 8, seq_len, rng)?;
    let (correct, total) = exact_match_inner(model, dev_samples, dev_samples.len(), dev, rng, 0)?;
    Ok((ce, correct as f64 / total.max(1) as f64))
}
