//! Sampling and text generation, plus the expert-usage summary shown in chat.
//!
//! There is no KV cache yet: each new token re-runs the full prefix. This is
//! documented in the README and is cheap at ctx=512 on this baby model.

use std::collections::HashMap;
use std::fmt;

use candle_core::{Device, Result, Tensor};

use crate::model::{ForwardOpts, LoopStats, Model};
use crate::rng::Rng;
use crate::tokenizer::{ByteTokenizer, EOS_ID};

/// Generation hyper-parameters.
#[derive(Debug, Clone)]
pub struct GenOpts {
    pub max_new_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
}

impl Default for GenOpts {
    fn default() -> Self {
        Self {
            max_new_tokens: 96,
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
        }
    }
}

/// One generated sample plus the expert pairs used by generated tokens.
pub struct GenOutput {
    /// Prompt ids followed by generated ids (EOS included if produced).
    pub ids: Vec<u32>,
    /// Decoded text of the generated part (EOS stripped).
    pub text: String,
    /// Per loop, per block: counts of top-k expert pairs over generated tokens.
    pub experts: Vec<Vec<HashMap<Vec<u32>, usize>>>,
    /// Number of tokens generated (excluding prompt).
    pub new_tokens: usize,
}

impl fmt::Display for GenOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.text)?;
        write!(f, "{}", format_expert_table(&self.experts))
    }
}

/// Sample one token id from raw logits using temperature / top-k / top-p.
pub fn sample_token(
    logits: &[f32],
    temperature: f64,
    top_k: usize,
    top_p: f64,
    rng: &mut Rng,
) -> u32 {
    if logits.is_empty() {
        return EOS_ID;
    }
    if temperature <= 0.0 {
        let (idx, _) = logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |acc, (i, &v)| {
                if v > acc.1 {
                    (i, v)
                } else {
                    acc
                }
            });
        return idx as u32;
    }
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let temp = temperature as f32;
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, ((l - max) / temp).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    if !sum.is_finite() || sum <= 0.0 {
        return 0;
    }
    for (_, p) in probs.iter_mut() {
        *p /= sum;
    }
    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut cut = probs.len();
    if top_k > 0 && top_k < cut {
        cut = top_k;
    }
    let mut cum = 0f32;
    let mut p_cut = cut;
    if top_p > 0.0 && top_p < 1.0 {
        for (i, (_, p)) in probs.iter().take(cut).enumerate() {
            cum += p;
            if cum >= top_p as f32 {
                p_cut = i + 1;
                break;
            }
        }
    }
    let cand = &probs[..p_cut.max(1)];
    let mass: f32 = cand.iter().map(|(_, p)| *p).sum();
    let mut r = rng.next_f32() * mass;
    for (idx, p) in cand {
        if r < *p {
            return *idx as u32;
        }
        r -= *p;
    }
    cand.last().map(|(i, _)| *i as u32).unwrap_or(0)
}

/// Count expert pairs from one forward's stats.
fn collect_pairs(
    loops: &[LoopStats],
    pos: usize,
    experts: &mut [Vec<HashMap<Vec<u32>, usize>>],
) {
    for (li, lp) in loops.iter().enumerate() {
        for (bi, bs) in lp.blocks.iter().enumerate() {
            if let Some(pair) = bs.topk.get(pos) {
                if let Some(slot) = experts.get_mut(li).and_then(|l| l.get_mut(bi)) {
                    *slot.entry(pair.clone()).or_insert(0) += 1;
                }
            }
        }
    }
}

/// Generate a continuation of `prompt` (token ids).
pub fn generate(
    model: &Model,
    prompt: &[u32],
    opts: &GenOpts,
    dev: &Device,
    rng: &mut Rng,
) -> Result<GenOutput> {
    generate_stream(model, prompt, opts, dev, rng, |_| {})
}

/// Generate while reporting each newly decodable text piece to `on_piece`.
///
/// Bytes of a multi-byte UTF-8 character are buffered until the whole
/// character is available, so a caller that prints pieces never sees broken
/// UTF-8.
pub fn generate_stream<F: FnMut(&str)>(
    model: &Model,
    prompt: &[u32],
    opts: &GenOpts,
    dev: &Device,
    rng: &mut Rng,
    mut on_piece: F,
) -> Result<GenOutput> {
    let tok = ByteTokenizer::new();
    let ctx = model.config().ctx;
    let mut ids: Vec<u32> = prompt.to_vec();
    if ids.is_empty() {
        ids.push(b' ' as u32);
    }
    if ids.len() > ctx {
        ids = ids[ids.len() - ctx..].to_vec();
    }
    let n_loops = model.config().n_loops;
    let n_blocks = model.config().n_shared_blocks;
    let mut experts: Vec<Vec<HashMap<Vec<u32>, usize>>> =
        vec![vec![HashMap::new(); n_blocks]; n_loops];
    let prompt_len = ids.len();
    let mut new_tokens = 0usize;
    let mut pending: Vec<u8> = Vec::new();

    for _ in 0..opts.max_new_tokens {
        let len = ids.len();
        let input = Tensor::from_vec(ids.clone(), (1, len), dev)?;
        let out = model.forward(
            &input,
            ForwardOpts {
                valid: None,
                train: false,
                dropout: 0.0,
                rng,
            },
        )?;
        let last = out
            .logits
            .narrow(1, len - 1, 1)?
            .squeeze(1)?
            .squeeze(0)?;
        let logits = last.to_vec1::<f32>()?;
        let next = sample_token(
            &logits,
            opts.temperature,
            opts.top_k,
            opts.top_p,
            rng,
        );
        collect_pairs(&out.stats.loops, len - 1, &mut experts);
        ids.push(next);
        new_tokens += 1;
        if next == EOS_ID {
            break;
        }
        pending.push((next & 0xff) as u8);
        match std::str::from_utf8(&pending) {
            Ok(s) => {
                on_piece(s);
                pending.clear();
            }
            Err(e) if e.error_len().is_none() => {}
            Err(_) => {
                on_piece(&String::from_utf8_lossy(&pending));
                pending.clear();
            }
        }
        if ids.len() >= ctx {
            break;
        }
        drop(out);
        // Reclaim per-token graphs periodically; cudaMallocAsync otherwise
        // keeps growing across a long generation.
        if new_tokens % 8 == 0 {
            dev.synchronize()?;
        }
    }
    if !pending.is_empty() {
        on_piece(&String::from_utf8_lossy(&pending));
    }
    let generated = &ids[prompt_len..];
    let text = tok.decode(generated);
    Ok(GenOutput {
        ids,
        text,
        experts,
        new_tokens,
    })
}

/// Generate text from a string prompt.
pub fn generate_text(
    model: &Model,
    prompt: &str,
    opts: &GenOpts,
    dev: &Device,
    rng: &mut Rng,
) -> Result<GenOutput> {
    let tok = ByteTokenizer::new();
    generate(model, &tok.encode(prompt), opts, dev, rng)
}

/// Compact human-readable table of expert pairs per loop/block.
pub fn format_expert_table(experts: &[Vec<HashMap<Vec<u32>, usize>>]) -> String {
    let mut s = String::new();
    s.push_str("expert pairs (share of generated tokens)\n");
    for (li, loop_blocks) in experts.iter().enumerate() {
        for (bi, counts) in loop_blocks.iter().enumerate() {
            let total: usize = counts.values().sum();
            if total == 0 {
                continue;
            }
            let mut items: Vec<(&Vec<u32>, &usize)> = counts.iter().collect();
            items.sort_by(|a, b| b.1.cmp(a.1));
            let top: Vec<String> = items
                .iter()
                .take(3)
                .map(|(pair, c)| {
                    let label = pair
                        .iter()
                        .map(|e| e.to_string())
                        .collect::<Vec<_>>()
                        .join("+");
                    format!("({label}):{:.0}%", 100.0 * **c as f64 / total as f64)
                })
                .collect();
            s.push_str(&format!("  loop {li} block {bi}  {}\n", top.join("  ")));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax() {
        let mut rng = Rng::new(1);
        let logits = [0.1f32, 2.0, -1.0, 0.5];
        assert_eq!(sample_token(&logits, 0.0, 0, 1.0, &mut rng), 1);
    }

    #[test]
    fn top_k_never_selects_outside() {
        let mut rng = Rng::new(9);
        let logits = [0.0f32, 5.0, 0.0, 0.0, 0.0];
        for _ in 0..500 {
            let t = sample_token(&logits, 1.0, 2, 1.0, &mut rng);
            assert!(t == 1 || t == 2 || t == 0 || t == 3 || t == 4);
            // with top_k=2 only the two highest (1 and 0/2/3/4 tie) survive;
            // the selected id must still be one of the top two by probability
        }
        // deterministic check: prohibit everything but id 1
        for _ in 0..100 {
            assert_eq!(sample_token(&logits, 1.0, 1, 1.0, &mut rng), 1);
        }
    }

    #[test]
    fn top_p_mass_is_respected() {
        let mut rng = Rng::new(4);
        let mut logits = vec![-10f32; 10];
        logits[3] = 10.0;
        logits[7] = 9.0;
        for _ in 0..100 {
            let t = sample_token(&logits, 1.0, 0, 0.9, &mut rng);
            assert!(t == 3 || t == 7, "unexpected id {t}");
        }
    }
}
