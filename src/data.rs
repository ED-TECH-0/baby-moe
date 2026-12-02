//! Dataset loading, byte encoding, reply-only loss masking, and batch assembly.
//!
//! Samples live in `data_feeds/*.txt` as `User: ...\nAI: ...` blocks separated
//! by a blank line. Stages 1 and 2 use a deterministic 5% validation split.
//! Stage 3 is split *by normalized unique problem* into disjoint train/dev/test
//! groups (correction #5): 200 problems are the untouched final test set and
//! another 200 form the dev set used for rollback decisions. Neither ever
//! appears in training or in generated discoveries.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use candle_core::{Device, Tensor};

use crate::config::Config;
use crate::prompts;
use crate::rng::Rng;
use crate::tokenizer::{ByteTokenizer, EOS_ID};

/// Number of unique stage-3 problems reserved for the final test set.
pub const STAGE3_TEST_PROBLEMS: usize = 200;
/// Number of unique stage-3 problems reserved for development / rollback.
pub const STAGE3_DEV_PROBLEMS: usize = 200;

/// One encoded sample: byte ids with a trailing EOS, plus a per-token loss mask.
#[derive(Debug, Clone)]
pub struct Sample {
    /// Byte ids followed by EOS.
    pub tokens: Vec<u32>,
    /// 1 where the token should contribute to cross-entropy, else 0.
    pub loss_mask: Vec<u8>,
    /// Original text (kept for evolve/self-training inspection).
    pub text: String,
}

impl Sample {
    /// Encode one block of text into a training sample.
    pub fn encode(text: &str, tok: &ByteTokenizer, mask_user_tokens: bool) -> Self {
        let bytes = text.as_bytes();
        let mut tokens = tok.encode_bytes(bytes);
        let mut loss_mask = if mask_user_tokens {
            reply_span_mask(bytes)
        } else {
            vec![1u8; bytes.len()]
        };
        tokens.push(EOS_ID);
        loss_mask.push(1);
        Self {
            tokens,
            loss_mask,
            text: text.to_string(),
        }
    }

    /// Number of supervised (reply) tokens.
    pub fn supervised_tokens(&self) -> usize {
        self.loss_mask.iter().filter(|&&m| m == 1).count()
    }
}

/// Mark bytes that belong to assistant replies (after `AI:` until the next
/// `User:` line or end of sample). Prefix labels `AI: ` and `User: ` are masked.
pub fn reply_span_mask(bytes: &[u8]) -> Vec<u8> {
    let mut mask = vec![0u8; bytes.len()];
    let mut in_reply = false;
    let mut at_line_start = true;
    let mut i = 0;
    while i < bytes.len() {
        if at_line_start {
            if bytes[i..].starts_with(b"AI:") {
                in_reply = true;
                i += 3;
                if i < bytes.len() && bytes[i] == b' ' {
                    i += 1;
                }
                at_line_start = false;
                continue;
            }
            if bytes[i..].starts_with(b"User:") {
                in_reply = false;
                i += 5;
                at_line_start = false;
                continue;
            }
        }
        if in_reply {
            mask[i] = 1;
        }
        at_line_start = bytes[i] == b'\n';
        i += 1;
    }
    mask
}

/// Deterministic split: every 20th sample (5%) goes to validation.
pub fn split_train_val(samples: Vec<Sample>) -> (Vec<Sample>, Vec<Sample>) {
    let mut train = Vec::with_capacity(samples.len());
    let mut val = Vec::new();
    for (idx, s) in samples.into_iter().enumerate() {
        if idx % 20 == 0 {
            val.push(s);
        } else {
            train.push(s);
        }
    }
    (train, val)
}

/// FNV-1a, used only to give the stage-3 split a data-independent order.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Normalized question key: the identity used to keep a problem in exactly one
/// of train/dev/test.
pub fn problem_key(sample: &Sample) -> String {
    let question = prompts::extract_question(&sample.text).unwrap_or(&sample.text);
    prompts::normalize(question)
}

/// Split stage 3 by normalized unique problem (correction #5).
///
/// Duplicate problems collapse to one representative, then a deterministic
/// order (hash of the normalized question, tie-broken by the key) assigns the
/// first `STAGE3_TEST_PROBLEMS` keys to test, the next `STAGE3_DEV_PROBLEMS` to
/// dev and everything else to train.
pub fn split_stage3(samples: Vec<Sample>) -> (Vec<Sample>, Vec<Sample>, Vec<Sample>) {
    let mut by_key: BTreeMap<String, Sample> = BTreeMap::new();
    for s in samples {
        by_key.entry(problem_key(&s)).or_insert(s);
    }
    let mut ordered: Vec<(u64, String, Sample)> = by_key
        .into_iter()
        .map(|(key, sample)| (fnv1a(key.as_bytes()), key, sample))
        .collect();
    ordered.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));

    let mut test = Vec::with_capacity(STAGE3_TEST_PROBLEMS);
    let mut dev = Vec::with_capacity(STAGE3_DEV_PROBLEMS);
    let mut train = Vec::new();
    for (_, _, sample) in ordered {
        if test.len() < STAGE3_TEST_PROBLEMS {
            test.push(sample);
        } else if dev.len() < STAGE3_DEV_PROBLEMS {
            dev.push(sample);
        } else {
            train.push(sample);
        }
    }
    (train, dev, test)
}

/// Normalized stage-3 dev + test keys. Discoveries must not collide with these.
pub fn stage3_protected_keys(root: &Path, cfg: &Config) -> Result<HashSet<String>> {
    let data = load_stage(root, 3, cfg)?;
    Ok(data
        .val
        .iter()
        .chain(data.test.iter())
        .map(problem_key)
        .collect())
}

/// Data for one curriculum stage.
#[derive(Debug, Default)]
pub struct StageData {
    pub train: Vec<Sample>,
    /// Validation / dev split (rollback decisions use the stage-3 dev split).
    pub val: Vec<Sample>,
    /// Untouched final test split (stage 3 only).
    pub test: Vec<Sample>,
}

/// Path of a stage file inside `data_feeds/`.
pub fn stage_path(root: &Path, stage: u8) -> PathBuf {
    root.join(match stage {
        1 => "stage1_basic.txt",
        2 => "stage2_context.txt",
        3 => "stage3_logic.txt",
        _ => unreachable!("stage is validated by the CLI"),
    })
}

/// Load and encode one stage from disk.
///
/// Besides `stageN_*.txt`, stages 1 and 2 also read an optional
/// `stageN_distill.txt` produced by `data_feeds/fetch_distill.py`. Stage 3 is
/// deliberately excluded: the locked dev/test split must stay comparable.
pub fn load_stage(root: &Path, stage: u8, cfg: &Config) -> Result<StageData> {
    let path = stage_path(root, stage);
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("reading {}", path.display()))?;
    let mut sources = vec![text];
    if stage != 3 {
        let extra = root.join(format!("stage{stage}_distill.txt"));
        if extra.exists() {
            let extra_text = std::fs::read_to_string(&extra)
                .with_context(|| format!("reading {}", extra.display()))?;
            sources.push(extra_text);
        }
    }
    let tok = ByteTokenizer::new();
    let samples: Vec<Sample> = sources
        .iter()
        .flat_map(|t| t.split("\n\n"))
        .map(str::trim)
        .filter(|b| !b.is_empty())
        .map(|b| Sample::encode(b, &tok, cfg.mask_user_tokens))
        .collect();
    if samples.is_empty() {
        bail!("{} contained no samples", path.display());
    }
    if stage == 3 {
        let (train, dev, test) = split_stage3(samples);
        if test.len() < STAGE3_TEST_PROBLEMS {
            bail!(
                "stage 3 needs at least {} unique problems for the test split, got {}",
                STAGE3_TEST_PROBLEMS,
                test.len()
            );
        }
        return Ok(StageData {
            train,
            val: dev,
            test,
        });
    }
    let (train, val) = split_train_val(samples);
    Ok(StageData {
        train,
        val,
        test: Vec::new(),
    })
}

/// A padded batch ready to move to the device.
#[derive(Debug)]
pub struct Batch {
    /// Input ids, shape `[B, T]` (u32).
    pub input: Tensor,
    /// Next-token targets, shape `[B, T]` (u32).
    pub target: Tensor,
    /// Loss mask aligned with `target`, shape `[B, T]` (f32).
    pub loss_mask: Tensor,
    /// Valid (non-padding) mask aligned with `target`, shape `[B, T]` (f32).
    pub valid_mask: Tensor,
    /// Supervised token count (for logging).
    pub supervised: usize,
    /// Sequence length T.
    pub seq_len: usize,
}

/// Padded sequence length used for a set of samples: the longest sample
/// rounded up to a power of two (capped at `ctx`).
pub fn padded_len(samples: &[&Sample], ctx: usize) -> usize {
    let max_len = samples.iter().map(|s| s.tokens.len()).max().unwrap_or(0);
    max_len
        .min(ctx)
        .max(2)
        .next_power_of_two()
        .min(ctx.max(2))
}

/// Build one padded batch from samples. Length is capped at `ctx`; a sample
/// longer than that is truncated and forced to end in EOS (never split across
/// batches without a boundary).
pub fn build_batch(samples: &[&Sample], ctx: usize, dev: &Device) -> Result<Batch> {
    let t = padded_len(samples, ctx);
    build_batch_at(samples, t, dev)
}

/// Build a batch padded/truncated to an explicit length.
///
/// Training uses a single length per phase so every micro-batch allocates the
/// same sizes; variable lengths make the cudaMallocAsync pool fragment and
/// grow across steps.
pub fn build_batch_fixed(samples: &[&Sample], t: usize, dev: &Device) -> Result<Batch> {
    build_batch_at(samples, t.max(2), dev)
}

fn build_batch_at(samples: &[&Sample], t: usize, dev: &Device) -> Result<Batch> {
    if samples.is_empty() {
        bail!("cannot build an empty batch");
    }
    let b = samples.len();

    let mut input = Vec::with_capacity(b * t);
    let mut target = Vec::with_capacity(b * t);
    let mut loss_mask = Vec::with_capacity(b * t);
    let mut valid_mask = Vec::with_capacity(b * t);
    let mut supervised = 0usize;

    for s in samples {
        let mut toks = s.tokens.clone();
        let mut mask = s.loss_mask.clone();
        if toks.len() > t {
            toks.truncate(t);
            mask.truncate(t);
            if let Some(last) = toks.last_mut() {
                *last = EOS_ID;
            }
            if let Some(last) = mask.last_mut() {
                *last = 1;
            }
        }
        // pad with EOS; pads are masked out of both loss and expert statistics
        let real = toks.len();
        toks.resize(t, EOS_ID);
        mask.resize(t, 0);
        for pos in 0..t.saturating_sub(1) {
            input.push(toks[pos]);
            target.push(toks[pos + 1]);
            let is_real = pos + 1 < real;
            let m = if is_real { mask[pos + 1] } else { 0 };
            loss_mask.push(m as f32);
            valid_mask.push(is_real as u8 as f32);
            supervised += m as usize;
        }
    }
    let tt = t - 1;
    let input = Tensor::from_vec(input, (b, tt), dev)?;
    let target = Tensor::from_vec(target, (b, tt), dev)?;
    let loss_mask = Tensor::from_vec(loss_mask, (b, tt), dev)?;
    let valid_mask = Tensor::from_vec(valid_mask, (b, tt), dev)?;
    Ok(Batch {
        input,
        target,
        loss_mask,
        valid_mask,
        supervised,
        seq_len: tt,
    })
}

/// Builder used by training/evolve to assemble stage mixes by index.
#[derive(Debug)]
pub struct StageMixer {
    /// Stages participating, with sampling weights.
    pub parts: Vec<(usize, f32)>,
    pub data: Vec<StageData>,
}

impl StageMixer {
    /// Load every requested stage and prepare a weighted mixer.
    pub fn load(root: &Path, stages: &[(u8, f32)], cfg: &Config) -> Result<Self> {
        let mut data = Vec::new();
        let mut parts = Vec::new();
        for &(stage, weight) in stages {
            if weight <= 0.0 {
                continue;
            }
            data.push(load_stage(root, stage, cfg)?);
            parts.push((data.len() - 1, weight));
        }
        if parts.is_empty() {
            bail!("no stages selected");
        }
        Ok(Self { parts, data })
    }

    /// Total training samples across the mix.
    pub fn total_train(&self) -> usize {
        self.data.iter().map(|d| d.train.len()).sum()
    }

    /// Pick the `n` longest training samples, used to size the micro-batch for
    /// the worst-case sequence length instead of an average one.
    pub fn longest_refs(&self, n: usize) -> Vec<&Sample> {
        let mut all: Vec<&Sample> = self
            .data
            .iter()
            .flat_map(|d| d.train.iter())
            .collect();
        all.sort_by_key(|s| std::cmp::Reverse(s.tokens.len()));
        all.truncate(n.max(1));
        all
    }

    /// Pick `n` sample references according to the mix weights.
    pub fn sample_refs<'a>(
        &'a self,
        n: usize,
        rng: &mut crate::rng::Rng,
    ) -> Vec<&'a Sample> {
        let total_w: f32 = self.parts.iter().map(|(_, w)| *w).sum();
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let mut r = rng.next_f32() * total_w;
            let mut chosen = self.parts[0].0;
            for &(idx, w) in &self.parts {
                chosen = idx;
                if r < w {
                    break;
                }
                r -= w;
            }
            let d = &self.data[chosen];
            if d.train.is_empty() {
                continue;
            }
            let i = rng.gen_range(d.train.len());
            out.push(&d.train[i]);
        }
        out
    }
}

/// One pre-training document on disk: path, deterministic hash, and split.
#[derive(Debug, Clone)]
pub struct PretrainDoc {
    pub path: PathBuf,
    pub hash: String,
    pub is_val: bool,
    /// Relative sampling weight. Distilled and STEM documents are rare but
    /// high-value, so they are oversampled instead of being drowned out by the
    /// much larger general-text corpus.
    pub weight: usize,
}

/// Sampling weight for distilled teacher text (`distill_*_train.txt`).
const DISTILL_WEIGHT: usize = 120;
/// Sampling weight for math/physics documents.
const MATH_PHYSICS_WEIGHT: usize = 30;
/// Sampling weight for general pretrain text (TinyStories/Gutenberg).
const GENERAL_WEIGHT: usize = 1;

/// Streamed pre-training data loader.
///
/// Reads documents from `./data_feeds/pretrain/*.txt` and
/// `./data_feeds/math_physics/*.txt` (one document per file,
/// named `<hash>_train.txt` or `<hash>_val.txt` by the fetch script).
///
/// Documents are concatenated with EOS separators and cut into random windows
/// of length `ctx`. Every token in a window is supervised (next-byte CE on ALL
/// tokens — no reply mask). Files are read one at a time so the full corpus
/// never needs to fit in RAM.
#[derive(Debug)]
pub struct PretrainMixer {
    train_docs: Vec<PretrainDoc>,
    val_docs: Vec<PretrainDoc>,
    /// Expanded index of `train_docs`, repeated by sampling weight.
    train_pick: Vec<u32>,
    rng: Rng,
    ctx: usize,
}

impl PretrainMixer {
    /// Scan `root/pretrain/` and `root/math_physics/` for train/val document files.
    pub fn load(root: &Path, ctx: usize, seed: u64) -> Result<Self> {
        let pretrain_dir = root.join("pretrain");
        let math_physics_dir = root.join("math_physics");
        let mut dirs: Vec<PathBuf> = Vec::new();
        if pretrain_dir.is_dir() {
            dirs.push(pretrain_dir.clone());
        }
        if math_physics_dir.is_dir() {
            dirs.push(math_physics_dir.clone());
        }
        if dirs.is_empty() {
            bail!(
                "no pre-train data dirs found — run data_feeds/fetch_pretrain.py \
                 or data_feeds/fetch_math_physics.py"
            );
        }
        let mut train_docs = Vec::new();
        let mut val_docs = Vec::new();
        for dir in &dirs {
            for entry in std::fs::read_dir(dir)? {
                let entry = entry?;
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("txt") {
                    continue;
                }
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if !name.ends_with("_train.txt") && !name.ends_with("_val.txt") {
                    continue;
                }
                let hash = name.split('_').next().unwrap_or(name).to_string();
                let is_val = name.ends_with("_val.txt");
                let weight = if name.starts_with("distill") {
                    DISTILL_WEIGHT
                } else if path.starts_with(&math_physics_dir) {
                    MATH_PHYSICS_WEIGHT
                } else {
                    GENERAL_WEIGHT
                };
                let doc = PretrainDoc {
                    path,
                    hash,
                    is_val,
                    weight,
                };
                if is_val {
                    val_docs.push(doc);
                } else {
                    train_docs.push(doc);
                }
            }
        }
        if train_docs.is_empty() {
            bail!(
                "no pre-train documents found in {} (need *_train.txt files)",
                pretrain_dir.display()
            );
        }
        let mut train_pick: Vec<u32> = Vec::new();
        for (i, doc) in train_docs.iter().enumerate() {
            train_pick.extend(std::iter::repeat_n(i as u32, doc.weight.max(1)));
        }
        Ok(Self {
            train_docs,
            val_docs,
            train_pick,
            rng: Rng::new(seed),
            ctx,
        })
    }

    /// Number of distinct training documents.
    pub fn train_count(&self) -> usize {
        self.train_docs.len()
    }

    /// Number of weighted draw slots (documents repeated by weight).
    pub fn train_slots(&self) -> usize {
        self.train_pick.len()
    }

    /// Number of validation documents.
    pub fn val_count(&self) -> usize {
        self.val_docs.len()
    }

    /// Read `n` random training documents and cut them into `ctx`-length windows.
    /// Each window becomes one `Sample` with all tokens supervised.
    ///
    /// Returns up to `n` windows. Documents shorter than `ctx` are skipped;
    /// longer documents yield `doc_len / ctx` windows.
    ///
    /// Documents longer than `ctx * max_windows_per_doc` are skipped to avoid
    /// extreme memory spikes from very long documents.
    const MAX_WINDOWS_PER_DOC: usize = 8;

    pub fn sample_windows(&mut self, n: usize) -> Result<Vec<Sample>> {
        let tok = ByteTokenizer::new();
        let mut out = Vec::with_capacity(n);
        let mut attempts = 0;
        let max_attempts = n * 10;
        while out.len() < n && attempts < max_attempts {
            attempts += 1;
            let idx = self.train_pick[self.rng.gen_range(self.train_pick.len())] as usize;
            let doc = &self.train_docs[idx];
            let text = std::fs::read_to_string(&doc.path)
                .with_context(|| format!("reading {}", doc.path.display()))?;
            let bytes = text.as_bytes();
            let mut tokens = tok.encode_bytes(bytes);
            tokens.push(EOS_ID);
            // Cut into non-overlapping ctx windows, capped to avoid huge docs
            let n_windows = tokens.len() / self.ctx;
            if n_windows == 0 {
                continue;
            }
            let n_windows = n_windows.min(Self::MAX_WINDOWS_PER_DOC);
            let wi = self.rng.gen_range(n_windows);
            let start = wi * self.ctx;
            let window: Vec<u32> = tokens[start..start + self.ctx].to_vec();
            let loss_mask = vec![1u8; self.ctx];
            out.push(Sample {
                tokens: window,
                loss_mask,
                text: format!("[pretrain] doc={} window={}", doc.hash, wi),
            });
        }
        Ok(out)
    }

    /// Build one validation window from the val split (deterministic by doc hash).
    pub fn val_windows(&mut self, n: usize) -> Result<Vec<Sample>> {
        // Deterministic: iterate val docs in hash order, take first n windows
        let tok = ByteTokenizer::new();
        let mut out = Vec::with_capacity(n);
        let mut docs: Vec<&PretrainDoc> = self.val_docs.iter().collect();
        docs.sort_by_key(|d| &d.hash);
        for doc in docs {
            if out.len() >= n {
                break;
            }
            let text = std::fs::read_to_string(&doc.path)
                .with_context(|| format!("reading {}", doc.path.display()))?;
            let bytes = text.as_bytes();
            let mut tokens = tok.encode_bytes(bytes);
            tokens.push(EOS_ID);
            let n_windows = tokens.len() / self.ctx;
            for wi in 0..n_windows {
                if out.len() >= n {
                    break;
                }
                let start = wi * self.ctx;
                let window: Vec<u32> = tokens[start..start + self.ctx].to_vec();
                let loss_mask = vec![1u8; self.ctx];
                out.push(Sample {
                    tokens: window,
                    loss_mask,
                    text: format!("[pretrain-val] doc={} window={}", doc.hash, wi),
                });
            }
        }
        Ok(out)
    }
}

/// Ensure the pretrain data directory exists with documents.
pub fn verify_pretrain(root: &Path) -> Result<()> {
    let pretrain_dir = root.join("pretrain");
    let math_physics_dir = root.join("math_physics");
    if !pretrain_dir.is_dir() && !math_physics_dir.is_dir() {
        bail!(
            "missing {} and {} — run `python3 data_feeds/fetch_pretrain.py` \
             or `python3 data_feeds/fetch_math_physics.py`",
            pretrain_dir.display(),
            math_physics_dir.display()
        );
    }
    let has_train = [&pretrain_dir, &math_physics_dir].iter().any(|dir| {
        if !dir.is_dir() {
            return false;
        }
        std::fs::read_dir(dir)
            .ok()
            .map(|entries| {
                entries.flatten().any(|e| {
                    e.path()
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(|name| name.ends_with("_train.txt"))
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false)
    });
    if !has_train {
        bail!(
            "no *_train.txt files in pretrain/ or math_physics/ — run \
             `python3 data_feeds/fetch_pretrain.py` or \
             `python3 data_feeds/fetch_math_physics.py`"
        );
    }
    Ok(())
}

pub fn verify_data(root: &Path, stages: &[u8]) -> Result<()> {
    for &s in stages {
        let p = stage_path(root, s);
        if !p.exists() {
            bail!(
                "missing {} — run `python3 gen_data.py` inside data_feeds/",
                p.display()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::ByteTokenizer;

    #[test]
    fn mask_keeps_only_reply() {
        let text = "User: hi there\nAI: hello friend";
        let m = reply_span_mask(text.as_bytes());
        let reply_start = text.find("hello friend").expect("marker");
        assert!(m[..reply_start].iter().all(|&x| x == 0));
        assert!(m[reply_start..].iter().all(|&x| x == 1));
    }

    #[test]
    fn mask_handles_multi_turn() {
        let text = "User: a\nAI: b\nUser: c\nAI: d";
        let m = reply_span_mask(text.as_bytes());
        assert_eq!(m[text.find('b').expect("b")], 1, "first reply supervised");
        assert_eq!(m[text.find('d').expect("d")], 1, "second reply supervised");
        assert_eq!(m[text.find('c').expect("c")], 0, "second user turn masked");
        assert_eq!(m[text.find('a').expect("a")], 0, "first user turn masked");
    }

    #[test]
    fn encoded_sample_has_eos_and_aligned_mask() {
        let tok = ByteTokenizer::new();
        let s = Sample::encode("User: q\nAI: a", &tok, true);
        assert_eq!(*s.tokens.last().expect("non-empty"), EOS_ID);
        assert_eq!(s.tokens.len(), s.loss_mask.len());
        assert_eq!(*s.loss_mask.last().expect("non-empty"), 1);
        assert!(s.supervised_tokens() >= 1);
    }

    #[test]
    fn split_is_deterministic_and_roughly_5_percent() {
        let tok = ByteTokenizer::new();
        let samples: Vec<Sample> = (0..100)
            .map(|i| Sample::encode(&format!("User: q{i}\nAI: a{i}"), &tok, true))
            .collect();
        let (tr, va) = split_train_val(samples);
        assert_eq!(va.len(), 5);
        assert_eq!(tr.len(), 95);
        assert!(va[0].text.contains("q0"));
        assert!(va[1].text.contains("q20"));
    }

    #[test]
    fn batch_shapes_and_masking() {
        let dev = Device::Cpu;
        let tok = ByteTokenizer::new();
        let a = Sample::encode("User: hi\nAI: yo", &tok, true);
        let b = Sample::encode("User: hello there\nAI: yes indeed", &tok, true);
        let batch = build_batch(&[&a, &b], 512, &dev).expect("batch");
        assert_eq!(batch.input.dims(), &[2, batch.seq_len]);
        assert_eq!(batch.target.dims(), &[2, batch.seq_len]);
        assert_eq!(batch.valid_mask.dims(), &[2, batch.seq_len]);
        assert!(batch.supervised > 0);
    }

    #[test]
    fn loss_mask_covers_reply_and_end_boundary_only() {
        // Correction #9: the `AI:` header and the user turn are unsupervised;
        // every reply byte and the appended EOS boundary are supervised.
        let tok = ByteTokenizer::new();
        let text = "User: hi there\nAI: hello friend";
        let bytes = text.as_bytes();
        let s = Sample::encode(text, &tok, true);
        let ai = text.find("AI:").expect("ai");
        let reply = text.find("hello friend").expect("reply");
        // header + space not supervised
        for (i, flag) in s.loss_mask.iter().enumerate().take(reply).skip(ai) {
            assert_eq!(*flag, 0, "AI header byte {i} must be masked");
        }
        // user tokens not supervised
        let user = text.find("hi there").expect("user");
        assert!((user..ai).all(|i| s.loss_mask[i] == 0));
        // reply bytes supervised, and the EOS boundary after the last byte
        assert!((reply..bytes.len()).all(|i| s.loss_mask[i] == 1));
        assert_eq!(*s.loss_mask.last().expect("non-empty"), 1);
        assert_eq!(*s.tokens.last().expect("non-empty"), EOS_ID);
    }

    #[test]
    fn pretrain_mixer_oversamples_rare_high_value_docs() {
        let root = std::env::temp_dir().join(format!("agan-mixer-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("pretrain")).expect("pretrain dir");
        std::fs::create_dir_all(root.join("math_physics")).expect("stem dir");
        std::fs::write(root.join("pretrain/aaa_train.txt"), "word ".repeat(80)).expect("doc");
        std::fs::write(root.join("pretrain/distill_0_train.txt"), "math ".repeat(80)).expect("doc");
        std::fs::write(root.join("math_physics/bbb_train.txt"), "phys ".repeat(80)).expect("doc");

        let mixer = PretrainMixer::load(&root, 8, 7).expect("mixer");
        assert_eq!(mixer.train_count(), 3);
        // 1 general + 120 distilled + 30 math/physics
        assert_eq!(mixer.train_slots(), 151);
        std::fs::remove_dir_all(&root).expect("cleanup");
    }

    #[test]
    fn stage3_split_is_disjoint_and_by_unique_problem() {
        let tok = ByteTokenizer::new();
        // Deliberately includes duplicate problems in different "positions".
        let mut samples = Vec::new();
        for i in 0..500u32 {
            let q = format!("What is {i} plus 0?");
            samples.push(Sample::encode(&format!("User: {q}\nAI: ans"), &tok, true));
        }
        // add exact duplicates of the first 20 problems
        for i in 0..20u32 {
            let q = format!("What is {i} plus 0?");
            samples.push(Sample::encode(&format!("User: {q}\nAI: ans"), &tok, true));
        }
        let (train, dev, test) = split_stage3(samples);
        assert_eq!(test.len(), STAGE3_TEST_PROBLEMS);
        assert_eq!(dev.len(), STAGE3_DEV_PROBLEMS);
        let key = |s: &Sample| problem_key(s);
        let tr: HashSet<String> = train.iter().map(key).collect();
        let dv: HashSet<String> = dev.iter().map(key).collect();
        let te: HashSet<String> = test.iter().map(key).collect();
        assert!(tr.is_disjoint(&dv), "train and dev overlap");
        assert!(tr.is_disjoint(&te), "train and test overlap");
        assert!(dv.is_disjoint(&te), "dev and test overlap");
        // duplicates collapsed: union is the set of unique normalized keys
        assert_eq!(tr.len() + dv.len() + te.len(), 500);
    }
}
