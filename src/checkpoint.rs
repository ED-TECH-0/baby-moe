//! Checkpointing: weights + optimizer moments + JSON metadata (step, epoch,
//! config, RNG state, loss history). Keeps the last N plus a protected best.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use candle_core::Device;
use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::model::Model;
use crate::optim::{AdamCfg, AdamW};

/// Per-epoch metrics saved in the checkpoint history.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EpochLog {
    pub epoch: u32,
    pub phase: String,
    pub train_ce: f64,
    pub val_ce: f64,
    pub val_ce_by_stage: Vec<(u8, f64)>,
    pub aux: f64,
    pub lr: f64,
    pub grad_norm: f64,
    pub tokens_per_sec: f64,
    pub expert_load: Vec<f64>,
    pub step: u64,
}

/// JSON sidecar for a checkpoint directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub step: u64,
    pub epoch: u32,
    /// Training phase: "pretrain", "sft", "align", or "" (legacy staged mode).
    pub phase: String,
    /// If true, training refuses to resume this checkpoint unless --unfreeze.
    pub frozen: bool,
    pub config: Config,
    pub adam: AdamCfg,
    pub rng_state: u64,
    pub best_val: f64,
    pub history: Vec<EpochLog>,
    pub total_steps: u64,
    pub warmup_steps: u64,
    pub peak_lr: f64,
    pub min_lr: f64,
    pub micro_batch: usize,
    pub grad_accum: usize,
}

/// Everything restored by `--resume`.
pub struct LoadedCheckpoint {
    pub model: Model,
    pub optim: AdamW,
    pub meta: CheckpointMeta,
}

/// Write a checkpoint into `dir/<name>/` and return that directory.
pub fn save(
    dir: &Path,
    name: &str,
    model: &Model,
    optim: &AdamW,
    meta: &CheckpointMeta,
) -> Result<PathBuf> {
    let target = dir.join(name);
    std::fs::create_dir_all(&target)
        .with_context(|| format!("creating {}", target.display()))?;
    model
        .save_weights(target.join("model.safetensors"))
        .context("saving model weights")?;
    optim
        .save(target.join("optim.safetensors"))
        .context("saving optimizer state")?;
    let f = std::fs::File::create(target.join("meta.json")).context("creating meta.json")?;
    serde_json::to_writer_pretty(f, meta).context("writing meta.json")?;
    Ok(target)
}

/// Load a checkpoint directory created by [`save`].
pub fn load(path: &Path, dev: &Device) -> Result<LoadedCheckpoint> {
    let meta_file = path.join("meta.json");
    let meta: CheckpointMeta = serde_json::from_reader(
        std::fs::File::open(&meta_file)
            .with_context(|| format!("opening {}", meta_file.display()))?,
    )
    .context("parsing meta.json")?;
    meta.config.validate().map_err(anyhow::Error::msg)?;
    let mut model = Model::new(meta.config.clone(), dev).context("building model")?;
    model
        .load_weights(path.join("model.safetensors"))
        .context("loading model weights")?;
    let named = model.named_vars()?;
    let mut optim = AdamW::new(&named, meta.adam.clone(), dev)?;
    optim.step = meta.step;
    optim.load(path.join("optim.safetensors"), dev)?;
    Ok(LoadedCheckpoint { model, optim, meta })
}

fn checkpoint_step(dir: &Path) -> Option<u64> {
    dir.file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_prefix("ckpt-"))
        .and_then(|s| s.parse::<u64>().ok())
}

/// All checkpoint dirs, ascending by step.
pub fn list(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<(u64, PathBuf)> = entries
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| checkpoint_step(&e.path()).map(|s| (s, e.path())))
        .collect();
    out.sort_by_key(|(s, _)| *s);
    out.into_iter().map(|(_, p)| p).collect()
}

/// Latest checkpoint, if any.
pub fn latest(dir: &Path) -> Option<PathBuf> {
    list(dir).pop()
}

/// Number of numbered checkpoints kept per phase. Each is ~1.4 GB for the
/// 24-layer model, so keeping three plus `best` can exhaust a small disk and
/// make the next optimizer save fail mid-write.
pub const KEEP_CHECKPOINTS: usize = 2;

/// Remove all but the newest `keep` checkpoints, never removing `protected`.
pub fn prune(dir: &Path, keep: usize, protected: Option<&Path>) -> Result<()> {
    let all = list(dir);
    let protected = protected.and_then(|p| p.canonicalize().ok());
    if all.len() <= keep {
        return Ok(());
    }
    for old in &all[..all.len() - keep] {
        let canon = old.canonicalize().ok();
        if protected.is_some() && canon == protected {
            continue;
        }
        if old.exists() {
            std::fs::remove_dir_all(old)
                .with_context(|| format!("pruning {}", old.display()))?;
        }
    }
    Ok(())
}

/// Resolve a checkpoint argument: an explicit dir or the latest under `dir`.
pub fn resolve(dir: &Path, explicit: Option<&Path>) -> Result<PathBuf> {
    match explicit {
        Some(p) => {
            if !p.exists() {
                bail!("checkpoint {} does not exist", p.display());
            }
            Ok(p.to_path_buf())
        }
        None => latest(dir).with_context(|| format!("no checkpoints in {}", dir.display())),
    }
}

/// Resolve a checkpoint for inference: an explicit path, else `<dir>/final`
/// (written by the alignment phase), else the newest numbered checkpoint.
pub fn resolve_final(dir: &Path, explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return resolve(dir, Some(p));
    }
    let final_dir = dir.join("final");
    if final_dir.join("meta.json").is_file() {
        return Ok(final_dir);
    }
    latest(dir).with_context(|| {
        format!(
            "no checkpoints in {} (looked for ./final and ckpt-*)",
            dir.display()
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn resolve_final_prefers_final_then_latest() {
        let root = std::env::temp_dir().join(format!("agan-resolve-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("ckpt-00000010")).unwrap();
        fs::create_dir_all(root.join("ckpt-00000020")).unwrap();

        // No `final` yet: the newest numbered checkpoint is used.
        assert_eq!(
            resolve_final(&root, None).unwrap(),
            root.join("ckpt-00000020")
        );

        // A finished alignment run writes `final`; chat must prefer it.
        fs::create_dir_all(root.join("final")).unwrap();
        fs::write(root.join("final").join("meta.json"), "{}").unwrap();
        assert_eq!(resolve_final(&root, None).unwrap(), root.join("final"));

        // An explicit --checkpoint still overrides everything.
        let explicit = root.join("ckpt-00000010");
        assert_eq!(resolve_final(&root, Some(&explicit)).unwrap(), explicit);

        fs::remove_dir_all(&root).unwrap();
    }
}
