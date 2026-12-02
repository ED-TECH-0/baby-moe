//! Optional pyo3 bindings (enable with `--features python`).
//!
//! The GIL is released while the GPU works; the network is behind a `Mutex`
//! so Python threads can share one instance safely.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use candle_core::Device;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::checkpoint::{self, CheckpointMeta};
use crate::config::Config;
use crate::data::{build_batch, Sample};
use crate::infer::{generate_text, GenOpts};
use crate::loss::forward_loss;
use crate::model::Model;
use crate::optim::{AdamCfg, AdamW};
use crate::rng::Rng;

struct Inner {
    model: Model,
    optim: AdamW,
    cfg: Config,
    dev: Device,
    rng: Rng,
}

fn py_err(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(format!("{e:#}"))
}

fn make_device() -> PyResult<Device> {
    match std::env::var("BABY_MOE_DEVICE").as_deref() {
        Ok("cpu") => Ok(Device::Cpu),
        _ => Device::new_cuda(0).map_err(|e| {
            PyRuntimeError::new_err(format!(
                "CUDA unavailable ({e}); set BABY_MOE_DEVICE=cpu only for debugging"
            ))
        }),
    }
}

fn fresh(dev: Device) -> PyResult<Inner> {
    let cfg = Config::default();
    let model = Model::new(cfg.clone(), &dev).map_err(py_err)?;
    let named = model.named_vars().map_err(py_err)?;
    let optim = AdamW::new(&named, AdamCfg::default(), &dev).map_err(py_err)?;
    Ok(Inner {
        model,
        optim,
        cfg,
        dev,
        rng: Rng::new(0x5EED),
    })
}

/// A baby Looped-MoE network usable from Python.
#[pyclass(module = "baby_looped_moe")]
pub struct BabyLoopedMoeNetwork {
    inner: Mutex<Option<Inner>>,
}

#[pymethods]
impl BabyLoopedMoeNetwork {
    /// Create a randomly initialised network (CUDA unless BABY_MOE_DEVICE=cpu).
    #[new]
    fn new() -> PyResult<Self> {
        let dev = make_device()?;
        let inner = fresh(dev)?;
        Ok(Self {
            inner: Mutex::new(Some(inner)),
        })
    }

    /// Stored (shared) and effective parameter counts.
    fn num_params(&self) -> PyResult<(usize, usize)> {
        let guard = self.inner.lock().map_err(py_err)?;
        let inner = guard.as_ref().ok_or_else(|| py_err("network is closed"))?;
        Ok((
            inner.model.stored_params(),
            inner.model.effective_params(),
        ))
    }

    /// One optimizer step on a batch of `User: ...\nAI: ...` strings.
    ///
    /// `phase` is optional metadata describing the recipe this step belongs to
    /// (`pretrain`, `sft` or `align`); it defaults to the phase held by the
    /// loaded config.
    #[pyo3(signature = (samples, phase = None))]
    fn train_batch(
        &self,
        py: Python<'_>,
        samples: Vec<String>,
        phase: Option<String>,
    ) -> PyResult<f32> {
        py.detach(|| {
            let mut guard = self.inner.lock().map_err(py_err)?;
            let inner = guard.as_mut().ok_or_else(|| py_err("network is closed"))?;
            let mut cfg = inner.cfg.clone();
            if let Some(p) = phase.as_deref() {
                if !matches!(p, "pretrain" | "sft" | "align") {
                    return Err(py_err(format!(
                        "unknown phase {p:?}; expected pretrain, sft or align"
                    )));
                }
                cfg.phase = p.to_string();
            }
            let tok = crate::tokenizer::ByteTokenizer::new();
            let encoded: Vec<Sample> = samples
                .iter()
                .map(|s| Sample::encode(s.trim(), &tok, cfg.mask_user_tokens))
                .collect();
            let refs: Vec<&Sample> = encoded.iter().collect();
            let batch = build_batch(&refs, cfg.ctx, &inner.dev).map_err(py_err)?;
            let terms = forward_loss(
                &inner.model,
                &batch,
                &cfg,
                true,
                1.0,
                &mut inner.rng,
            )
            .map_err(py_err)?;
            let grads = inner.optim.keep_param_grads(terms.total.backward().map_err(py_err)?);
            inner.optim.step(&grads).map_err(py_err)?;
            drop(grads);
            inner.dev.synchronize().map_err(py_err)?;
            Ok(terms.ce)
        })
    }

    /// Generate a continuation for `prompt`.
    #[pyo3(signature = (prompt, max_tokens = 64, temperature = 0.8))]
    fn generate(
        &self,
        py: Python<'_>,
        prompt: &str,
        max_tokens: usize,
        temperature: f64,
    ) -> PyResult<String> {
        py.detach(|| {
            let mut guard = self.inner.lock().map_err(py_err)?;
            let inner = guard.as_mut().ok_or_else(|| py_err("network is closed"))?;
            let opts = GenOpts {
                max_new_tokens: max_tokens,
                temperature,
                top_p: 0.95,
                top_k: 40,
            };
            let out = generate_text(&inner.model, prompt, &opts, &inner.dev, &mut inner.rng)
                .map_err(py_err)?;
            Ok(out.text)
        })
    }

    /// One generate -> cheap gate cycle; returns a dict with accepted samples.
    fn evolve_step(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let accepted: Vec<String> = py.detach(|| {
            let mut guard = self.inner.lock().map_err(py_err)?;
            let inner = guard.as_mut().ok_or_else(|| py_err("network is closed"))?;
            let prompts = [
                "Hello!",
                "I feel sad today.",
                "What is 17 plus 25?",
                "I need some help.",
                "What is the first letter of river?",
            ];
            let seen: std::collections::HashSet<u64> = std::collections::HashSet::new();
            let mut out = Vec::new();
            for (i, p) in prompts.iter().enumerate() {
                let opts = GenOpts {
                    max_new_tokens: 64,
                    temperature: 0.7 + 0.1 * i as f64,
                    top_p: 0.95,
                    top_k: 40,
                };
                let prompt = format!("User: {p}\nAI:");
                let g = generate_text(&inner.model, &prompt, &opts, &inner.dev, &mut inner.rng)
                    .map_err(py_err)?;
                let text = format!("User: {p}\nAI: {}", g.text.trim());
                let Some((_, reply)) = crate::autogen::split_candidate(&text) else {
                    continue;
                };
                // Correction #3: only deterministic, verified replies may ever
                // be used as training data.
                if crate::verify::verify_block(&text).verdict != crate::verify::Verdict::Correct {
                    continue;
                }
                let ent = crate::autogen::byte_entropy(reply.as_bytes());
                if !(1.5..=7.5).contains(&ent)
                    || crate::autogen::has_repetition_loop(reply.as_bytes())
                {
                    continue;
                }
                let grams = crate::autogen::ngram_hashes(reply.as_bytes(), 8);
                if grams.iter().any(|h| seen.contains(h)) {
                    continue;
                }
                out.push(text);
            }
            Ok::<_, PyErr>(out)
        })?;
        let d = PyDict::new(py);
        d.set_item("accepted", accepted.clone())?;
        d.set_item("n_accepted", accepted.len())?;
        Ok(d.into_any().unbind())
    }

    /// Save weights + optimizer + config into `path` (a directory).
    fn save(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        py.detach(|| {
            let guard = self.inner.lock().map_err(py_err)?;
            let inner = guard.as_ref().ok_or_else(|| py_err("network is closed"))?;
            let p = PathBuf::from(path);
            let parent = p.parent().unwrap_or_else(|| Path::new("."));
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| py_err("invalid save path"))?;
            let meta = CheckpointMeta {
                step: 0,
                epoch: 0,
                phase: "python".to_string(),
                frozen: false,
                config: inner.cfg.clone(),
                adam: inner.optim.cfg().clone(),
                rng_state: inner.rng.state(),
                best_val: f64::INFINITY,
                history: Vec::new(),
                total_steps: 0,
                warmup_steps: 0,
                peak_lr: inner.optim.cfg().lr,
                min_lr: inner.optim.cfg().lr,
                micro_batch: 1,
                grad_accum: 1,
            };
            checkpoint::save(parent, name, &inner.model, &inner.optim, &meta)
                .map(|_| ())
                .map_err(py_err)
        })
    }

    /// Load a network saved by [`BabyLoopedMoeNetwork::save`].
    #[staticmethod]
    fn load(py: Python<'_>, path: &str) -> PyResult<Self> {
        py.detach(|| {
            let dev = make_device()?;
            let loaded = checkpoint::load(Path::new(path), &dev).map_err(py_err)?;
            let cfg = loaded.meta.config.clone();
            Ok(Self {
                inner: Mutex::new(Some(Inner {
                    model: loaded.model,
                    optim: loaded.optim,
                    cfg,
                    dev,
                    rng: Rng::new(loaded.meta.rng_state ^ 0xA5A5),
                })),
            })
        })
    }
}

#[pymodule]
fn baby_looped_moe(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BabyLoopedMoeNetwork>()?;
    Ok(())
}
