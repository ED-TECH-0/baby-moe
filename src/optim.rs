//! AdamW with global gradient clipping, cosine schedule and serializable state.
//!
//! candle's own optimizer keeps its moments private, which makes exact resume
//! impossible. This implementation stores `m`/`v` as tensors so they can be
//! written to safetensors alongside the weights.

use std::collections::HashMap;

use candle_core::{backprop::GradStore, DType, Device, Result, Tensor, Var};
use serde::{Deserialize, Serialize};

/// AdamW hyper-parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdamCfg {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
}

impl Default for AdamCfg {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.1,
            max_grad_norm: 1.0,
        }
    }
}

/// AdamW over a fixed, name-ordered set of variables.
pub struct AdamW {
    names: Vec<String>,
    vars: Vec<Var>,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    cfg: AdamCfg,
    /// Number of completed optimizer steps (bias-correction uses this).
    pub step: u64,
    dev: Device,
}

impl AdamW {
    /// Create optimizer state (f32 moments) matching `vars` order.
    pub fn new(named_vars: &[(String, Var)], cfg: AdamCfg, dev: &Device) -> Result<Self> {
        let mut names = Vec::with_capacity(named_vars.len());
        let mut vars = Vec::with_capacity(named_vars.len());
        let mut m = Vec::with_capacity(named_vars.len());
        let mut v = Vec::with_capacity(named_vars.len());
        for (name, var) in named_vars {
            names.push(name.clone());
            vars.push(var.clone());
            m.push(Tensor::zeros(var.shape(), DType::F32, dev)?);
            v.push(Tensor::zeros(var.shape(), DType::F32, dev)?);
        }
        Ok(Self {
            names,
            vars,
            m,
            v,
            cfg,
            step: 0,
            dev: dev.clone(),
        })
    }

    /// Current learning rate.
    pub fn lr(&self) -> f64 {
        self.cfg.lr
    }

    /// Replace the learning rate (used by the schedule).
    pub fn set_lr(&mut self, lr: f64) {
        self.cfg.lr = lr;
    }

    /// Access hyper-parameters.
    pub fn cfg(&self) -> &AdamCfg {
        &self.cfg
    }

    /// Apply one update from accumulated gradients; returns the pre-clip norm.
    pub fn step(&mut self, grads: &GradStore) -> Result<f64> {
        // Global grad norm, accumulated on-device and read once.
        let mut norm_sq = Tensor::zeros((), DType::F32, &self.dev)?;
        for var in &self.vars {
            if let Some(g) = grads.get(var.as_tensor()) {
                let g = g.to_dtype(DType::F32)?;
                norm_sq = norm_sq.add(&g.sqr()?.sum_all()?)?;
            }
        }
        let norm = norm_sq.sqrt()?.to_scalar::<f32>()? as f64;
        let scale = if self.cfg.max_grad_norm > 0.0 && norm > self.cfg.max_grad_norm {
            self.cfg.max_grad_norm / norm
        } else {
            1.0
        };

        self.step += 1;
        let t = self.step as f64;
        let b1 = self.cfg.beta1;
        let b2 = self.cfg.beta2;
        let bc1 = 1.0 - b1.powf(t);
        let bc2 = 1.0 - b2.powf(t);

        for i in 0..self.vars.len() {
            let Some(g) = grads.get(self.vars[i].as_tensor()) else {
                continue;
            };
            let g = g.to_dtype(DType::F32)?.affine(scale, 0.0)?;
            let m = self.m[i]
                .affine(b1, 0.0)?
                .add(&g.affine(1.0 - b1, 0.0)?)?;
            let v = self.v[i]
                .affine(b2, 0.0)?
                .add(&g.sqr()?.affine(1.0 - b2, 0.0)?)?;
            let mhat = m.affine(1.0 / bc1, 0.0)?;
            let vhat = v.affine(1.0 / bc2, 0.0)?;
            let denom = vhat.sqrt()?.affine(1.0, self.cfg.eps)?;
            let update = mhat.div(&denom)?.affine(self.cfg.lr, 0.0)?;
            let p = self.vars[i].as_tensor().to_dtype(DType::F32)?;
            let decay = p.affine(self.cfg.lr * self.cfg.weight_decay, 0.0)?;
            let new = p.sub(&update)?.sub(&decay)?;
            self.vars[i].set(&new)?;
            self.m[i] = m;
            self.v[i] = v;
        }
        Ok(norm)
    }

    /// Save moments to safetensors.
    pub fn save<P: AsRef<std::path::Path>>(&self, path: P) -> Result<()> {
        let mut map: HashMap<String, Tensor> = HashMap::new();
        for (i, name) in self.names.iter().enumerate() {
            map.insert(format!("m.{i}.{name}"), self.m[i].clone());
            map.insert(format!("v.{i}.{name}"), self.v[i].clone());
        }
        candle_core::safetensors::save(&map, path)
    }

    /// Load moments saved by [`AdamW::save`]. Shapes must match.
    pub fn load<P: AsRef<std::path::Path>>(&mut self, path: P, dev: &Device) -> Result<()> {
        let map = candle_core::safetensors::load(path, dev)?;
        for (i, name) in self.names.iter().enumerate() {
            let mk = format!("m.{i}.{name}");
            let vk = format!("v.{i}.{name}");
            let m = map
                .get(&mk)
                .ok_or_else(|| candle_core::Error::Msg(format!("missing {mk}")))?;
            let v = map
                .get(&vk)
                .ok_or_else(|| candle_core::Error::Msg(format!("missing {vk}")))?;
            self.m[i] = m.to_dtype(DType::F32)?;
            self.v[i] = v.to_dtype(DType::F32)?;
        }
        Ok(())
    }
}

/// Cosine learning rate with linear warmup and a floor.
pub fn cosine_lr(
    step: u64,
    total_steps: u64,
    warmup_steps: u64,
    peak_lr: f64,
    min_lr: f64,
) -> f64 {
    // The floor can never exceed the peak. The CLI default floor (3e-5) is
    // larger than some phases' peaks (pretrain 1e-5, SFT peak/3 ~= 3e-6); without
    // this clamp the cosine schedule would *raise* the LR at the end of training.
    let min_lr = min_lr.min(peak_lr);
    if warmup_steps > 0 && step < warmup_steps {
        return peak_lr * (step as f64 + 1.0) / warmup_steps as f64;
    }
    if total_steps <= warmup_steps {
        return min_lr;
    }
    let progress = ((step - warmup_steps) as f64 / (total_steps - warmup_steps) as f64).min(1.0);
    min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
}

impl AdamW {
    /// Keep only the gradients of the parameters, dropping every activation
    /// gradient the backward pass produced.
    ///
    /// candle fills the store with a gradient for *every* tensor that required
    /// grad, including every intermediate activation. Retaining that across
    /// gradient accumulation multiplies activation memory by the accumulation
    /// factor, which is what made long sequences run out of memory.
    pub fn keep_param_grads(&self, grads: GradStore) -> GradStore {
        let mut out = GradStore::default();
        for var in &self.vars {
            if let Some(g) = grads.get(var.as_tensor()) {
                out.insert(var.as_tensor(), g.clone());
            }
        }
        out
    }
}

/// Merge `new` gradients into `acc` by summing tensors with the same id.
pub fn accumulate_grads(acc: &mut GradStore, new: GradStore) -> Result<()> {
    let ids: Vec<_> = new.get_ids().copied().collect();
    for id in ids {
        let g = new
            .get_id(id)
            .ok_or_else(|| candle_core::Error::Msg("grad id vanished".into()))?;
        match acc.get_id(id) {
            Some(prev) => {
                let sum = prev.add(g)?;
                acc.insert_id(id, sum);
            }
            None => {
                acc.insert_id(id, g.clone());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_lr_never_exceeds_peak_even_with_a_higher_floor() {
        for step in [0, 10, 50, 100, 250, 999, 1000] {
            let lr = cosine_lr(step, 1000, 20, 1e-5, 3e-5);
            assert!(
                lr <= 1e-5 + 1e-12,
                "lr {lr} at step {step} exceeded the 1e-5 peak"
            );
        }
        // And it still decays to the requested floor when that is below peak.
        let end = cosine_lr(1000, 1000, 20, 1e-4, 1e-5);
        assert!((end - 1e-5).abs() < 1e-12, "end lr {end}");
    }

    fn quad_grads(w: &Var) -> GradStore {
        let loss = w.as_tensor().sqr().and_then(|t| t.mean_all()).expect("loss");
        loss.backward().expect("backward")
    }

    #[test]
    fn adam_decreases_objective_and_clips() {
        let dev = Device::Cpu;
        let w = Var::new(3.0f32, &dev).expect("var");
        let named = vec![("w".to_string(), w.clone())];
        let cfg = AdamCfg {
            lr: 0.1,
            ..AdamCfg::default()
        };
        let mut opt = AdamW::new(&named, cfg, &dev).expect("opt");
        // big gradient should be clipped to max_grad_norm
        let loss = w.as_tensor().sqr().expect("sqr").mean_all().expect("mean");
        let g = loss.backward().expect("backward");
        let norm = opt.step(&g).expect("step");
        assert!(norm > 1.0, "expected a large raw norm, got {norm}");
        for _ in 0..200 {
            let g = quad_grads(&w);
            opt.step(&g).expect("step");
        }
        let val = w.as_tensor().to_scalar::<f32>().expect("scalar");
        assert!(val.abs() < 1e-3, "weight did not converge: {val}");
    }

    #[test]
    fn optimizer_state_round_trips() {
        let dev = Device::Cpu;
        let w = Var::new(3.0f32, &dev).expect("var");
        let named = vec![("w".to_string(), w.clone())];
        let mut opt = AdamW::new(&named, AdamCfg::default(), &dev).expect("opt");
        let g = quad_grads(&w);
        opt.step(&g).expect("step");

        let dir = std::env::temp_dir().join(format!("adamw_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let p = dir.join("opt.safetensors");
        opt.save(&p).expect("save");

        let w2 = Var::new(0.0f32, &dev).expect("var2");
        let named2 = vec![("w".to_string(), w2.clone())];
        let mut opt2 = AdamW::new(&named2, AdamCfg::default(), &dev).expect("opt2");
        opt2.load(&p, &dev).expect("load");
        let a = opt.m[0].flatten_all().expect("f").to_vec1::<f32>().expect("v");
        let b = opt2.m[0].flatten_all().expect("f").to_vec1::<f32>().expect("v");
        assert_eq!(a, b);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn param_grads_drop_activation_entries() {
        let dev = Device::Cpu;
        let w = Var::from_tensor(&Tensor::new(&[[1.0f32, 1.0]], &dev).expect("w"))
            .expect("var w");
        let b = Var::new(0.5f32, &dev).expect("var b");
        let named = vec![("w".to_string(), w.clone()), ("b".to_string(), b.clone())];
        let opt = AdamW::new(&named, AdamCfg::default(), &dev).expect("opt");
        let x = Tensor::new(&[[2.0f32, 3.0]], &dev).expect("x");
        let loss = w
            .as_tensor()
            .broadcast_mul(&x)
            .and_then(|t| t.broadcast_add(b.as_tensor()))
            .and_then(|t| t.sqr())
            .and_then(|t| t.sum_all())
            .expect("loss");
        let raw = loss.backward().expect("backward");
        // The backward graph includes the intermediate product and square.
        assert!(raw.get_ids().count() > 2, "expected activation gradients");
        let kept = opt.keep_param_grads(raw);
        assert_eq!(kept.get_ids().count(), 2);
        let gw = kept
            .get(w.as_tensor())
            .expect("w grad")
            .to_vec2::<f32>()
            .expect("vec");
        // d/dw sum (2w + 0.5)^2 = 4 * (2*1 + 0.5) * 2 ... per element: 2*(w*x+b)*x
        assert!((gw[0][0] - 2.0 * (2.0 + 0.5) * 2.0).abs() < 1e-5);
        let gb = kept
            .get(b.as_tensor())
            .expect("b grad")
            .to_scalar::<f32>()
            .expect("scalar");
        assert!((gb - (2.0 * (2.0 + 0.5) + 2.0 * (3.0 + 0.5))).abs() < 1e-5);
    }

    #[test]
    fn cosine_schedule_shape() {
        let lr0 = cosine_lr(0, 100, 10, 1.0, 0.1);
        let mid = cosine_lr(50, 100, 10, 1.0, 0.1);
        let end = cosine_lr(100, 100, 10, 1.0, 0.1);
        assert!(lr0 < 0.2);
        assert!(mid > end);
        assert!(end >= 0.1 - 1e-9);
    }
}
