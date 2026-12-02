//! Top-k mixture-of-experts feed-forward layer with optional shared experts.
//!
//! Routing is a learned linear router -> softmax -> top-k -> renormalize.
//! Selected experts are applied with gather/index-select (not by running every
//! expert on every token), and outputs are combined with the router weights,
//! so gradients flow back into the router.
//!
//! Shared experts (OpenMythos style) are always active and applied to every
//! token, providing a stable "base" computation alongside the routed experts.

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{ops::softmax, Init, VarBuilder};

use crate::config::Config;
use crate::nn::Dense;

/// SwiGLU expert: `down(silu(gate(x)) * up(x))`.
#[derive(Debug, Clone)]
pub struct Expert {
    gate: Dense,
    up: Dense,
    down: Dense,
}

impl Expert {
    /// Build one expert with the standard normal init.
    fn new(vb: VarBuilder<'_>, d_model: usize, hidden: usize, out_std: f64) -> Result<Self> {
        Ok(Self {
            gate: Dense::new(vb.pp("gate"), d_model, hidden, 0.02, true)?,
            up: Dense::new(vb.pp("up"), d_model, hidden, 0.02, true)?,
            down: Dense::new(vb.pp("down"), hidden, d_model, out_std, true)?,
        })
    }

    /// Apply the expert to `[n, d_model]` rows.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = self.gate.forward(x)?.silu()?;
        let u = self.up.forward(x)?;
        self.down.forward(&g.mul(&u)?)
    }
}

/// Router statistics for one MoE call.
#[derive(Debug, Clone)]
pub struct MoeStats {
    /// Chosen expert ids per token, shape `[tokens][top_k]`.
    pub topk: Vec<Vec<u32>>,
    /// Fraction of assignments per expert (sums to 1).
    pub load: Vec<f32>,
    /// Switch-style auxiliary loss (scalar, f32, differentiable).
    pub aux: Tensor,
}

/// A top-k MoE feed-forward layer with optional shared experts.
#[derive(Debug, Clone)]
pub struct MoeLayer {
    router: Dense,
    routed_experts: Vec<Expert>,
    shared_experts: Vec<Expert>,
    n_routed: usize,
    n_shared: usize,
    top_k: usize,
    d_model: usize,
}

impl MoeLayer {
    /// Create a router plus routed and shared SwiGLU experts.
    pub fn new(vb: VarBuilder<'_>, cfg: &Config, residual_scale: f64) -> Result<Self> {
        let n_routed = cfg.n_experts.saturating_sub(cfg.n_shared_experts);
        let n_shared = cfg.n_shared_experts;
        let xavier = (2.0 / (cfg.d_model + cfg.n_experts) as f64).sqrt();
        // The router only ever chooses among routed experts. Sizing it to
        // `n_experts` left a phantom 4th choice that had no expert behind it:
        // ~20% of top-k slots went nowhere and the real load shares never
        // summed to one. `max(1)` keeps the tensor valid for the all-shared
        // case, where routing is skipped by the `n_routed == 0` guards.
        let router = Dense::new_with_init(
            vb.pp("router"),
            cfg.d_model,
            n_routed.max(1),
            Init::Randn {
                mean: 0.0,
                stdev: xavier,
            },
            true,
        )?;
        let mut routed_experts = Vec::with_capacity(n_routed);
        for i in 0..n_routed {
            routed_experts.push(Expert::new(
                vb.pp(format!("routed.{i}")),
                cfg.d_model,
                cfg.expert_hidden,
                0.02 * residual_scale,
            )?);
        }
        let mut shared_experts = Vec::with_capacity(n_shared);
        for i in 0..n_shared {
            shared_experts.push(Expert::new(
                vb.pp(format!("shared.{i}")),
                cfg.d_model,
                cfg.expert_hidden,
                0.02 * residual_scale,
            )?);
        }
        Ok(Self {
            router,
            routed_experts,
            shared_experts,
            n_routed,
            n_shared,
            top_k: cfg.top_k,
            d_model: cfg.d_model,
        })
    }

    /// Forward `[B, T, d_model]` with a `[B, T]` valid-token mask.
    pub fn forward(&self, x: &Tensor, valid: &Tensor) -> Result<(Tensor, MoeStats)> {
        let dims = x.dims().to_vec();
        if dims.len() != 3 {
            candle_core::bail!("MoeLayer expects [B, T, D], got {dims:?}");
        }
        let (b, t) = (dims[0], dims[1]);
        let dev = x.device();
        let bt = b * t;
        let d = self.d_model;
        let xf = x.reshape((bt, d))?;
        let valid_f = valid.reshape(bt)?.to_dtype(DType::F32)?;
        let n_valid = valid_f.sum_all()?.to_scalar::<f32>()?.max(1.0) as f64;

        // Router in f32 for stable softmax and exact aux-loss statistics.
        let router_in = xf.to_dtype(DType::F32)?;
        let logits = self.router.forward(&router_in)?;
        let probs = softmax(&logits, candle_core::D::Minus1)?;

        // top-k without a dedicated topk kernel: descending sort then narrow.
        let (sorted, sorted_idx) = probs.sort_last_dim(false)?;
        let k = self.top_k.min(self.n_routed.max(1));
        let vals = sorted.narrow(1, 0, k)?.contiguous()?;
        let idx = sorted_idx
            .narrow(1, 0, k)?
            .contiguous()?
            .to_dtype(DType::U32)?;
        let denom = vals.sum_keepdim(1)?;
        let weights = vals.broadcast_div(&denom)?; // renormalized top-k weights

        let ids_host: Vec<Vec<u32>> = idx.to_vec2()?;
        let valid_host: Vec<f32> = valid_f.to_vec1()?;

        // per-expert assignment counts (only over real tokens, routed only)
        let mut counts = vec![0f32; self.n_routed];
        for (row, ids) in ids_host.iter().enumerate() {
            if valid_host.get(row).copied().unwrap_or(0.0) == 0.0 {
                continue;
            }
            for &e in ids {
                if let Some(c) = counts.get_mut(e as usize) {
                    *c += 1.0;
                }
            }
        }
        let assignments = n_valid * k as f64;
        let load: Vec<f32> = counts
            .iter()
            .map(|c| (*c as f64 / assignments.max(1.0)) as f32)
            .collect();

        // Switch aux: n_routed * sum_i f_i * P_i where f_i is the share of all
        // top-k selections (sums to 1) and P_i the mean full-softmax probability.
        let mut mean_probs = Vec::with_capacity(self.n_routed);
        let mut load_share = Vec::with_capacity(self.n_routed);
        for (e, count) in counts.iter().enumerate() {
            if self.n_routed == 0 {
                break;
            }
            let col = probs.narrow(1, e, 1)?.squeeze(1)?;
            let p = col
                .mul(&valid_f)?
                .sum_all()?
                .affine(1.0 / n_valid, 0.0)?;
            mean_probs.push(p);
            load_share.push((*count as f64 / assignments.max(1.0)) as f32);
        }
        let aux = if self.n_routed > 0 {
            switch_aux_loss(self.n_routed, &load_share, &mean_probs, dev)?
        } else {
            Tensor::zeros((), DType::F32, dev)?
        };

        // Shared experts: always applied to every token.
        let mut out = Tensor::zeros((bt, d), x.dtype(), dev)?;
        for expert in &self.shared_experts {
            let y = expert.forward(&xf)?;
            out = out.broadcast_add(&y)?;
        }
        // Scale shared experts by 1/n_shared to keep magnitude stable.
        if self.n_shared > 0 {
            out = out.affine(1.0 / self.n_shared as f64, 0.0)?;
        }

        // Routed experts: dispatch via gather/scatter.
        let w_flat = weights.flatten_all()?; // [bt * k], f32
        for (e, expert) in self.routed_experts.iter().enumerate().take(self.n_routed) {
            let mut rows: Vec<u32> = Vec::new();
            let mut flat_slots: Vec<u32> = Vec::new();
            for (row, ids) in ids_host.iter().enumerate() {
                for (slot, &id) in ids.iter().enumerate() {
                    if id as usize == e {
                        rows.push(row as u32);
                        flat_slots.push((row * k + slot) as u32);
                    }
                }
            }
            if rows.is_empty() {
                continue;
            }
            let n = rows.len();
            let rows_t = Tensor::from_vec(rows, (n,), dev)?;
            let sel = xf.index_select(&rows_t, 0)?;
            let y = expert.forward(&sel)?;
            let slot_t = Tensor::from_vec(flat_slots, (n,), dev)?;
            let w_sel = w_flat.index_select(&slot_t, 0)?;
            let w_t = w_sel.to_dtype(x.dtype())?.unsqueeze(1)?;
            let y = y.broadcast_mul(&w_t)?;
            out = out.index_add(&rows_t, &y, 0)?;
        }
        out = out.reshape((b, t, d))?;
        Ok((
            out,
            MoeStats {
                topk: ids_host,
                load,
                aux,
            },
        ))
    }

    /// Number of routed experts.
    pub fn n_routed(&self) -> usize {
        self.n_routed
    }

    /// Number of shared experts.
    pub fn n_shared(&self) -> usize {
        self.n_shared
    }
}

/// Minimum share of top-k selections a single expert may receive (correction #2).
pub const MIN_EXPERT_SHARE: f32 = 0.10;
/// Maximum share of top-k selections a single expert may receive (correction #2).
pub const MAX_EXPERT_SHARE: f32 = 0.40;

/// Check correction #2: every routed expert must stay in 10%..=40% of all
/// top-k selections. A dense layer (`load.len() == 1`) has no routing choice
/// and is always considered fine.
pub fn expert_shares_within_bounds(load: &[f32]) -> bool {
    match load.len() {
        0 => false,
        1 => true,
        _ => load
            .iter()
            .all(|s| (MIN_EXPERT_SHARE..=MAX_EXPERT_SHARE).contains(s)),
    }
}


/// Switch-style load-balancing loss: `n * sum_i f_i * P_i`.
///
/// `f_i` is the share of all top-k selections (sums to 1) and `P_i` the mean
/// full-softmax router probability. A perfectly balanced load and router gives
/// `n * sum_i (1/n)(1/n) = 1.0`.
pub fn switch_aux_loss(
    n_experts: usize,
    load_share: &[f32],
    mean_probs: &[Tensor],
    dev: &Device,
) -> Result<Tensor> {
    let f = Tensor::from_vec(load_share.to_vec(), (n_experts,), dev)?;
    let p = Tensor::stack(mean_probs, 0)?;
    f.mul(&p)?.sum_all()?.affine(n_experts as f64, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Correction #1: with `f_i` as a share, a balanced router yields 1.0.
    /// (The original spec said `n_experts`; the correction overrides it.)
    /// The router must only choose among routed experts: a phantom extra
    /// logit (router sized to `n_experts`) dropped ~20% of top-k slots and
    /// made the reported load shares never sum to one.
    #[test]
    fn router_only_chooses_routed_experts() {
        let dev = Device::Cpu;
        let cfg = Config {
            d_model: 32,
            n_heads: 2,
            expert_hidden: 16,
            n_experts: 4,
            n_shared_experts: 1,
            top_k: 2,
            ..Config::default()
        };
        let vb = VarBuilder::zeros(DType::F32, &dev);
        let layer = MoeLayer::new(vb, &cfg, 1.0).expect("layer");
        let x = Tensor::randn(0f32, 1.0, (2, 8, 32), &dev).expect("x");
        let valid = Tensor::ones((2, 8), DType::F32, &dev).expect("valid");
        let (_out, stats) = layer.forward(&x, &valid).expect("forward");

        assert_eq!(stats.load.len(), 3, "load must cover routed experts only");
        let sum: f32 = stats.load.iter().sum();
        assert!((sum - 1.0).abs() < 1e-3, "load shares must sum to 1, got {sum}");
        for ids in &stats.topk {
            for &id in ids {
                assert!((id as usize) < 3, "router selected phantom expert {id}");
            }
        }
    }

    #[test]
    fn aux_equals_one_when_balanced() {
        let dev = Device::Cpu;
        for n in [2usize, 4, 8] {
            let f = vec![1.0 / n as f32; n]; // balanced share
            let p: Vec<Tensor> = (0..n)
                .map(|_| Tensor::new(1.0f32 / n as f32, &dev).expect("scalar"))
                .collect();
            let aux = switch_aux_loss(n, &f, &p, &dev).expect("aux");
            let v = aux.to_scalar::<f32>().expect("scalar");
            assert!((v - 1.0).abs() < 1e-5, "aux={v} expected 1.0");
        }
    }

    #[test]
    fn aux_penalises_correlated_load_and_probability() {
        let dev = Device::Cpu;
        let n = 4;
        // all assignments on expert 0 (share 1.0), and the router agrees.
        let f = vec![1.0f32, 0.0, 0.0, 0.0];
        let p: Vec<Tensor> = (0..n)
            .map(|i| Tensor::new(if i == 0 { 1.0f32 } else { 0.0 }, &dev).expect("scalar"))
            .collect();
        let aux = switch_aux_loss(n, &f, &p, &dev)
            .expect("aux")
            .to_scalar::<f32>()
            .expect("scalar");
        assert!(
            aux > 1.0,
            "aligned imbalance aux {aux} should exceed the balanced value 1.0"
        );
    }

    #[test]
    fn load_fractions_sum_to_one() {
        // pure arithmetic check of the normalisation used in forward()
        let counts = [3.0f32, 5.0, 0.0, 8.0];
        let assignments: f32 = counts.iter().sum();
        let load: Vec<f32> = counts.iter().map(|c| c / assignments).collect();
        let s: f32 = load.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
    }

    #[test]
    fn expert_share_bounds() {
        assert!(expert_shares_within_bounds(&[0.25, 0.25, 0.25, 0.25]));
        assert!(expert_shares_within_bounds(&[0.10, 0.30, 0.20, 0.40]));
        // 5% is below the 10% floor
        assert!(!expert_shares_within_bounds(&[0.05, 0.35, 0.30, 0.30]));
        // 45% is above the 40% ceiling
        assert!(!expert_shares_within_bounds(&[0.45, 0.20, 0.20, 0.15]));
        // a dense layer has a single trivial share
        assert!(expert_shares_within_bounds(&[1.0]));
    }
}
