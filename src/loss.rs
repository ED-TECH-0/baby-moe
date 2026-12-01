//! Masked cross-entropy and the combined training loss.

use candle_core::{Result, Tensor, D};

use crate::config::Config;
use crate::data::Batch;
use crate::model::{ForwardOpts, Model};
use crate::rng::Rng;

/// Loss terms for one batch, with host scalars for logging.
pub struct LossTerms {
    /// Differentiable total loss `ce + aux_coef * aux` scaled by `1/scale`.
    pub total: Tensor,
    /// Cross-entropy on supervised (reply) tokens.
    pub ce: f32,
    /// Auxiliary load-balancing loss (unweighted).
    pub aux: f32,
    /// Number of supervised tokens.
    pub supervised: usize,
    /// Mean per-expert load fraction across loops and blocks.
    pub load: Vec<f32>,
}

/// Masked cross-entropy: mean NLL over positions where `mask == 1`.
pub fn masked_ce(logits: &Tensor, target: &Tensor, mask: &Tensor) -> Result<(Tensor, f32, usize)> {
    let logp = candle_nn::ops::log_softmax(logits, D::Minus1)?;
    let tgt = target.unsqueeze(2)?;
    let picked = logp.gather(&tgt, 2)?.squeeze(2)?;
    let nll = picked.neg()?.mul(mask)?;
    let n = mask.sum_all()?.to_scalar::<f32>()?;
    let denom = (n as f64).max(1.0);
    let ce = nll.sum_all()?.affine(1.0 / denom, 0.0)?;
    let value = ce.to_scalar::<f32>()?;
    Ok((ce, value, n as usize))
}

/// Run the model on a batch and build the training loss.
pub fn forward_loss(
    model: &Model,
    batch: &Batch,
    cfg: &Config,
    train: bool,
    loss_scale: f64,
    rng: &mut Rng,
) -> Result<LossTerms> {
    let out = model.forward(
        &batch.input,
        ForwardOpts {
            valid: Some(&batch.valid_mask),
            train,
            dropout: cfg.dropout,
            rng,
        },
    )?;
    let (ce, ce_v, supervised) = masked_ce(&out.logits, &batch.target, &batch.loss_mask)?;
    let aux_v = out.stats.aux.to_scalar::<f32>()?;
    if !ce_v.is_finite() || !aux_v.is_finite() {
        candle_core::bail!("non-finite loss: ce={ce_v} aux={aux_v}");
    }
    let total = ce
        .add(&out.stats.aux.affine(cfg.aux_coef as f64, 0.0)?)?
        .affine(1.0 / loss_scale, 0.0)?;
    let mut load = vec![0f32; cfg.n_experts];
    let mut n_blocks = 0usize;
    for lp in &out.stats.loops {
        for bs in &lp.blocks {
            for (i, v) in bs.load.iter().enumerate() {
                if let Some(slot) = load.get_mut(i) {
                    *slot += *v;
                }
            }
            n_blocks += 1;
        }
    }
    if n_blocks > 0 {
        for v in &mut load {
            *v /= n_blocks as f32;
        }
    }
    Ok(LossTerms {
        total,
        ce: ce_v,
        aux: aux_v,
        supervised,
        load,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn masked_ce_ignores_masked_positions() {
        let dev = Device::Cpu;
        // two positions; second is fully masked
        let logits = Tensor::from_vec(
            vec![10.0f32, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0],
            (1, 2, 4),
            &dev,
        )
        .expect("logits");
        let target = Tensor::from_vec(vec![0u32, 0], (1, 2), &dev).expect("target");
        let mask = Tensor::from_vec(vec![1f32, 0.0], (1, 2), &dev).expect("mask");
        let (_ce, v, n) = masked_ce(&logits, &target, &mask).expect("ce");
        assert_eq!(n, 1);
        assert!(v < 0.01, "correct token should have tiny loss, got {v}");
    }
}
