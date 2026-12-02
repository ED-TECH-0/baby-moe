//! Model/training configuration, serde-loadable with sensible baby-model defaults.

use serde::{Deserialize, Serialize};

/// Everything needed to rebuild the network and the training recipe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_shared_blocks: usize,
    pub n_loops: usize,
    /// Number of transformer layers before the recurrent loop.
    pub prelude_layers: usize,
    /// Number of transformer layers after the recurrent loop.
    pub coda_layers: usize,
    pub n_experts: usize,
    /// Experts that are always active (OpenMythos style).
    pub n_shared_experts: usize,
    pub top_k: usize,
    pub expert_hidden: usize,
    /// Use Adaptive Computation Time (halt loops early if converged).
    pub act_halting: bool,
    /// Threshold for ACT halting.
    pub act_epsilon: f32,
    /// Enable neuron bonding: learned lateral exchange between neurons in each layer.
    pub lateral_bonding: bool,
    /// Strength of the bonding gate (0 = no bonding, 1 = full mixing).
    pub bonding_strength: f64,
    /// Enable cross-loop dense memory: each loop can read all previous loop states.
    pub cross_loop_memory: bool,
    pub ctx: usize,
    pub dropout: f32,
    /// Weight of the Switch-style load-balancing auxiliary loss.
    pub aux_coef: f32,
    /// Mask cross-entropy to the assistant reply only (`AI:` onward).
    pub mask_user_tokens: bool,
    /// Replace the top-k MoE FFN with a single dense SwiGLU FFN (ablation #10).
    #[serde(default)]
    pub dense_ffn: bool,
    /// RoPE base frequency.
    pub rope_theta: f32,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// Training phase: "pretrain", "sft", "align", or "" (legacy staged mode).
    #[serde(default)]
    pub phase: String,
    /// If true, training refuses to resume this checkpoint unless --unfreeze.
    #[serde(default)]
    pub frozen: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            d_model: 512,
            n_heads: 8,
            n_shared_blocks: 3,
            n_loops: 4,
            prelude_layers: 6,
            coda_layers: 6,
            n_experts: 4,
            n_shared_experts: 1,
            top_k: 2,
            expert_hidden: 1024,
            act_halting: true,
            act_epsilon: 0.01,
            lateral_bonding: true,
            bonding_strength: 0.05,
            cross_loop_memory: true,
            ctx: 512,
            dropout: 0.0,
            aux_coef: 0.01,
            mask_user_tokens: true,
            dense_ffn: false,
            rope_theta: 10_000.0,
            rms_eps: 1e-6,
            phase: String::new(),
            frozen: false,
        }
    }
}

impl Config {
    /// Head width; must divide `d_model` evenly.
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// Validate invariants that would otherwise produce confusing shape errors.
    pub fn validate(&self) -> Result<(), String> {
        if self.d_model % self.n_heads != 0 {
            return Err(format!(
                "d_model ({}) must be divisible by n_heads ({})",
                self.d_model, self.n_heads
            ));
        }
        if self.head_dim() % 2 != 0 {
            return Err(format!(
                "head_dim ({}) must be even for RoPE",
                self.head_dim()
            ));
        }
        if self.top_k == 0 || self.top_k > self.n_experts {
            return Err(format!(
                "top_k ({}) must be in 1..=n_experts ({})",
                self.top_k, self.n_experts
            ));
        }
        if self.n_shared_experts > self.n_experts {
            return Err(format!(
                "n_shared_experts ({}) cannot exceed n_experts ({})",
                self.n_shared_experts, self.n_experts
            ));
        }
        if self.bonding_strength < 0.0 || self.bonding_strength > 1.0 {
            return Err(format!(
                "bonding_strength ({}) must be in 0.0..=1.0",
                self.bonding_strength
            ));
        }
        if self.n_loops == 0 || self.n_shared_blocks == 0 {
            return Err("n_loops and n_shared_blocks must be positive".into());
        }
        Ok(())
    }

    /// Effective depth of the shared recurrent block (shared blocks * loops).
    pub fn effective_recurrent_depth(&self) -> usize {
        self.n_shared_blocks * self.n_loops
    }

    /// Total transformer-depth equivalent including prelude and coda.
    pub fn effective_total_depth(&self) -> usize {
        self.prelude_layers + self.effective_recurrent_depth() + self.coda_layers
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        let c = Config::default();
        c.validate().expect("default config must validate");
        assert_eq!(c.effective_recurrent_depth(), 12);
        assert_eq!(c.effective_total_depth(), 24);
        assert_eq!(c.prelude_layers + c.coda_layers, 12);
        assert_eq!(c.head_dim(), 64);
    }
}
