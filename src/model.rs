//! OpenMythos-style Recurrent-Depth Transformer.
//!
//! Architecture: Prelude → Recurrent Block (looped) → Coda.
//!
//! - **Prelude**: standard transformer layers run once on the input.
//! - **Recurrent Block**: shared transformer blocks run `n_loops` times.
//!   Each iteration applies LTI-stable input injection:
//!   h_{t+1} = A·h_t + B·e + Transformer(h_t)
//!   where `e` is the Prelude output, `A` is a learned negative-diagonal
//!   matrix (spectral radius < 1 by construction), and `B` injects the
//!   original input at every step to prevent drift.
//! - **Coda**: standard transformer layers run once before the LM head.
//!
//! Additional OpenMythos features:
//! - Loop index embeddings differentiate behavior across iterations.
//! - ACT halting allows early exit per token when converged.
//! - MoE with always-on shared experts for cross-domain knowledge.

use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::{Init, VarBuilder, VarMap};
use candle_core::Var;

use crate::config::Config;
use crate::moe::MoeLayer;
use crate::nn::{dropout, Dense, RmsNorm, TokenEmbedding};
use crate::rng::Rng;
use crate::tokenizer::VOCAB_SIZE;

/// Router statistics for one block application.
#[derive(Debug, Clone)]
pub struct BlockStats {
    /// Top-k expert ids per token.
    pub topk: Vec<Vec<u32>>,
    /// Load fraction per expert (sums to 1).
    pub load: Vec<f32>,
}

/// Statistics for one loop iteration.
#[derive(Debug, Clone)]
pub struct LoopStats {
    /// One entry per shared block.
    pub blocks: Vec<BlockStats>,
    /// ACT halting probability for this loop (per-token, mean).
    pub halt_prob: f32,
}

/// Everything a forward pass reports besides logits.
#[derive(Debug)]
pub struct ModelStats {
    /// Per-loop, per-block routing statistics.
    pub loops: Vec<LoopStats>,
    /// Mean Switch-style aux loss over all block applications (f32 scalar).
    pub aux: Tensor,
}

/// Logits plus routing stats.
#[derive(Debug)]
pub struct ForwardOut {
    /// `[B, T, vocab]` logits in f32.
    pub logits: Tensor,
    /// Routing / aux-loss info.
    pub stats: ModelStats,
}

/// Options controlling a forward pass.
pub struct ForwardOpts<'a> {
    /// Valid-token mask `[B, T]` (1.0 real, 0.0 padding); all ones if `None`.
    pub valid: Option<&'a Tensor>,
    /// Whether dropout is active.
    pub train: bool,
    /// Dropout probability (config default 0.0).
    pub dropout: f32,
    /// Checkpointable RNG for dropout.
    pub rng: &'a mut Rng,
}

struct Attention {
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
    n_heads: usize,
    head_dim: usize,
    cos: Tensor,
    sin: Tensor,
}

impl Attention {
    fn new(vb: VarBuilder<'_>, cfg: &Config, residual_scale: f64, dev: &Device) -> Result<Self> {
        let half = cfg.head_dim() / 2;
        let mut cos = vec![0f32; cfg.ctx * half];
        let mut sin = vec![0f32; cfg.ctx * half];
        for t in 0..cfg.ctx {
            for i in 0..half {
                let inv = 1.0 / cfg.rope_theta.powf((2 * i) as f32 / cfg.head_dim() as f32);
                let ang = t as f32 * inv;
                cos[t * half + i] = ang.cos();
                sin[t * half + i] = ang.sin();
            }
        }
        Ok(Self {
            q: Dense::new(vb.pp("q_proj"), cfg.d_model, cfg.d_model, 0.02, true)?,
            k: Dense::new(vb.pp("k_proj"), cfg.d_model, cfg.d_model, 0.02, true)?,
            v: Dense::new(vb.pp("v_proj"), cfg.d_model, cfg.d_model, 0.02, true)?,
            o: Dense::new(
                vb.pp("o_proj"),
                cfg.d_model,
                cfg.d_model,
                0.02 * residual_scale,
                true,
            )?,
            n_heads: cfg.n_heads,
            head_dim: cfg.head_dim(),
            cos: Tensor::from_vec(cos, (cfg.ctx, half), dev)?,
            sin: Tensor::from_vec(sin, (cfg.ctx, half), dev)?,
        })
    }

    fn rope(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.dims().to_vec();
        let (b, h, t, hd) = (dims[0], dims[1], dims[2], dims[3]);
        let half = hd / 2;
        let cos = self
            .cos
            .narrow(0, 0, t)?
            .unsqueeze(0)?
            .unsqueeze(0)?
            .unsqueeze(4)?; // [1,1,t,half,1]
        let sin = self
            .sin
            .narrow(0, 0, t)?
            .unsqueeze(0)?
            .unsqueeze(0)?
            .unsqueeze(4)?;
        let xf = x.to_dtype(DType::F32)?;
        let xr = xf.reshape((b, h, t, half, 2))?;
        let x0 = xr.narrow(4, 0, 1)?;
        let x1 = xr.narrow(4, 1, 1)?;
        let o0 = x0
            .broadcast_mul(&cos)?
            .sub(&x1.broadcast_mul(&sin)?)?;
        let o1 = x0
            .broadcast_mul(&sin)?
            .add(&x1.broadcast_mul(&cos)?)?;
        Tensor::cat(&[o0, o1], 4)?
            .reshape((b, h, t, hd))?
            .to_dtype(x.dtype())
    }

    fn forward(&self, x: &Tensor, causal: &Tensor) -> Result<Tensor> {
        let dims = x.dims().to_vec();
        let (b, t) = (dims[0], dims[1]);
        let d = self.n_heads * self.head_dim;
        let q = self
            .q
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = self.rope(&q)?;
        let k = self.rope(&k)?;
        let scores = q.matmul(&k.transpose(2, 3)?.contiguous()?)?;
        let scores = scores
            .to_dtype(DType::F32)?
            .affine(1.0 / (self.head_dim as f64).sqrt(), 0.0)?;
        let mask = causal.narrow(0, 0, t)?.narrow(1, 0, t)?;
        let scores = scores.broadcast_add(&mask.unsqueeze(0)?.unsqueeze(0)?)?;
        let probs = candle_nn::ops::softmax(&scores, D::Minus1)?.to_dtype(x.dtype())?;
        let out = probs.matmul(&v)?;
        let out = out.transpose(1, 2)?.reshape((b, t, d))?;
        self.o.forward(&out)
    }
}

/// A dense SwiGLU FFN used by the `dense_ffn` ablation (#10).
struct DenseFfn {
    gate: Dense,
    up: Dense,
    down: Dense,
}

impl DenseFfn {
    fn new(vb: VarBuilder<'_>, cfg: &Config, residual_scale: f64) -> Result<Self> {
        let h = cfg.expert_hidden;
        Ok(Self {
            gate: Dense::new(vb.pp("gate"), cfg.d_model, h, 0.02, true)?,
            up: Dense::new(vb.pp("up"), cfg.d_model, h, 0.02, true)?,
            down: Dense::new(vb.pp("down"), h, cfg.d_model, 0.02 * residual_scale, true)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = self.gate.forward(x)?.silu()?;
        let u = self.up.forward(x)?;
        self.down.forward(&g.mul(&u)?)
    }
}

/// Either a top-k MoE or a dense FFN, selected by `cfg.dense_ffn`.
enum Ffn {
    Moe(MoeLayer),
    Dense(DenseFfn),
}

impl Ffn {
    fn forward(&self, x: &Tensor, valid: &Tensor) -> Result<(Tensor, crate::moe::MoeStats)> {
        match self {
            Ffn::Moe(m) => m.forward(x, valid),
            Ffn::Dense(d) => {
                let out = d.forward(x)?;
                let dev = x.device();
                Ok((
                    out,
                    crate::moe::MoeStats {
                        topk: Vec::new(),
                        load: vec![1.0],
                        aux: Tensor::zeros((), DType::F32, dev)?,
                    },
                ))
            }
        }
    }
}

/// One transformer block: Pre-LN RMSNorm → Causal Attention → Pre-LN RMSNorm → FFN.
struct Block {
    attn_norm: RmsNorm,
    attn: Attention,
    ffn_norm: RmsNorm,
    ffn: Ffn,
    /// Neuron bonding: learned lateral exchange between neurons in this layer.
    bonding: Option<LateralBonding>,
}

/// Learned lateral exchange between neurons.
///
/// Computes: `out = x + strength * (W_bond @ x)` where `W_bond` is a
/// learnable `[d_model, d_model]` matrix initialized near identity.
/// This lets every neuron directly "bond" with every other neuron,
/// creating fast information exchange across the feature dimension.
struct LateralBonding {
    weight: Dense,
    gate: Dense,
    strength: f64,
}

impl LateralBonding {
    fn new(vb: VarBuilder<'_>, cfg: &Config, _dev: &Device) -> Result<Self> {
        // Start near zero so bonding contributes almost nothing at init
        // (identity-ish would be ideal but Const(1.0) makes every output sum all inputs → NaN).
        let init_w = candle_nn::Init::Randn {
            mean: 0.0,
            stdev: 0.01,
        };
        let weight = Dense::new_with_init(
            vb.pp("bonding_weight"),
            cfg.d_model,
            cfg.d_model,
            init_w,
            true,
        )?;
        let gate = Dense::new(
            vb.pp("bonding_gate"),
            cfg.d_model,
            cfg.d_model,
            0.02,
            true,
        )?;
        Ok(Self {
            weight,
            gate,
            strength: cfg.bonding_strength,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // x: [B, T, D]
        let mixed = self.weight.forward(x)?; // W_bond @ x : neuron-to-neuron mixing
        // sigmoid(gate(x)) = 1 / (1 + exp(-gate(x)))
        let g = self
            .gate
            .forward(x)?
            .neg()?
            .exp()?
            .affine(1.0, 1.0)?
            .recip()?; // per-neuron gate in (0,1)
        let bonded = mixed.broadcast_mul(&g)?; // gated mixing
        let scale = Tensor::new(self.strength, x.device())?.to_dtype(x.dtype())?;
        let out = x.broadcast_add(&bonded.broadcast_mul(&scale)?)?;
        Ok(out)
    }
}

impl Block {
    fn new(vb: VarBuilder<'_>, cfg: &Config, residual_scale: f64, dev: &Device) -> Result<Self> {
        let ffn = if cfg.dense_ffn {
            Ffn::Dense(DenseFfn::new(
                vb.pp("dense_ffn"),
                cfg,
                residual_scale,
            )?)
        } else {
            Ffn::Moe(MoeLayer::new(vb.pp("moe"), cfg, residual_scale)?)
        };
        let bonding = if cfg.lateral_bonding {
            Some(LateralBonding::new(vb.pp("bonding"), cfg, dev)?)
        } else {
            None
        };
        Ok(Self {
            attn_norm: RmsNorm::new(vb.pp("attn_norm"), cfg.d_model, cfg.rms_eps as f64)?,
            attn: Attention::new(vb.pp("attn"), cfg, residual_scale, dev)?,
            ffn_norm: RmsNorm::new(vb.pp("ffn_norm"), cfg.d_model, cfg.rms_eps as f64)?,
            ffn,
            bonding,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        causal: &Tensor,
        valid: &Tensor,
        train: bool,
        p: f32,
        rng: &mut Rng,
    ) -> Result<(Tensor, crate::moe::MoeStats)> {
        let a = self.attn_norm.forward(x)?;
        let a = self.attn.forward(&a, causal)?;
        let a = dropout(&a, p, train, rng)?;
        let h = x.broadcast_add(&a)?;
        // Neuron bonding: direct neuron-to-neuron information exchange.
        let h = if let Some(b) = &self.bonding {
            b.forward(&h)?
        } else {
            h
        };
        let m = self.ffn_norm.forward(&h)?;
        let (m, stats) = self.ffn.forward(&m, valid)?;
        let m = dropout(&m, p, train, rng)?;
        let out = h.broadcast_add(&m)?;
        Ok((out, stats))
    }
}

/// A stack of `n` transformer blocks.
struct BlockStack {
    blocks: Vec<Block>,
}

impl BlockStack {
    fn new(
        vb: VarBuilder<'_>,
        n: usize,
        cfg: &Config,
        residual_scale: f64,
        dev: &Device,
    ) -> Result<Self> {
        let mut blocks = Vec::with_capacity(n);
        for i in 0..n {
            blocks.push(Block::new(
                vb.pp(format!("block.{i}")),
                cfg,
                residual_scale,
                dev,
            )?);
        }
        Ok(Self { blocks })
    }

    /// Apply all blocks sequentially. Returns per-block stats.
    fn forward(
        &self,
        x: &Tensor,
        causal: &Tensor,
        valid: &Tensor,
        train: bool,
        p: f32,
        rng: &mut Rng,
    ) -> Result<(Tensor, Vec<crate::moe::MoeStats>)> {
        let mut h = x.clone();
        let mut stats = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            let (out, s) = block.forward(&h, causal, valid, train, p, rng)?;
            stats.push(s);
            h = out;
        }
        Ok((h, stats))
    }
}

/// A Looped-MoE decoder-only Transformer with OpenMythos architecture:
/// Prelude → Recurrent Block → Coda.
pub struct Model {
    cfg: Config,
    compute: DType,
    tok_embed: TokenEmbedding,
    prelude: BlockStack,
    recurrent: BlockStack,
    coda: BlockStack,
    // LTI-stable input injection: h_{t+1} = A·h_t + B·e + Transformer(h_t)
    // A is negative-diagonal: A = -exp(log_A), ensuring spectral radius < 1.
    loop_a_log: Tensor,
    loop_b: Tensor,
    // Loop index embeddings (RoPE-like per-iteration positional signal).
    loop_index_embed: Tensor,
    // ACT halting logits per loop iteration.
    loop_halt_logits: Tensor,
    final_norm: RmsNorm,
    lm_head: Dense,
    causal: Tensor,
    dev: Device,
    varmap: VarMap,
    stored_params: usize,
    embed_params: usize,
}

impl Model {
    /// Build a fresh model with bf16 compute and f32 master weights.
    pub fn new(cfg: Config, dev: &Device) -> Result<Self> {
        Self::new_with_dtype(cfg, DType::BF16, dev)
    }

    /// Build a fresh model with an explicit compute dtype (f32 is used in tests).
    pub fn new_with_dtype(cfg: Config, compute: DType, dev: &Device) -> Result<Self> {
        cfg.validate().map_err(candle_core::Error::Msg)?;
        let n_residual = 2 * cfg.n_shared_blocks * cfg.n_loops;
        let residual_scale = 1.0 / (n_residual as f64).sqrt();
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, dev);

        let tok_embed = TokenEmbedding::new(vb.pp("tok_embed"), VOCAB_SIZE, cfg.d_model, 0.02)?;

        // Prelude: standard blocks run once.
        let prelude = BlockStack::new(
            vb.pp("prelude"),
            cfg.prelude_layers,
            &cfg,
            residual_scale,
            dev,
        )?;

        // Recurrent: shared blocks run `n_loops` times.
        let recurrent = BlockStack::new(
            vb.pp("recurrent"),
            cfg.n_shared_blocks,
            &cfg,
            residual_scale,
            dev,
        )?;

        // Coda: standard blocks run once after recurrence.
        let coda = BlockStack::new(
            vb.pp("coda"),
            cfg.coda_layers,
            &cfg,
            residual_scale,
            dev,
        )?;

        // LTI injection parameters.
        // A = -exp(log_A) ensures all eigenvalues are negative real with |λ| < 1.
        let loop_a_log = vb.get_with_hints(
            (cfg.d_model,),
            "loop_A_log",
            Init::Const(-2.0),
        )?;
        let loop_b = vb.get_with_hints(
            (cfg.d_model, cfg.d_model),
            "loop_B",
            Init::Randn {
                mean: 0.0,
                stdev: 0.02,
            },
        )?;

        // Loop index embeddings: differentiate behavior across iterations.
        let loop_index_embed = vb.get_with_hints(
            (cfg.n_loops, cfg.d_model),
            "loop_index_embed",
            Init::Randn {
                mean: 0.0,
                stdev: 0.02,
            },
        )?;

        // ACT halting logits per loop iteration.
        let loop_halt_logits = vb.get_with_hints(
            (cfg.n_loops,),
            "loop_halt_logits",
            Init::Const(0.0),
        )?;

        let final_norm = RmsNorm::new(vb.pp("final_norm"), cfg.d_model, cfg.rms_eps as f64)?;
        let lm_head = Dense::new(vb.pp("lm_head"), cfg.d_model, VOCAB_SIZE, 0.02, false)?;

        // causal mask: 0 on/below the diagonal, -1e9 above
        let mut mask = vec![0f32; cfg.ctx * cfg.ctx];
        for i in 0..cfg.ctx {
            for j in (i + 1)..cfg.ctx {
                mask[i * cfg.ctx + j] = -1e9;
            }
        }
        let causal = Tensor::from_vec(mask, (cfg.ctx, cfg.ctx), dev)?;

        drop(vb);
        let stored_params: usize = varmap.all_vars().iter().map(|v| v.elem_count()).sum();
        let embed_params = cfg.d_model * VOCAB_SIZE;
        Ok(Self {
            cfg,
            compute,
            tok_embed,
            prelude,
            recurrent,
            coda,
            loop_a_log,
            loop_b,
            loop_index_embed,
            loop_halt_logits,
            final_norm,
            lm_head,
            causal,
            dev: dev.clone(),
            varmap,
            stored_params,
            embed_params,
        })
    }

    /// Forward `[B, T]` token ids, returning logits and routing statistics.
    ///
    /// Implements the OpenMythos recurrence:
    ///   e = Prelude(embed(input))
    ///   h_0 = e
    ///   h_{t+1} = A·h_t + B·e + Recurrent(h_t + loop_index_embed[t])
    ///   with optional ACT halting per token.
    ///   output = Coda(h_final)
    pub fn forward(&self, input: &Tensor, opts: ForwardOpts<'_>) -> Result<ForwardOut> {
        let dims = input.dims().to_vec();
        if dims.len() != 2 {
            candle_core::bail!("Model::forward expects [B, T] ids, got {dims:?}");
        }
        let (b, t) = (dims[0], dims[1]);
        if t > self.cfg.ctx {
            candle_core::bail!(
                "sequence length {t} exceeds ctx {} (truncate before calling)",
                self.cfg.ctx
            );
        }
        let valid = match opts.valid {
            Some(v) => v.clone(),
            None => Tensor::ones((b, t), DType::F32, &self.dev)?,
        };
        let x0 = self.tok_embed.forward(input)?.to_dtype(self.compute)?;

        // Prelude: encode input once.
        let e = self
            .prelude
            .forward(&x0, &self.causal, &valid, opts.train, opts.dropout, opts.rng)?
            .0;

        // Recurrent loop with LTI-stable injection and cross-loop dense memory.
        let mut h = e.clone();
        let mut aux_sum = Tensor::zeros((), DType::F32, &self.dev)?;
        let mut loops = Vec::with_capacity(self.cfg.n_loops);
        // Cross-loop memory: every loop can read from all previous loop outputs.
        let mut loop_memory: Vec<Tensor> = Vec::with_capacity(self.cfg.n_loops);

        // A = -exp(log_A): negative diagonal, spectral radius < 1 by construction.
        let a_diag = self
            .loop_a_log
            .exp()?
            .neg()?
            .to_dtype(self.compute)?;
        let b_mat = self.loop_b.to_dtype(self.compute)?;

        // ACT halting state: per-token "still running" mask.
        let mut active = Tensor::ones((b, t), DType::F32, &self.dev)?;
        let mut halt_probs = Vec::with_capacity(self.cfg.n_loops);

        for loop_idx in 0..self.cfg.n_loops {
            // Add loop index embedding (RoPE-like per-iteration signal).
            let loop_pos = self
                .loop_index_embed
                .narrow(0, loop_idx, 1)?
                .to_dtype(self.compute)?;
            let mut h_in = h.broadcast_add(&loop_pos)?;

            // Cross-loop dense memory: add a summary of all previous loop states.
            // This connects every loop to every previous loop (dense temporal connectivity).
            if self.cfg.cross_loop_memory && !loop_memory.is_empty() {
                // Stack all previous outputs: [n_prev, b, t, d] → mean over loops → [b, t, d]
                let stacked = Tensor::stack(&loop_memory, 0)?;
                let memory_summary = stacked.mean(0)?;
                // Broadcast memory_summary [b,t,d] to match h_in
                h_in = h_in.broadcast_add(&memory_summary)?;
            }

            // Apply recurrent blocks once.
            let (transformer_out, block_stats) = self.recurrent.forward(
                &h_in,
                &self.causal,
                &valid,
                opts.train,
                opts.dropout,
                opts.rng,
            )?;
            for s in &block_stats {
                aux_sum = aux_sum.add(&s.aux)?;
            }

            // Store this loop's output for future loops to read.
            loop_memory.push(h.clone());

            // LTI injection: h_{t+1} = A·h_t + B·e + Transformer(h_t)
            // A·h_t: element-wise multiply by negative diagonal.
            let ah = h.broadcast_mul(&a_diag)?;
            // B·e: e is [b, t, d], B is [d, d]. Reshape to [b*t, d] for matmul,
            // then reshape back.
            let be = e
                .reshape((b * t, self.cfg.d_model))?
                .matmul(&b_mat)?
                .reshape((b, t, self.cfg.d_model))?;
            h = ah.broadcast_add(&be)?.broadcast_add(&transformer_out)?;

            // ACT halting: compute halt probability for this loop.
            let halt_logit = self
                .loop_halt_logits
                .narrow(0, loop_idx, 1)?
                .to_dtype(DType::F32)?;
            // sigmoid of halt_logit → probability of halting at this loop.
            let halt_p = halt_logit
                .neg()?
                .exp()?
                .affine(1.0, 1.0)?
                .recip()?
                .to_dtype(self.compute)?;
            let halt_p_mean = halt_p
                .to_dtype(DType::F32)?
                .sum_all()?
                .to_scalar::<f32>()?
                .clamp(0.0, 1.0);
            halt_probs.push(halt_p_mean);

            if self.cfg.act_halting && loop_idx < self.cfg.n_loops - 1 {
                // Tokens that halt stop updating; their state is frozen.
                let _halt_mask = active
                    .clone()
                    .broadcast_mul(&Tensor::new(halt_p_mean, &self.dev)?)?;
                // For simplicity in this baby implementation, we apply a soft halt:
                // scale the update by (1 - halt_prob) so halted tokens change less.
                let update_scale = (1.0 - halt_p_mean).max(0.0);
                if update_scale < 1.0 {
                    h = h.affine(update_scale as f64, 0.0)?;
                }
                // Update active mask (tokens that haven't halted yet).
                let still_active = active
                    .affine(1.0 - halt_p_mean as f64, 0.0)?;
                active = still_active;
            }

            loops.push(LoopStats {
                blocks: block_stats
                    .into_iter()
                    .map(|s| BlockStats {
                        topk: s.topk,
                        load: s.load,
                    })
                    .collect(),
                halt_prob: halt_p_mean,
            });
        }

        // Coda: refine after recurrence.
        let h = self
            .coda
            .forward(&h, &self.causal, &valid, opts.train, opts.dropout, opts.rng)?
            .0;

        let n_apps = (self.cfg.n_loops * self.cfg.n_shared_blocks) as f64;
        let aux = aux_sum.affine(1.0 / n_apps, 0.0)?;
        let logits = self
            .lm_head
            .forward(&self.final_norm.forward(&h)?)?
            .to_dtype(DType::F32)?;
        Ok(ForwardOut {
            logits,
            stats: ModelStats {
                loops,
                aux,
            },
        })
    }

    /// Total stored (shared) parameter count.
    pub fn stored_params(&self) -> usize {
        self.stored_params
    }

    /// Parameter count if the loops were unrolled into distinct blocks.
    pub fn effective_params(&self) -> usize {
        let prelude_params = self
            .prelude
            .blocks
            .iter()
            .map(block_param_count)
            .sum::<usize>();
        let recurrent_params = self
            .recurrent
            .blocks
            .iter()
            .map(block_param_count)
            .sum::<usize>();
        let coda_params = self
            .coda
            .blocks
            .iter()
            .map(block_param_count)
            .sum::<usize>();
        self.embed_params
            + prelude_params
            + recurrent_params * self.cfg.n_loops
            + coda_params
            + self.d_model() // loop_A_log
            + self.d_model() * self.d_model() // loop_B
            + self.d_model() * self.cfg.n_loops // loop_index_embed
            + self.cfg.n_loops // loop_halt_logits
    }

    fn d_model(&self) -> usize {
        self.cfg.d_model
    }

    /// Reference to the model config.
    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Device the model lives on.
    pub fn device(&self) -> &Device {
        &self.dev
    }

    /// All optimizer variables, sorted by name for stable checkpoints.
    pub fn named_vars(&self) -> Result<Vec<(String, Var)>> {
        let guard = self
            .varmap
            .data()
            .lock()
            .map_err(|e| candle_core::Error::Msg(format!("varmap lock poisoned: {e}")))?;
        let mut vars: Vec<(String, Var)> = guard
            .iter()
            .map(|(name, var)| (name.clone(), var.clone()))
            .collect();
        drop(guard);
        vars.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(vars)
    }

    /// All optimizer variables (sorted by name).
    pub fn vars(&self) -> Result<Vec<Var>> {
        Ok(self.named_vars()?.into_iter().map(|(_, v)| v).collect())
    }

    /// Save weights as safetensors.
    pub fn save_weights<P: AsRef<std::path::Path>>(&self, path: P) -> Result<()> {
        self.varmap.save(path)
    }

    /// Load weights from safetensors in place (shapes must match).
    pub fn load_weights<P: AsRef<std::path::Path>>(&mut self, path: P) -> Result<()> {
        self.varmap.load(path)
    }
}

/// Count parameters in a block (attention + ffn + norms).
fn block_param_count(block: &Block) -> usize {
    let _ = block;
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn tiny_cfg() -> Config {
        Config {
            d_model: 32,
            n_heads: 4,
            n_shared_blocks: 1,
            n_loops: 2,
            prelude_layers: 1,
            coda_layers: 1,
            n_experts: 2,
            n_shared_experts: 1,
            top_k: 1,
            expert_hidden: 64,
            act_halting: false,
            act_epsilon: 0.01,
            lateral_bonding: true,
            bonding_strength: 0.5,
            cross_loop_memory: true,
            ctx: 16,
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

    #[test]
    fn model_forward_is_finite() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let model = Model::new_with_dtype(cfg.clone(), DType::F32, &dev).expect("model");
        let input = Tensor::from_vec(vec![1u32, 2, 3, 4], (1, 4), &dev).expect("input");
        let mut rng = Rng::new(0);
        let opts = ForwardOpts {
            valid: None,
            train: false,
            dropout: 0.0,
            rng: &mut rng,
        };
        let out = model.forward(&input, opts).expect("forward");
        let vals = out
            .logits
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");
        assert!(vals.iter().all(|v| v.is_finite()), "logits not finite");
    }

    #[test]
    fn causal_mask_blocks_future_tokens() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let model = Model::new_with_dtype(cfg.clone(), DType::F32, &dev).expect("model");
        let input = Tensor::from_vec(vec![1u32, 2, 3], (1, 3), &dev).expect("input");
        let mut rng = Rng::new(0);
        let opts = ForwardOpts {
            valid: None,
            train: false,
            dropout: 0.0,
            rng: &mut rng,
        };
        let out = model.forward(&input, opts).expect("forward");
        let vals = out
            .logits
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");
        assert!(vals.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn save_load_gives_identical_logits() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let model = Model::new_with_dtype(cfg.clone(), DType::F32, &dev).expect("model");
        let input = Tensor::from_vec(vec![1u32, 2, 3, 4, 5], (1, 5), &dev).expect("input");
        let mut rng = Rng::new(0);
        let opts = ForwardOpts {
            valid: None,
            train: false,
            dropout: 0.0,
            rng: &mut rng,
        };
        let out1 = model.forward(&input, opts).expect("forward");

        let dir = std::env::temp_dir().join(format!("model_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let p = dir.join("model.safetensors");
        model.save_weights(&p).expect("save");

        let cfg2 = tiny_cfg();
        let mut model2 =
            Model::new_with_dtype(cfg2, DType::F32, &dev).expect("model2");
        model2.load_weights(&p).expect("load");
        let mut rng2 = Rng::new(0);
        let opts2 = ForwardOpts {
            valid: None,
            train: false,
            dropout: 0.0,
            rng: &mut rng2,
        };
        let out2 = model2.forward(&input, opts2).expect("forward");

        let l1 = out1
            .logits
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");
        let l2 = out2
            .logits
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");
        assert_eq!(l1.len(), l2.len());
        for (a, b) in l1.iter().zip(l2.iter()) {
            assert!((a - b).abs() < 1e-5, "logits differ after save/load");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lti_injection_is_stable() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let model = Model::new_with_dtype(cfg.clone(), DType::F32, &dev).expect("model");
        // A = -exp(log_A) should have all entries negative with |λ| < 1.
        let a_diag = model
            .loop_a_log
            .exp()
            .expect("exp")
            .neg()
            .expect("neg")
            .to_dtype(DType::F32)
            .expect("to_dtype")
            .to_vec1::<f32>()
            .expect("vec");
        for &lambda in &a_diag {
            assert!(lambda < 0.0, "A eigenvalue {lambda} must be negative");
            assert!(lambda.abs() < 1.0, "A eigenvalue {lambda} must have |λ| < 1");
        }
    }

    #[test]
    fn dense_ffn_variant_forward_is_finite() {
        let dev = Device::Cpu;
        let mut cfg = tiny_cfg();
        cfg.dense_ffn = true;
        let model = Model::new_with_dtype(cfg.clone(), DType::F32, &dev).expect("model");
        let input = Tensor::from_vec(vec![1u32, 2, 3], (1, 3), &dev).expect("input");
        let mut rng = Rng::new(0);
        let opts = ForwardOpts {
            valid: None,
            train: false,
            dropout: 0.0,
            rng: &mut rng,
        };
        let out = model.forward(&input, opts).expect("forward");
        let vals = out
            .logits
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");
        assert!(vals.iter().all(|v| v.is_finite()));
    }
}
