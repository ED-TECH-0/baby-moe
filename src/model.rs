//! The Looped-MoE decoder: shared blocks re-applied with loop embeddings and
//! input re-injection, causal attention with RoPE, and a top-k MoE FFN.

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
            .transpose(1, 2)?.contiguous()?;
        let k = self
            .k
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?.contiguous()?;
        let v = self
            .v
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?.contiguous()?;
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

struct Block {
    attn_norm: RmsNorm,
    attn: Attention,
    ffn_norm: RmsNorm,
    ffn: Ffn,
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
        Ok(Self {
            attn_norm: RmsNorm::new(vb.pp("attn_norm"), cfg.d_model, cfg.rms_eps as f64)?,
            attn: Attention::new(vb.pp("attn"), cfg, residual_scale, dev)?,
            ffn_norm: RmsNorm::new(vb.pp("ffn_norm"), cfg.d_model, cfg.rms_eps as f64)?,
            ffn,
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
        let m = self.ffn_norm.forward(&h)?;
        let (m, stats) = self.ffn.forward(&m, valid)?;
        let m = dropout(&m, p, train, rng)?;
        let out = h.broadcast_add(&m)?;
        Ok((out, stats))
    }
}

/// A Looped-MoE decoder-only Transformer.
pub struct Model {
    cfg: Config,
    compute: DType,
    tok_embed: TokenEmbedding,
    blocks: Vec<Block>,
    loop_embed: Tensor,
    loop_gate: Tensor,
    loop_norms: Vec<RmsNorm>,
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
        let mut blocks = Vec::with_capacity(cfg.n_shared_blocks);
        for i in 0..cfg.n_shared_blocks {
            blocks.push(Block::new(
                vb.pp(format!("block.{i}")),
                &cfg,
                residual_scale,
                dev,
            )?);
        }
        let loop_embed = vb.get_with_hints(
            (cfg.n_loops, cfg.d_model),
            "loop_embed",
            Init::Randn {
                mean: 0.0,
                stdev: 0.02,
            },
        )?;
        let loop_gate = vb.get_with_hints(
            (cfg.n_loops, cfg.d_model),
            "loop_gate",
            Init::Const(0.0),
        )?;
        let mut loop_norms = Vec::with_capacity(cfg.n_loops);
        for i in 0..cfg.n_loops {
            loop_norms.push(RmsNorm::new(
                vb.pp(format!("loop_norm.{i}")),
                cfg.d_model,
                cfg.rms_eps as f64,
            )?);
        }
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
            blocks,
            loop_embed,
            loop_gate,
            loop_norms,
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
        let mut h = x0.clone();
        let mut aux_sum = Tensor::zeros((), DType::F32, &self.dev)?;
        let mut loops = Vec::with_capacity(self.cfg.n_loops);

        for loop_idx in 0..self.cfg.n_loops {
            let e = self
                .loop_embed
                .narrow(0, loop_idx, 1)?
                .to_dtype(self.compute)?;
            h = h.broadcast_add(&e)?;
            h = self.loop_norms[loop_idx].forward(&h)?;

            let mut block_stats = Vec::with_capacity(self.blocks.len());
            for block in &self.blocks {
                let (out, stats) = block.forward(
                    &h,
                    &self.causal,
                    &valid,
                    opts.train,
                    opts.dropout,
                    opts.rng,
                )?;
                aux_sum = aux_sum.add(&stats.aux)?;
                block_stats.push(BlockStats {
                    topk: stats.topk,
                    load: stats.load,
                });
                h = out;
            }
            loops.push(LoopStats {
                blocks: block_stats,
            });

            // learned gate re-injecting the original embedding
            let g = self
                .loop_gate
                .narrow(0, loop_idx, 1)?
                .to_dtype(DType::F32)?;
            let g = g.neg()?.exp()?.affine(1.0, 1.0)?.recip()?; // sigmoid
            let g = g.to_dtype(self.compute)?;
            h = h.broadcast_add(&x0.broadcast_mul(&g)?)?;
        }

        let n_apps = (self.cfg.n_loops * self.cfg.n_shared_blocks) as f64;
        let aux = aux_sum.affine(1.0 / n_apps, 0.0)?;
        let logits = self
            .lm_head
            .forward(&self.final_norm.forward(&h)?)?
            .to_dtype(DType::F32)?;
        Ok(ForwardOut {
            logits,
            stats: ModelStats { loops, aux },
        })
    }

    /// Total stored (shared) parameter count.
    pub fn stored_params(&self) -> usize {
        self.stored_params
    }

    /// Parameter count if the loops were unrolled into distinct blocks.
    pub fn effective_params(&self) -> usize {
        self.embed_params + (self.stored_params - self.embed_params) * self.cfg.n_loops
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
            n_experts: 2,
            top_k: 1,
            expert_hidden: 64,
            ctx: 16,
            ..Config::default()
        }
    }

    fn fwd(model: &Model, ids: &[u32], b: usize, t: usize, dev: &Device) -> Tensor {
        let input = Tensor::from_vec(ids.to_vec(), (b, t), dev).expect("ids");
        let mut rng = Rng::new(1);
        model
            .forward(
                &input,
                ForwardOpts {
                    valid: None,
                    train: false,
                    dropout: 0.0,
                    rng: &mut rng,
                },
            )
            .expect("forward")
            .logits
    }

    #[test]
    fn dense_ffn_variant_forward_is_finite() {
        let dev = Device::Cpu;
        let mut cfg = tiny_cfg();
        cfg.dense_ffn = true;
        let model = Model::new_with_dtype(cfg, DType::F32, &dev).expect("model");
        let t = 6;
        let ids: Vec<u32> = (0..t as u32).map(|i| 80 + i).collect();
        let logits = fwd(&model, &ids, 1, t, &dev);
        let vals = logits
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");
        assert!(vals.iter().all(|v| v.is_finite()));
        assert!(model.config().dense_ffn);
    }

    #[test]
    fn causal_mask_blocks_future_tokens() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let model = Model::new_with_dtype(cfg.clone(), DType::F32, &dev).expect("model");
        let t = 8;
        let ids: Vec<u32> = (0..t as u32).map(|i| 65 + i).collect();
        let base = fwd(&model, &ids, 1, t, &dev);
        // change only the last token
        let mut alt = ids.clone();
        alt[t - 1] = 90;
        let changed = fwd(&model, &alt, 1, t, &dev);

        let base_prev = base
            .narrow(1, 0, t - 1)
            .expect("prev")
            .to_vec3::<f32>()
            .expect("vec");
        let alt_prev = changed
            .narrow(1, 0, t - 1)
            .expect("prev")
            .to_vec3::<f32>()
            .expect("vec");
        for (a, b) in base_prev[0].iter().zip(alt_prev[0].iter()) {
            for (x, y) in a.iter().zip(b.iter()) {
                assert!((x - y).abs() < 1e-6, "future token leaked: {x} vs {y}");
            }
        }
        // and the last position *must* change
        let last = base.narrow(1, t - 1, 1).expect("last").to_vec3::<f32>().expect("v");
        let last_alt = changed.narrow(1, t - 1, 1).expect("last").to_vec3::<f32>().expect("v");
        let diff: f32 = last[0][0]
            .iter()
            .zip(last_alt[0][0].iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1e-5, "changing the last token must change the last logits");
    }

    #[test]
    fn save_load_gives_identical_logits() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let model = Model::new_with_dtype(cfg.clone(), DType::F32, &dev).expect("model");
        let t = 6;
        let ids: Vec<u32> = (0..t as u32).map(|i| 70 + i).collect();
        let before = fwd(&model, &ids, 1, t, &dev);

        let dir = std::env::temp_dir().join(format!("baby_moe_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("w.safetensors");
        model.save_weights(&path).expect("save");

        let mut loaded = Model::new_with_dtype(cfg, DType::F32, &dev).expect("model2");
        loaded.load_weights(&path).expect("load");
        let after = fwd(&loaded, &ids, 1, t, &dev);
        let a = before.flatten_all().expect("flat").to_vec1::<f32>().expect("v");
        let b = after.flatten_all().expect("flat").to_vec1::<f32>().expect("v");
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() < 1e-6, "checkpoint mismatch {x} vs {y}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
