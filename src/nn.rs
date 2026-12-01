//! Small nn primitives that keep f32 master weights but run in bf16.
//!
//! candle's `Linear` requires matching dtypes, which would force the whole
//! model into f32. These wrappers cast the weight to the activation dtype at
//! call time, so the optimizer still sees f32 masters.

use candle_core::{DType, Result, Tensor};
use candle_nn::{Init, VarBuilder};

/// A bias-optional affine layer with f32 master weights.
#[derive(Debug, Clone)]
pub struct Dense {
    weight: Tensor,
    bias: Option<Tensor>,
    in_dim: usize,
    out_dim: usize,
}

impl Dense {
    /// Create a layer with normal(0, `stdev`) weights and optional zero bias.
    pub fn new(
        vb: VarBuilder<'_>,
        in_dim: usize,
        out_dim: usize,
        stdev: f64,
        bias: bool,
    ) -> Result<Self> {
        let weight = vb.get_with_hints(
            (out_dim, in_dim),
            "weight",
            Init::Randn {
                mean: 0.0,
                stdev,
            },
        )?;
        let bias = if bias {
            Some(vb.get_with_hints(out_dim, "bias", Init::Const(0.0))?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in_dim,
            out_dim,
        })
    }

    /// Create with an explicit f32 Init (used for Xavier router weights).
    pub fn new_with_init(
        vb: VarBuilder<'_>,
        in_dim: usize,
        out_dim: usize,
        w_init: Init,
        bias: bool,
    ) -> Result<Self> {
        let weight = vb.get_with_hints((out_dim, in_dim), "weight", w_init)?;
        let bias = if bias {
            Some(vb.get_with_hints(out_dim, "bias", Init::Const(0.0))?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in_dim,
            out_dim,
        })
    }

    /// Forward over any leading batch dims.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let w = self.weight.to_dtype(dtype)?;
        let dims = x.dims().to_vec();
        let rows: usize = dims[..dims.len() - 1].iter().product();
        let x2 = x.reshape((rows, self.in_dim))?;
        let mut y = x2.matmul(&w.t()?)?;
        if let Some(b) = &self.bias {
            y = y.broadcast_add(&b.to_dtype(dtype)?)?;
        }
        let mut out_dims = dims[..dims.len() - 1].to_vec();
        out_dims.push(self.out_dim);
        y.reshape(out_dims)
    }
}

/// RMSNorm over the last dimension, computed in f32 for stability.
#[derive(Debug, Clone)]
pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    /// Create a norm with unit weights.
    pub fn new(vb: VarBuilder<'_>, dim: usize, eps: f64) -> Result<Self> {
        let weight = vb.get_with_hints(dim, "weight", Init::Const(1.0))?;
        Ok(Self { weight, eps })
    }

    /// Normalize the last dimension and scale by the learned gain.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let out_dtype = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let var = xf.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
        let inv = var.affine(1.0, self.eps)?.sqrt()?.recip()?;
        let normed = xf.broadcast_mul(&inv)?;
        let w = self.weight.to_dtype(DType::F32)?;
        normed.broadcast_mul(&w)?.to_dtype(out_dtype)
    }
}

/// Token embedding: lookup rows of a `[vocab, d_model]` table.
#[derive(Debug, Clone)]
pub struct TokenEmbedding {
    weight: Tensor,
    dim: usize,
}

impl TokenEmbedding {
    /// Create a normal(0, `stdev`) embedding table.
    pub fn new(vb: VarBuilder<'_>, vocab: usize, dim: usize, stdev: f64) -> Result<Self> {
        let weight = vb.get_with_hints(
            (vocab, dim),
            "weight",
            Init::Randn {
                mean: 0.0,
                stdev,
            },
        )?;
        Ok(Self { weight, dim })
    }

    /// Look up ids of shape `[B, T]` into `[B, T, dim]`.
    pub fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        let dims = ids.dims().to_vec();
        let idx = ids.flatten_all()?.to_dtype(DType::U32)?;
        let w = self.weight.to_dtype(DType::F32)?;
        let out = w.index_select(&idx, 0)?;
        let mut out_dims = dims;
        out_dims.push(self.dim);
        out.reshape(out_dims)
    }
}

/// Inverted dropout driven by our checkpointable RNG (no-op when `p == 0`).
pub fn dropout(x: &Tensor, p: f32, train: bool, rng: &mut crate::rng::Rng) -> Result<Tensor> {
    if !train || p <= 0.0 || p >= 1.0 {
        return Ok(x.clone());
    }
    let keep = 1.0 - p;
    let n = x.elem_count();
    let mask: Vec<f32> = (0..n)
        .map(|_| if rng.next_f32() < p { 0.0 } else { 1.0 / keep })
        .collect();
    let mask = Tensor::from_vec(mask, x.shape(), x.device())?.to_dtype(x.dtype())?;
    x.mul(&mask)
}
