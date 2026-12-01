//! Milestone 0 smoke test: prove that candle can do a bf16 matmul on the GPU
//! and backpropagate through it, before any real model code exists.
//!
//! Run with: source env.sh && cargo run --release --example smoke

use candle_core::{DType, Device, Module, Result, Tensor, Var};
use candle_nn::Linear;

fn main() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    println!("device: {dev:?}");

    // --- forward: bf16 matmul directly on device -------------------------
    let a = Tensor::randn(0f32, 1f32, (64, 64), &dev)?.to_dtype(DType::BF16)?;
    let b = Tensor::randn(0f32, 1f32, (64, 64), &dev)?.to_dtype(DType::BF16)?;
    let c = a.matmul(&b)?;
    println!("bf16 matmul out: {:?} dtype={:?}", c.dims(), c.dtype());

    // cast back to f32 just to read a number out of it
    let c_f32 = c.to_dtype(DType::F32)?;
    println!("bf16 matmul checksum: {}", c_f32.sum_all()?.to_scalar::<f32>()?);

    // --- backward: f32 master weight, bf16 activations -------------------
    let w_master = Var::randn(0f32, 0.02f32, (64, 64), &dev)?; // f32 master
    let x = Tensor::randn(0f32, 1f32, (32, 64), &dev)?.to_dtype(DType::BF16)?;
    let w_bf16 = w_master.as_tensor().to_dtype(DType::BF16)?;
    let y = x.matmul(&w_bf16)?;
    let loss = y.to_dtype(DType::F32)?.sqr()?.mean_all()?;
    let grads = loss.backward()?;
    let gw = grads
        .get(w_master.as_tensor())
        .ok_or_else(|| candle_core::Error::Msg("no grad for master weight".into()))?;
    println!("loss={}", loss.to_scalar::<f32>()?);
    println!("grad shape={:?} dtype={:?}", gw.dims(), gw.dtype());

    // --- module path (linear layer) --------------------------------------
    let lin = Linear::new(
        Tensor::randn(0f32, 0.02f32, (64, 64), &dev)?,
        Some(Tensor::zeros(64, DType::F32, &dev)?),
    );
    let out = lin.forward(&x.to_dtype(DType::F32)?)?;
    println!("linear out: {:?}", out.dims());

    dev.synchronize()?;
    println!("SMOKE OK");
    Ok(())
}
