use crate::avx2_q4::{
    matmul_q4_batch, matmul_q4_gemv, matmul_q4_gemv_gate_up_silu_fused, matmul_q4_gemv_prequant,
    matmul_q4_gemv_qkv_fused,
};
use crate::cache::KVCache;
use crate::error::Result;
use crate::q4::{BlockQ8_0, QuantizedTensorQ4_0, quantize_row_q8_0};
use crate::quant::QuantizedTensorQ8_0;
use crate::tensor::Tensor;

pub struct Embedding {
    pub weight: Tensor,
}

pub enum LinearWeight {
    Q8(QuantizedTensorQ8_0),
    Q4(QuantizedTensorQ4_0),
}

impl LinearWeight {
    pub fn out_features(&self) -> usize {
        match self {
            LinearWeight::Q8(w) => w.shape.dims()[0],
            LinearWeight::Q4(w) => w.shape.dims()[0],
        }
    }

    pub fn in_features(&self) -> usize {
        match self {
            LinearWeight::Q8(w) => w.shape.dims()[1],
            LinearWeight::Q4(w) => w.shape.dims()[1],
        }
    }
}

pub struct Linear {
    pub weight: LinearWeight,
    pub bias: Option<Tensor>,
}

pub struct TransformerBlock {
    pub norm1: Tensor,
    pub w_q: Linear,
    pub w_k: Linear,
    pub w_v: Linear,
    pub w_o: Linear,

    pub norm2: Tensor,
    pub ffn_gate: Linear,
    pub ffn_up: Linear,
    pub ffn_down: Linear,
}

/// Reusable per-generation scratch buffers for M=1 decode to avoid heap allocations
/// across all transformer layers and generated tokens.
pub struct DecodeScratch {
    pub x_curr: Tensor,
    pub x_next: Tensor,
    pub x_norm: Tensor,
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub attn_out: Vec<f32>,
    pub attn_scores: Vec<f32>,
    pub gate: Tensor,
    pub up: Tensor,
    pub ffn_out: Tensor,
    pub logits: Tensor,
    pub x_q8: Vec<BlockQ8_0>,
}

impl DecodeScratch {
    pub fn new(
        hidden_dim: usize,
        kv_dim: usize,
        intermediate_dim: usize,
        vocab_size: usize,
        max_seq_len: usize,
    ) -> Result<Self> {
        Ok(Self {
            x_curr: Tensor::new(vec![0.0f32; hidden_dim], vec![1, hidden_dim])?,
            x_next: Tensor::new(vec![0.0f32; hidden_dim], vec![1, hidden_dim])?,
            x_norm: Tensor::new(vec![0.0f32; hidden_dim], vec![1, hidden_dim])?,
            q: Tensor::new(vec![0.0f32; hidden_dim], vec![1, hidden_dim])?,
            k: Tensor::new(vec![0.0f32; kv_dim], vec![1, kv_dim])?,
            v: Tensor::new(vec![0.0f32; kv_dim], vec![1, kv_dim])?,
            attn_out: vec![0.0f32; hidden_dim],
            attn_scores: vec![0.0f32; max_seq_len],
            gate: Tensor::new(vec![0.0f32; intermediate_dim], vec![1, intermediate_dim])?,
            up: Tensor::new(vec![0.0f32; intermediate_dim], vec![1, intermediate_dim])?,
            ffn_out: Tensor::new(vec![0.0f32; hidden_dim], vec![1, hidden_dim])?,
            logits: Tensor::new(vec![0.0f32; vocab_size], vec![1, vocab_size])?,
            x_q8: Vec::with_capacity(hidden_dim.max(intermediate_dim) / 32),
        })
    }
}

fn apply_rope_with_freq(
    data: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    inv_freq: &[f32],
) {
    let half = head_dim / 2;
    for h in 0..num_heads {
        let offset = h * head_dim;
        for i in 0..half {
            let angle = (pos as f32) * inv_freq[i];
            let (sin_a, cos_a) = angle.sin_cos();
            let x0 = data[offset + i];
            let x1 = data[offset + i + half];
            data[offset + i] = x0 * cos_a - x1 * sin_a;
            data[offset + i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

fn rms_norm_rows(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let m = x.shape.dims()[0];
    let hidden_dim = x.shape.dims()[1];
    let mut out = Vec::with_capacity(m * hidden_dim);

    for t in 0..m {
        let row = &x.data[t * hidden_dim..(t + 1) * hidden_dim];
        let mut ss = 0.0f32;
        for &v in row {
            ss += v * v;
        }
        let inv_rms = 1.0 / ((ss / hidden_dim as f32) + eps).sqrt();
        for d in 0..hidden_dim {
            out.push(row[d] * inv_rms * weight.data[d]);
        }
    }
    Tensor::new(out, vec![m, hidden_dim])
}

#[inline]
fn rms_norm_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let dim = x.len();
    let mut ss = 0.0f32;
    for &val in x {
        ss += val * val;
    }
    let inv_rms = 1.0 / ((ss / dim as f32) + eps).sqrt();
    for i in 0..dim {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

#[inline]
fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) {
    for i in 0..gate.len() {
        let g = gate[i];
        let silu_g = g / (1.0 + (-g).exp());
        gate[i] = silu_g * up[i];
    }
}

#[inline]
fn add_assign_slice(dst: &mut [f32], src: &[f32]) {
    for i in 0..dst.len() {
        dst[i] += src[i];
    }
}

impl TransformerBlock {
    pub fn forward(
        &self,
        x: &Tensor,
        pos: usize,
        layer_idx: usize,
        kv_cache: &mut KVCache,
        rope_inv_freq: &[f32],
        rms_eps: f32,
    ) -> Result<Tensor> {
        let hidden_dim = x.shape.dims()[1];
        let head_dim = rope_inv_freq.len() * 2;
        let num_heads = hidden_dim / head_dim;
        let kv_dim = self.w_k.weight.out_features();
        let num_kv_heads = kv_dim / head_dim;

        let norm_x = x.rms_norm(&self.norm1, rms_eps)?;

        let mut q = self.w_q.forward(&norm_x)?;
        let mut k = self.w_k.forward(&norm_x)?;
        let v = self.w_v.forward(&norm_x)?;

        apply_rope_with_freq(&mut q.data, num_heads, head_dim, pos, rope_inv_freq);
        apply_rope_with_freq(&mut k.data, num_kv_heads, head_dim, pos, rope_inv_freq);

        kv_cache.append(layer_idx, &k, &v);

        let attn_out = Tensor::attention_kv_cached(&q, layer_idx, kv_cache)?;

        let proj_out = self.w_o.forward(&attn_out)?;
        let residual_1 = x.add(&proj_out)?;

        let norm_res_1 = residual_1.rms_norm(&self.norm2, rms_eps)?;
        let gate = self.ffn_gate.forward(&norm_res_1)?;
        let activated_gate = gate.silu();
        let up = self.ffn_up.forward(&norm_res_1)?;

        let hidden = activated_gate.mul(&up)?;
        let ffn_out = self.ffn_down.forward(&hidden)?;
        let final_out = residual_1.add(&ffn_out)?;

        Ok(final_out)
    }

    /// Zero-allocation single-token decode pass mutating `scratch.x_curr` in place.
    pub fn forward_scratch(
        &self,
        pos: usize,
        layer_idx: usize,
        kv_cache: &mut KVCache,
        rope_inv_freq: &[f32],
        rms_eps: f32,
        scratch: &mut DecodeScratch,
    ) -> Result<()> {
        let hidden_dim = scratch.x_curr.data.len();
        let head_dim = rope_inv_freq.len() * 2;
        let num_heads = hidden_dim / head_dim;
        let kv_dim = self.w_k.weight.out_features();
        let num_kv_heads = kv_dim / head_dim;

        // 1. Pre-attention RMSNorm + single Q8 quantization for Q, K, and V
        rms_norm_into(
            &scratch.x_curr.data,
            &self.norm1.data,
            rms_eps,
            &mut scratch.x_norm.data,
        );

        match (&self.w_q.weight, &self.w_k.weight, &self.w_v.weight) {
            (LinearWeight::Q4(wq), LinearWeight::Q4(wk), LinearWeight::Q4(wv))
                if self.w_q.bias.is_none()
                    && self.w_k.bias.is_none()
                    && self.w_v.bias.is_none() =>
            {
                scratch.x_q8.clear();
                quantize_row_q8_0(&scratch.x_norm.data, &mut scratch.x_q8);
                matmul_q4_gemv_qkv_fused(
                    &wq.blocks,
                    &wk.blocks,
                    &wv.blocks,
                    hidden_dim,
                    kv_dim,
                    hidden_dim,
                    &scratch.x_q8,
                    &mut scratch.q.data,
                    &mut scratch.k.data,
                    &mut scratch.v.data,
                );
            }
            _ => {
                self.w_q
                    .forward_gemv_into(&scratch.x_norm.data, &mut scratch.q.data)?;
                self.w_k
                    .forward_gemv_into(&scratch.x_norm.data, &mut scratch.k.data)?;
                self.w_v
                    .forward_gemv_into(&scratch.x_norm.data, &mut scratch.v.data)?;
            }
        }

        // 2. RoPE + KV Cache + Zero-Alloc Attention
        apply_rope_with_freq(&mut scratch.q.data, num_heads, head_dim, pos, rope_inv_freq);
        apply_rope_with_freq(
            &mut scratch.k.data,
            num_kv_heads,
            head_dim,
            pos,
            rope_inv_freq,
        );

        kv_cache.append(layer_idx, &scratch.k, &scratch.v);
        Tensor::attention_kv_cached_into(
            &scratch.q.data,
            layer_idx,
            kv_cache,
            &mut scratch.attn_out,
            &mut scratch.attn_scores,
        );

        // 3. Output projection + residual
        if let LinearWeight::Q4(wo) = &self.w_o.weight {
            if self.w_o.bias.is_none() {
                scratch.x_q8.clear();
                quantize_row_q8_0(&scratch.attn_out, &mut scratch.x_q8);
                matmul_q4_gemv_prequant(
                    &wo.blocks,
                    hidden_dim,
                    hidden_dim,
                    &scratch.x_q8,
                    &mut scratch.x_next.data,
                );
            } else {
                self.w_o
                    .forward_gemv_into(&scratch.attn_out, &mut scratch.x_next.data)?;
            }
        } else {
            self.w_o
                .forward_gemv_into(&scratch.attn_out, &mut scratch.x_next.data)?;
        }
        add_assign_slice(&mut scratch.x_curr.data, &scratch.x_next.data);

        // 4. Post-attention RMSNorm + Fused Gate/Up/SiLU
        rms_norm_into(
            &scratch.x_curr.data,
            &self.norm2.data,
            rms_eps,
            &mut scratch.x_norm.data,
        );

        let inter_dim = self.ffn_gate.weight.out_features();
        match (&self.ffn_gate.weight, &self.ffn_up.weight) {
            (LinearWeight::Q4(wg), LinearWeight::Q4(wu))
                if self.ffn_gate.bias.is_none() && self.ffn_up.bias.is_none() =>
            {
                scratch.x_q8.clear();
                quantize_row_q8_0(&scratch.x_norm.data, &mut scratch.x_q8);
                matmul_q4_gemv_gate_up_silu_fused(
                    &wg.blocks,
                    &wu.blocks,
                    inter_dim,
                    hidden_dim,
                    &scratch.x_q8,
                    &mut scratch.gate.data,
                );
            }
            _ => {
                self.ffn_gate
                    .forward_gemv_into(&scratch.x_norm.data, &mut scratch.gate.data)?;
                self.ffn_up
                    .forward_gemv_into(&scratch.x_norm.data, &mut scratch.up.data)?;
                silu_mul_inplace(&mut scratch.gate.data, &scratch.up.data);
            }
        }

        // 5. FFN Down projection + residual
        if let LinearWeight::Q4(wd) = &self.ffn_down.weight {
            if self.ffn_down.bias.is_none() {
                scratch.x_q8.clear();
                quantize_row_q8_0(&scratch.gate.data, &mut scratch.x_q8);
                matmul_q4_gemv_prequant(
                    &wd.blocks,
                    hidden_dim,
                    inter_dim,
                    &scratch.x_q8,
                    &mut scratch.ffn_out.data,
                );
            } else {
                self.ffn_down
                    .forward_gemv_into(&scratch.gate.data, &mut scratch.ffn_out.data)?;
            }
        } else {
            self.ffn_down
                .forward_gemv_into(&scratch.gate.data, &mut scratch.ffn_out.data)?;
        }
        add_assign_slice(&mut scratch.x_curr.data, &scratch.ffn_out.data);

        Ok(())
    }

    /// Batched Prefill (M > 1): executes all projections as Q4/Q8 GEMM batches.
    pub fn forward_batch(
        &self,
        x: &Tensor,
        start_pos: usize,
        layer_idx: usize,
        kv_cache: &mut KVCache,
        rope_inv_freq: &[f32],
        rms_eps: f32,
    ) -> Result<Tensor> {
        let m = x.shape.dims()[0];
        let hidden_dim = x.shape.dims()[1];
        let head_dim = rope_inv_freq.len() * 2;
        let num_heads = hidden_dim / head_dim;
        let kv_dim = self.w_k.weight.out_features();
        let num_kv_heads = kv_dim / head_dim;

        let norm_x = rms_norm_rows(x, &self.norm1, rms_eps)?;

        let mut q = self.w_q.forward(&norm_x)?;
        let mut k = self.w_k.forward(&norm_x)?;
        let v = self.w_v.forward(&norm_x)?;

        for t in 0..m {
            let pos = start_pos + t;
            apply_rope_with_freq(
                &mut q.data[t * hidden_dim..(t + 1) * hidden_dim],
                num_heads,
                head_dim,
                pos,
                rope_inv_freq,
            );
            apply_rope_with_freq(
                &mut k.data[t * kv_dim..(t + 1) * kv_dim],
                num_kv_heads,
                head_dim,
                pos,
                rope_inv_freq,
            );
        }

        let saved_seq_len = kv_cache.current_seq_len;
        let mut attn_data = Vec::with_capacity(m * hidden_dim);

        for t in 0..m {
            kv_cache.current_seq_len = start_pos + t;
            let q_row = Tensor::new(
                q.data[t * hidden_dim..(t + 1) * hidden_dim].to_vec(),
                vec![1, hidden_dim],
            )?;
            let k_row = Tensor::new(
                k.data[t * kv_dim..(t + 1) * kv_dim].to_vec(),
                vec![1, kv_dim],
            )?;
            let v_row = Tensor::new(
                v.data[t * kv_dim..(t + 1) * kv_dim].to_vec(),
                vec![1, kv_dim],
            )?;

            kv_cache.append(layer_idx, &k_row, &v_row);
            let attn_row = Tensor::attention_kv_cached(&q_row, layer_idx, kv_cache)?;
            attn_data.extend_from_slice(&attn_row.data);
        }
        kv_cache.current_seq_len = saved_seq_len;

        let attn_out = Tensor::new(attn_data, vec![m, hidden_dim])?;

        let proj_out = self.w_o.forward(&attn_out)?;
        let residual_1 = x.add(&proj_out)?;

        let norm_res_1 = rms_norm_rows(&residual_1, &self.norm2, rms_eps)?;
        let gate = self.ffn_gate.forward(&norm_res_1)?;
        let activated_gate = gate.silu();
        let up = self.ffn_up.forward(&norm_res_1)?;

        let hidden = activated_gate.mul(&up)?;
        let ffn_out = self.ffn_down.forward(&hidden)?;
        let final_out = residual_1.add(&ffn_out)?;

        Ok(final_out)
    }
}

impl Embedding {
    pub fn forward(&self, token_id: usize) -> Tensor {
        let hidden_dim = self.weight.shape.dims()[1];
        let mut data = Vec::with_capacity(hidden_dim);
        for i in 0..hidden_dim {
            let idx = (token_id * self.weight.strides[0]) + (i * self.weight.strides[1]);
            data.push(self.weight.data[idx]);
        }

        Tensor::new(data, vec![1, hidden_dim]).unwrap()
    }
}

impl Linear {
    pub fn new(weight: QuantizedTensorQ8_0, bias: Option<Tensor>) -> Self {
        Self {
            weight: LinearWeight::Q8(weight),
            bias,
        }
    }

    pub fn new_q4(weight: QuantizedTensorQ4_0, bias: Option<Tensor>) -> Self {
        Self {
            weight: LinearWeight::Q4(weight),
            bias,
        }
    }

    /// Zero-allocation M=1 projection writing directly into `out` (including optional bias).
    pub fn forward_gemv_into(&self, x_data: &[f32], out: &mut [f32]) -> Result<()> {
        let out_features = self.weight.out_features();
        let in_features = self.weight.in_features();
        debug_assert_eq!(x_data.len(), in_features);
        debug_assert_eq!(out.len(), out_features);

        match &self.weight {
            LinearWeight::Q4(w) => {
                matmul_q4_gemv(&w.blocks, out_features, in_features, x_data, out);
            }
            LinearWeight::Q8(w) => {
                let x_tensor = Tensor::new(x_data.to_vec(), vec![1, in_features])?;
                let res = w.vec_mat_mul(&x_tensor)?;
                out.copy_from_slice(&res.data);
            }
        }

        if let Some(ref bias) = self.bias {
            add_assign_slice(out, &bias.data);
        }
        Ok(())
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let seq_len = x.shape.dims()[0];
        let in_features = x.shape.dims()[1];
        let out_features = self.weight.out_features();

        let out = match &self.weight {
            LinearWeight::Q4(w) => {
                if seq_len == 1 {
                    let mut out_data = vec![0.0f32; out_features];
                    matmul_q4_gemv(&w.blocks, out_features, in_features, &x.data, &mut out_data);
                    Tensor::new(out_data, vec![1, out_features])?
                } else {
                    let out_data =
                        matmul_q4_batch(&w.blocks, out_features, in_features, &x.data, seq_len);
                    Tensor::new(out_data, vec![seq_len, out_features])?
                }
            }
            LinearWeight::Q8(w) => {
                if seq_len == 1 {
                    w.vec_mat_mul(x)?
                } else {
                    let mut out_data = Vec::with_capacity(seq_len * out_features);
                    for i in 0..seq_len {
                        let row = x.data[i * in_features..(i + 1) * in_features].to_vec();
                        let row_tensor = Tensor::new(row, vec![1, in_features])?;
                        let res = w.vec_mat_mul(&row_tensor)?;
                        out_data.extend_from_slice(&res.data);
                    }
                    Tensor::new(out_data, vec![seq_len, out_features])?
                }
            }
        };

        if let Some(ref bias) = self.bias {
            out.add_broadcast_1d(bias)
        } else {
            Ok(out)
        }
    }
}
