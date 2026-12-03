#![allow(unsafe_op_in_unsafe_fn)]

use crate::q4::{BlockQ4_0, BlockQ8_0, quantize_row_q8_0};
use rayon::prelude::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn unpack_q4_u8(qs_ptr: *const u8, mask_0f: __m128i) -> __m256i {
    let packed = _mm_loadu_si128(qs_ptr as *const __m128i);
    let lo = _mm_and_si128(packed, mask_0f);
    let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f);
    _mm256_set_m128i(hi, lo)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn hsum_ps_avx2(v: __m256) -> f32 {
    let hi128 = _mm256_extractf128_ps(v, 1);
    let lo128 = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo128, hi128);
    let hi64 = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, hi64);
    let hi32 = _mm_shuffle_ps(sum64, sum64, 0x55);
    let sum32 = _mm_add_ss(sum64, hi32);
    _mm_cvtss_f32(sum32)
}

/// Hardware F16C: converts a single IEEE-754 f16 (u16) to f32 in 1 instruction (zero branches).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn f16_to_f32_hw(h: u16) -> f32 {
    let v = _mm_cvtsi32_si128(h as i32);
    _mm_cvtss_f32(_mm_cvtph_ps(v))
}

/// Computes 4 output rows simultaneously for M=1 Decode (GEMV) using AVX2 + FMA + F16C.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
pub unsafe fn dot_q4_q8_4rows_avx2(w_rows: [&[BlockQ4_0]; 4], x: &[BlockQ8_0]) -> [f32; 4] {
    let n_blocks = x.len();
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut off0 = 0.0f32;
    let mut off1 = 0.0f32;
    let mut off2 = 0.0f32;
    let mut off3 = 0.0f32;

    for b in 0..n_blocks {
        if b + 2 < n_blocks {
            _mm_prefetch(w_rows[0].as_ptr().add(b + 2) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_rows[1].as_ptr().add(b + 2) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_rows[2].as_ptr().add(b + 2) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_rows[3].as_ptr().add(b + 2) as *const i8, _MM_HINT_T0);
        }

        let xb = x.get_unchecked(b);
        let x_vec = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let x_scale = xb.scale;
        let x_off_scale = (-8 * xb.sum_x) as f32 * x_scale;

        let wb0 = w_rows[0].get_unchecked(b);
        let wb1 = w_rows[1].get_unchecked(b);
        let wb2 = w_rows[2].get_unchecked(b);
        let wb3 = w_rows[3].get_unchecked(b);

        let s0 = f16_to_f32_hw(wb0.scale);
        let s1 = f16_to_f32_hw(wb1.scale);
        let s2 = f16_to_f32_hw(wb2.scale);
        let s3 = f16_to_f32_hw(wb3.scale);

        let p0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(unpack_q4_u8(wb0.qs.as_ptr(), mask_0f), x_vec),
            ones_16,
        );
        let p1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(unpack_q4_u8(wb1.qs.as_ptr(), mask_0f), x_vec),
            ones_16,
        );
        let p2 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(unpack_q4_u8(wb2.qs.as_ptr(), mask_0f), x_vec),
            ones_16,
        );
        let p3 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(unpack_q4_u8(wb3.qs.as_ptr(), mask_0f), x_vec),
            ones_16,
        );

        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(s0 * x_scale), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(s1 * x_scale), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(s2 * x_scale), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(s3 * x_scale), acc3);

        off0 += s0 * x_off_scale;
        off1 += s1 * x_off_scale;
        off2 += s2 * x_off_scale;
        off3 += s3 * x_off_scale;
    }

    [
        hsum_ps_avx2(acc0) + off0,
        hsum_ps_avx2(acc1) + off1,
        hsum_ps_avx2(acc2) + off2,
        hsum_ps_avx2(acc3) + off3,
    ]
}

/// Computes 2 output rows across 4 prompt tokens simultaneously (8 vector accumulators).
/// Fits cleanly in 14 of 16 YMM registers (zero spills) and halves X-load traffic during prefill.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
pub unsafe fn dot_q4_q8_2rows_4tokens_avx2(
    w_rows: [&[BlockQ4_0]; 2],
    x_tokens: [&[BlockQ8_0]; 4],
) -> [[f32; 4]; 2] {
    let n_blocks = w_rows[0].len();
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);

    let mut acc0 = [_mm256_setzero_ps(); 4];
    let mut acc1 = [_mm256_setzero_ps(); 4];
    let mut off0 = [0.0f32; 4];
    let mut off1 = [0.0f32; 4];

    for b in 0..n_blocks {
        if b + 2 < n_blocks {
            _mm_prefetch(w_rows[0].as_ptr().add(b + 2) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_rows[1].as_ptr().add(b + 2) as *const i8, _MM_HINT_T0);
        }

        let wb0 = w_rows[0].get_unchecked(b);
        let wb1 = w_rows[1].get_unchecked(b);
        let w_vec0 = unpack_q4_u8(wb0.qs.as_ptr(), mask_0f);
        let w_vec1 = unpack_q4_u8(wb1.qs.as_ptr(), mask_0f);
        let s0 = f16_to_f32_hw(wb0.scale);
        let s1 = f16_to_f32_hw(wb1.scale);

        for t in 0..4 {
            let xb = x_tokens[t].get_unchecked(b);
            let x_vec = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
            let x_scale = xb.scale;
            let x_off = (-8 * xb.sum_x) as f32 * x_scale;

            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_vec0, x_vec), ones_16);
            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_vec1, x_vec), ones_16);

            acc0[t] = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(p0),
                _mm256_set1_ps(s0 * x_scale),
                acc0[t],
            );
            acc1[t] = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(p1),
                _mm256_set1_ps(s1 * x_scale),
                acc1[t],
            );

            off0[t] += s0 * x_off;
            off1[t] += s1 * x_off;
        }
    }

    [
        [
            hsum_ps_avx2(acc0[0]) + off0[0],
            hsum_ps_avx2(acc0[1]) + off0[1],
            hsum_ps_avx2(acc0[2]) + off0[2],
            hsum_ps_avx2(acc0[3]) + off0[3],
        ],
        [
            hsum_ps_avx2(acc1[0]) + off1[0],
            hsum_ps_avx2(acc1[1]) + off1[1],
            hsum_ps_avx2(acc1[2]) + off1[2],
            hsum_ps_avx2(acc1[3]) + off1[3],
        ],
    ]
}

/// Computes 1 output row across 4 prompt tokens simultaneously (Batched Prefill tail row).
/// Each weight block is loaded from RAM and unpacked ONCE for all 4 tokens.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
pub unsafe fn dot_q4_q8_1row_4tokens_avx2(
    w_row: &[BlockQ4_0],
    x_tokens: [&[BlockQ8_0]; 4],
) -> [f32; 4] {
    let n_blocks = w_row.len();
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut off0 = 0.0f32;
    let mut off1 = 0.0f32;
    let mut off2 = 0.0f32;
    let mut off3 = 0.0f32;

    for b in 0..n_blocks {
        if b + 2 < n_blocks {
            _mm_prefetch(w_row.as_ptr().add(b + 2) as *const i8, _MM_HINT_T0);
        }

        let wb = w_row.get_unchecked(b);
        let w_vec = unpack_q4_u8(wb.qs.as_ptr(), mask_0f);
        let w_scale = f16_to_f32_hw(wb.scale);

        let xb0 = x_tokens[0].get_unchecked(b);
        let xb1 = x_tokens[1].get_unchecked(b);
        let xb2 = x_tokens[2].get_unchecked(b);
        let xb3 = x_tokens[3].get_unchecked(b);

        let x0 = _mm256_loadu_si256(xb0.qs.as_ptr() as *const __m256i);
        let x1 = _mm256_loadu_si256(xb1.qs.as_ptr() as *const __m256i);
        let x2 = _mm256_loadu_si256(xb2.qs.as_ptr() as *const __m256i);
        let x3 = _mm256_loadu_si256(xb3.qs.as_ptr() as *const __m256i);

        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_vec, x0), ones_16);
        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_vec, x1), ones_16);
        let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_vec, x2), ones_16);
        let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_vec, x3), ones_16);

        acc0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(p0),
            _mm256_set1_ps(w_scale * xb0.scale),
            acc0,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(p1),
            _mm256_set1_ps(w_scale * xb1.scale),
            acc1,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(p2),
            _mm256_set1_ps(w_scale * xb2.scale),
            acc2,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(p3),
            _mm256_set1_ps(w_scale * xb3.scale),
            acc3,
        );

        off0 += w_scale * ((-8 * xb0.sum_x) as f32 * xb0.scale);
        off1 += w_scale * ((-8 * xb1.sum_x) as f32 * xb1.scale);
        off2 += w_scale * ((-8 * xb2.sum_x) as f32 * xb2.scale);
        off3 += w_scale * ((-8 * xb3.sum_x) as f32 * xb3.scale);
    }

    [
        hsum_ps_avx2(acc0) + off0,
        hsum_ps_avx2(acc1) + off1,
        hsum_ps_avx2(acc2) + off2,
        hsum_ps_avx2(acc3) + off3,
    ]
}

/// Single-row fallback for tail rows (out_dim % 4 != 0) and tail tokens (M % 4 != 0).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
pub unsafe fn dot_q4_q8_1row_avx2(w_row: &[BlockQ4_0], x: &[BlockQ8_0]) -> f32 {
    let n_blocks = x.len();
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);

    let mut acc = _mm256_setzero_ps();
    let mut off = 0.0f32;

    for b in 0..n_blocks {
        let xb = x.get_unchecked(b);
        let wb = w_row.get_unchecked(b);
        let w_scale = f16_to_f32_hw(wb.scale);

        let x_vec = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let w_vec = unpack_q4_u8(wb.qs.as_ptr(), mask_0f);

        let p = _mm256_madd_epi16(_mm256_maddubs_epi16(w_vec, x_vec), ones_16);
        acc = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(p),
            _mm256_set1_ps(w_scale * xb.scale),
            acc,
        );
        off += w_scale * ((-8 * xb.sum_x) as f32 * xb.scale);
    }

    hsum_ps_avx2(acc) + off
}

/// Zero-allocation GEMV taking pre-quantized `x_q8` (no Vec alloc or re-quantization).
pub fn matmul_q4_gemv_prequant(
    weights: &[BlockQ4_0],
    out_dim: usize,
    in_dim: usize,
    x_q8: &[BlockQ8_0],
    out: &mut [f32],
) {
    let blocks_per_row = in_dim / 32;
    let num_threads = rayon::current_num_threads().max(1);
    let rows_per_core = ((out_dim + num_threads - 1) / num_threads + 3) & !3;

    out.par_chunks_mut(rows_per_core)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let row_start = chunk_idx * rows_per_core;
            let len = out_chunk.len();
            let mut r = 0;

            unsafe {
                while r + 4 <= len {
                    let g = row_start + r;
                    let w0 = &weights[g * blocks_per_row..(g + 1) * blocks_per_row];
                    let w1 = &weights[(g + 1) * blocks_per_row..(g + 2) * blocks_per_row];
                    let w2 = &weights[(g + 2) * blocks_per_row..(g + 3) * blocks_per_row];
                    let w3 = &weights[(g + 3) * blocks_per_row..(g + 4) * blocks_per_row];

                    let res = dot_q4_q8_4rows_avx2([w0, w1, w2, w3], x_q8);
                    out_chunk[r] = res[0];
                    out_chunk[r + 1] = res[1];
                    out_chunk[r + 2] = res[2];
                    out_chunk[r + 3] = res[3];
                    r += 4;
                }

                while r < len {
                    let g = row_start + r;
                    let w = &weights[g * blocks_per_row..(g + 1) * blocks_per_row];
                    out_chunk[r] = dot_q4_q8_1row_avx2(w, x_q8);
                    r += 1;
                }
            }
        });
}

/// M=1 Decode GEMV: weights [out_dim, in_dim] (Q4_0) * x [in_dim] (f32) -> out [out_dim] (f32).
pub fn matmul_q4_gemv(
    weights: &[BlockQ4_0],
    out_dim: usize,
    in_dim: usize,
    x_f32: &[f32],
    out: &mut [f32],
) {
    let blocks_per_row = in_dim / 32;
    let mut x_q8 = Vec::with_capacity(blocks_per_row);
    quantize_row_q8_0(x_f32, &mut x_q8);
    matmul_q4_gemv_prequant(weights, out_dim, in_dim, &x_q8, out);
}

/// Fused Q + K + V projection in a SINGLE Rayon dispatch (1 barrier instead of 3).
pub fn matmul_q4_gemv_qkv_fused(
    wq: &[BlockQ4_0],
    wk: &[BlockQ4_0],
    wv: &[BlockQ4_0],
    q_dim: usize,
    kv_dim: usize,
    in_dim: usize,
    x_q8: &[BlockQ8_0],
    out_q: &mut [f32],
    out_k: &mut [f32],
    out_v: &mut [f32],
) {
    let blocks_per_row = in_dim / 32;
    let num_threads = rayon::current_num_threads().max(1);
    let q_per = ((q_dim + num_threads - 1) / num_threads + 3) & !3;
    let kv_per = ((kv_dim + num_threads - 1) / num_threads + 3) & !3;

    let q_addr = out_q.as_mut_ptr() as usize;
    let k_addr = out_k.as_mut_ptr() as usize;
    let v_addr = out_v.as_mut_ptr() as usize;

    #[inline]
    unsafe fn run_range(
        weights: &[BlockQ4_0],
        out_base: *mut f32,
        start: usize,
        end: usize,
        blocks_per_row: usize,
        x_q8: &[BlockQ8_0],
    ) {
        let mut r = start;
        while r + 4 <= end {
            let w0 = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
            let w1 = &weights[(r + 1) * blocks_per_row..(r + 2) * blocks_per_row];
            let w2 = &weights[(r + 2) * blocks_per_row..(r + 3) * blocks_per_row];
            let w3 = &weights[(r + 3) * blocks_per_row..(r + 4) * blocks_per_row];
            let res = dot_q4_q8_4rows_avx2([w0, w1, w2, w3], x_q8);
            *out_base.add(r) = res[0];
            *out_base.add(r + 1) = res[1];
            *out_base.add(r + 2) = res[2];
            *out_base.add(r + 3) = res[3];
            r += 4;
        }
        while r < end {
            let w = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
            *out_base.add(r) = dot_q4_q8_1row_avx2(w, x_q8);
            r += 1;
        }
    }

    (0..num_threads)
        .into_par_iter()
        .for_each(move |tid| unsafe {
            let qs = (tid * q_per).min(q_dim);
            let qe = (qs + q_per).min(q_dim);
            if qs < qe {
                run_range(wq, q_addr as *mut f32, qs, qe, blocks_per_row, x_q8);
            }

            let ks = (tid * kv_per).min(kv_dim);
            let ke = (ks + kv_per).min(kv_dim);
            if ks < ke {
                run_range(wk, k_addr as *mut f32, ks, ke, blocks_per_row, x_q8);
                run_range(wv, v_addr as *mut f32, ks, ke, blocks_per_row, x_q8);
            }
        });
}

/// Fused Gate + Up + SiLU(gate) * up in a SINGLE Rayon dispatch (1 barrier, zero `up` buffer traffic).
pub fn matmul_q4_gemv_gate_up_silu_fused(
    w_gate: &[BlockQ4_0],
    w_up: &[BlockQ4_0],
    out_dim: usize,
    in_dim: usize,
    x_q8: &[BlockQ8_0],
    out_hidden: &mut [f32],
) {
    let blocks_per_row = in_dim / 32;
    let num_threads = rayon::current_num_threads().max(1);
    let rows_per_core = ((out_dim + num_threads - 1) / num_threads + 3) & !3;

    out_hidden
        .par_chunks_mut(rows_per_core)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let row_start = chunk_idx * rows_per_core;
            let len = out_chunk.len();
            let mut r = 0;

            unsafe {
                while r + 4 <= len {
                    let g = row_start + r;
                    let g_res = dot_q4_q8_4rows_avx2(
                        [
                            &w_gate[g * blocks_per_row..(g + 1) * blocks_per_row],
                            &w_gate[(g + 1) * blocks_per_row..(g + 2) * blocks_per_row],
                            &w_gate[(g + 2) * blocks_per_row..(g + 3) * blocks_per_row],
                            &w_gate[(g + 3) * blocks_per_row..(g + 4) * blocks_per_row],
                        ],
                        x_q8,
                    );
                    let u_res = dot_q4_q8_4rows_avx2(
                        [
                            &w_up[g * blocks_per_row..(g + 1) * blocks_per_row],
                            &w_up[(g + 1) * blocks_per_row..(g + 2) * blocks_per_row],
                            &w_up[(g + 2) * blocks_per_row..(g + 3) * blocks_per_row],
                            &w_up[(g + 3) * blocks_per_row..(g + 4) * blocks_per_row],
                        ],
                        x_q8,
                    );
                    for k in 0..4 {
                        let gv = g_res[k];
                        out_chunk[r + k] = (gv / (1.0 + (-gv).exp())) * u_res[k];
                    }
                    r += 4;
                }

                while r < len {
                    let g = row_start + r;
                    let gv = dot_q4_q8_1row_avx2(
                        &w_gate[g * blocks_per_row..(g + 1) * blocks_per_row],
                        x_q8,
                    );
                    let uv = dot_q4_q8_1row_avx2(
                        &w_up[g * blocks_per_row..(g + 1) * blocks_per_row],
                        x_q8,
                    );
                    out_chunk[r] = (gv / (1.0 + (-gv).exp())) * uv;
                    r += 1;
                }
            }
        });
}

/// M>1 Batched Prefill GEMM: weights [out_dim, in_dim] (Q4_0) * x_batch [M, in_dim] -> out [M, out_dim].
pub fn matmul_q4_batch(
    weights: &[BlockQ4_0],
    out_dim: usize,
    in_dim: usize,
    x_batch: &[f32],
    m: usize,
) -> Vec<f32> {
    let blocks_per_row = in_dim / 32;

    let x_q8_batch: Vec<Vec<BlockQ8_0>> = (0..m)
        .into_par_iter()
        .map(|t| {
            let mut q8 = Vec::with_capacity(blocks_per_row);
            quantize_row_q8_0(&x_batch[t * in_dim..(t + 1) * in_dim], &mut q8);
            q8
        })
        .collect();

    let num_threads = rayon::current_num_threads().max(1);
    let rows_per_core = ((out_dim + num_threads - 1) / num_threads + 1) & !1;

    let mut out_col_major = vec![0.0f32; out_dim * m];

    out_col_major
        .par_chunks_mut(rows_per_core * m)
        .enumerate()
        .for_each(|(chunk_idx, chunk_buf)| {
            let row_start = chunk_idx * rows_per_core;
            let num_rows = chunk_buf.len() / m;

            unsafe {
                let mut local_r = 0;
                while local_r + 2 <= num_rows {
                    let g0 = row_start + local_r;
                    let g1 = g0 + 1;
                    let w0 = &weights[g0 * blocks_per_row..(g0 + 1) * blocks_per_row];
                    let w1 = &weights[g1 * blocks_per_row..(g1 + 1) * blocks_per_row];
                    let (row0, rest) = chunk_buf[local_r * m..(local_r + 2) * m].split_at_mut(m);
                    let row1 = rest;

                    let mut t = 0;
                    while t + 4 <= m {
                        let res = dot_q4_q8_2rows_4tokens_avx2(
                            [w0, w1],
                            [
                                &x_q8_batch[t],
                                &x_q8_batch[t + 1],
                                &x_q8_batch[t + 2],
                                &x_q8_batch[t + 3],
                            ],
                        );
                        row0[t..t + 4].copy_from_slice(&res[0]);
                        row1[t..t + 4].copy_from_slice(&res[1]);
                        t += 4;
                    }
                    while t < m {
                        row0[t] = dot_q4_q8_1row_avx2(w0, &x_q8_batch[t]);
                        row1[t] = dot_q4_q8_1row_avx2(w1, &x_q8_batch[t]);
                        t += 1;
                    }
                    local_r += 2;
                }

                while local_r < num_rows {
                    let g = row_start + local_r;
                    let w_row = &weights[g * blocks_per_row..(g + 1) * blocks_per_row];
                    let row_out = &mut chunk_buf[local_r * m..(local_r + 1) * m];

                    let mut t = 0;
                    while t + 4 <= m {
                        let res = dot_q4_q8_1row_4tokens_avx2(
                            w_row,
                            [
                                &x_q8_batch[t],
                                &x_q8_batch[t + 1],
                                &x_q8_batch[t + 2],
                                &x_q8_batch[t + 3],
                            ],
                        );
                        row_out[t..t + 4].copy_from_slice(&res);
                        t += 4;
                    }
                    while t < m {
                        row_out[t] = dot_q4_q8_1row_avx2(w_row, &x_q8_batch[t]);
                        t += 1;
                    }
                    local_r += 1;
                }
            }
        });

    let mut out = vec![0.0f32; m * out_dim];
    for r in 0..out_dim {
        let src = &out_col_major[r * m..(r + 1) * m];
        for t in 0..m {
            out[t * out_dim + r] = src[t];
        }
    }
    out
}
