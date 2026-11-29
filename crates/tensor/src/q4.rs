#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ4_0 {
    pub scale: u16,   // IEEE-754 f16 scale (2 bytes) -> 18 bytes total per block
    pub qs: [u8; 16], // Split-half: low nibbles = 0..16, high nibbles = 16..32
}

#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;

    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h & 0x7C00) >> 10) as u32;
    let mant = (h & 0x03FF) as u32;

    let f32_bits = if exp == 0 {
        sign
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8_0 {
    pub scale: f32,
    pub sum_x: i32, // Precomputed sum(qs) for the zero-overhead Q4_0 offset trick
    pub qs: [i8; 32],
}

pub fn quantize_row_q4_0(src: &[f32]) -> Vec<BlockQ4_0> {
    assert_eq!(src.len() % 32, 0, "Q4_0 requires dimension divisible by 32");
    let num_blocks = src.len() / 32;
    let mut blocks = Vec::with_capacity(num_blocks);

    for b in 0..num_blocks {
        let slice = &src[b * 32..(b + 1) * 32];
        let mut max_abs = 0.0f32;
        for &v in slice {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }

        let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 };
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut qs = [0u8; 16];

        for j in 0..16 {
            let v0 = (slice[j] * inv_scale).round().clamp(-8.0, 7.0) as i8 + 8;
            let v1 = (slice[j + 16] * inv_scale).round().clamp(-8.0, 7.0) as i8 + 8;
            qs[j] = (v0 as u8) | ((v1 as u8) << 4);
        }

        blocks.push(BlockQ4_0 { 
            scale: f32_to_f16(scale),
            qs 
        });
    }
    blocks
}

pub fn quantize_row_q8_0(src: &[f32], dst: &mut Vec<BlockQ8_0>) {
    assert_eq!(src.len() % 32, 0);
    let num_blocks = src.len() / 32;
    dst.clear();
    dst.reserve(num_blocks);

    for b in 0..num_blocks {
        let slice = &src[b * 32..(b + 1) * 32];
        let mut max_abs = 0.0f32;
        for &v in slice {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }

        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut qs = [0i8; 32];
        let mut sum_x = 0i32;

        for j in 0..32 {
            let q = (slice[j] * inv_scale).round().clamp(-127.0, 127.0) as i8;
            qs[j] = q;
            sum_x += q as i32;
        }

        dst.push(BlockQ8_0 { scale, sum_x, qs });
    }
}

use crate::shape::Shape;
use crate::tensor::Tensor;

pub struct QuantizedTensorQ4_0 {
    pub blocks: Vec<BlockQ4_0>,
    pub shape: Shape,
}

impl QuantizedTensorQ4_0 {
    pub fn quantize(tensor: &Tensor) -> Self {
        let dims = tensor.shape.dims();
        let out_features = dims[0];
        let in_features = dims[1];
        assert_eq!(
            in_features % 32,
            0,
            "Q4_0 requires in_features divisible by 32"
        );

        let mut blocks = Vec::with_capacity(out_features * (in_features / 32));
        for r in 0..out_features {
            let row = &tensor.data[r * in_features..(r + 1) * in_features];
            blocks.extend_from_slice(&quantize_row_q4_0(row));
        }

        Self {
            blocks,
            shape: tensor.shape.clone(),
        }
    }
}
