use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize, Clone)]
pub struct RopeScaling {
    pub factor: f32,
    pub low_freq_factor: f32,
    pub high_freq_factor: f32,
    pub original_max_position_embeddings: f32,
    pub rope_type: Option<String>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    pub rope_scaling: Option<RopeScaling>,
    #[serde(default = "default_eos")]
    pub eos_token_id: serde_json::Value,
}

fn default_rms_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f32 {
    10000.0
}
fn default_eos() -> serde_json::Value {
    serde_json::json!(2)
}

impl ModelConfig {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let content = fs::read_to_string(path)?;
        let cfg: ModelConfig = serde_json::from_str(&content)?;
        Ok(cfg)
    }

    pub fn eos_token_ids(&self) -> Vec<u32> {
        let mut ids = match &self.eos_token_id {
            serde_json::Value::Number(n) => vec![n.as_u64().unwrap_or(2) as u32],
            serde_json::Value::Array(arr) => arr
                .iter()
                .filter_map(|v| v.as_u64().map(|x| x as u32))
                .collect(),
            _ => vec![2],
        };
        if self.vocab_size >= 128256 {
            for &id in &[128001u32, 128009u32] {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    pub fn build_rope_inv_freq(&self) -> Vec<f32> {
        let head_dim = self.hidden_size / self.num_attention_heads;
        let half = head_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);

        for i in 0..half {
            let mut freq = 1.0 / self.rope_theta.powf((2 * i) as f32 / head_dim as f32);

            if let Some(ref s) = self.rope_scaling {
                if s.rope_type.as_deref() == Some("llama3") {
                    let wavelen = 2.0 * std::f32::consts::PI / freq;
                    let low_wavelen = s.original_max_position_embeddings / s.low_freq_factor;
                    let high_wavelen = s.original_max_position_embeddings / s.high_freq_factor;

                    if wavelen > low_wavelen {
                        freq /= s.factor;
                    } else if wavelen >= high_wavelen {
                        let smooth = (s.original_max_position_embeddings / wavelen
                            - s.low_freq_factor)
                            / (s.high_freq_factor - s.low_freq_factor);
                        freq = (1.0 - smooth) * freq / s.factor + smooth * freq;
                    }
                }
            }
            inv_freq.push(freq);
        }
        inv_freq
    }
}
