use crate::config::ModelConfig;
use crate::loader::{LoadedWeight, ModelLoader};
use crate::tokenizer::Tokenizer;
use std::io::{self, Write};
use tensor::cache::KVCache;
use tensor::nn::{Embedding, Linear, TransformerBlock};
use tensor::sampler::{GenerationConfig, Sampler};
use tensor::tensor::Tensor;

pub struct GenerationOutput {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: u64,
    pub total_latency_ms: u64,
    pub kv_memory_mb: f32,
}

pub struct LlmEngine {
    tokenizer: Tokenizer,
    embedding: Embedding,
    blocks: Vec<TransformerBlock>,
    final_norm: Tensor,
    lm_head: Linear,
    pub config: ModelConfig,
    pub rope_inv_freq: Vec<f32>,
    pub eos_ids: Vec<u32>,
}

impl LlmEngine {
    pub fn session(&self, system_prompt: &str) -> crate::session::AgentSession<'_> {
        crate::session::AgentSession::new(
            &self.tokenizer,
            &self.embedding,
            &self.blocks,
            &self.final_norm,
            &self.lm_head,
            &self.config,
            &self.rope_inv_freq,
            &self.eos_ids,
            system_prompt,
            2048,
        )
    }

    pub fn load(
        model_path: &str,
        tokenizer_path: &str,
        config_path: Option<&str>,
        num_threads: Option<usize>,
    ) -> Self {
        println!(" Loading model weights into RAM (this may take a few seconds)...");

        if let Some(core_ids) = core_affinity::get_core_ids() {
            let target_threads = num_threads
                .unwrap_or_else(|| (core_ids.len() / 2).max(1))
                .min(core_ids.len());

            // Pick even-indexed cores first to avoid sibling hyperthreads sharing L1 cache
            let mut selected_cores: Vec<_> = core_ids.iter().step_by(2).copied().collect();
            if selected_cores.len() < target_threads {
                for c in core_ids.iter().skip(1).step_by(2) {
                    if selected_cores.len() >= target_threads {
                        break;
                    }
                    selected_cores.push(*c);
                }
            }
            selected_cores.truncate(target_threads);

            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(target_threads)
                .start_handler(move |thread_idx| {
                    if let Some(core_id) = selected_cores.get(thread_idx % selected_cores.len()) {
                        core_affinity::set_for_current(*core_id);
                    }
                })
                .build_global();
            println!(
                " Optimized Thread Pool initialized and pinned to {} cores (of {} logical).",
                target_threads,
                core_ids.len()
            );
        }

        let mut weights =
            ModelLoader::load_safetensors_q4(model_path).expect("Failed to load model");
        let tokenizer = Tokenizer::load(tokenizer_path).expect("Failed to load tokenizer");

        macro_rules! get_linear {
            ($name:expr) => {{
                let weight = weights
                    .remove($name)
                    .unwrap_or_else(|| panic!("Missing weight: {}", $name));

                let bias_name = $name.replace(".weight", ".bias");
                let bias = weights.remove(&bias_name).map(|b| match b {
                    LoadedWeight::Fp32(t) => t,
                    _ => panic!("Expected FP32 Tensor for bias {}", bias_name),
                });

                match weight {
                    LoadedWeight::Q4(q) => Linear::new_q4(q, bias),
                    LoadedWeight::Q8(q) => Linear::new(q, bias),
                    _ => panic!("Expected Q4 or Q8 Quantized Tensor for {}", $name),
                }
            }};
        }

        macro_rules! get_fp32 {
            ($name:expr) => {
                match weights
                    .remove($name)
                    .unwrap_or_else(|| panic!("Missing weight: {}", $name))
                {
                    LoadedWeight::Fp32(t) => t,
                    _ => panic!("Expected FP32 Tensor for {}", $name),
                }
            };
        }

        let mut blocks = Vec::new();
        let mut layer_idx = 0;

        println!(" Building Neural Network Layers...");
        loop {
            let norm_name = format!("model.layers.{}.input_layernorm.weight", layer_idx);
            if !weights.contains_key(&norm_name) {
                break;
            }

            blocks.push(TransformerBlock {
                norm1: get_fp32!(&norm_name),
                norm2: get_fp32!(&format!(
                    "model.layers.{}.post_attention_layernorm.weight",
                    layer_idx
                )),
                w_q: get_linear!(&format!(
                    "model.layers.{}.self_attn.q_proj.weight",
                    layer_idx
                )),
                w_k: get_linear!(&format!(
                    "model.layers.{}.self_attn.k_proj.weight",
                    layer_idx
                )),
                w_v: get_linear!(&format!(
                    "model.layers.{}.self_attn.v_proj.weight",
                    layer_idx
                )),
                w_o: get_linear!(&format!(
                    "model.layers.{}.self_attn.o_proj.weight",
                    layer_idx
                )),
                ffn_gate: get_linear!(&format!("model.layers.{}.mlp.gate_proj.weight", layer_idx)),
                ffn_up: get_linear!(&format!("model.layers.{}.mlp.up_proj.weight", layer_idx)),
                ffn_down: get_linear!(&format!("model.layers.{}.mlp.down_proj.weight", layer_idx)),
            });
            layer_idx += 1;
        }

        println!(" Built {} Transformer Layers.", blocks.len());

        let embed_weight = get_fp32!("model.embed_tokens.weight");
        let vocab_size = embed_weight.shape.dims()[0];
        let hidden_size = embed_weight.shape.dims()[1];

        let config = if let Some(path) = config_path {
            ModelConfig::from_file(path).expect("Failed to load model config.json")
        } else {
            ModelConfig {
                hidden_size,
                intermediate_size: blocks[0].ffn_gate.weight.out_features(),
                num_hidden_layers: blocks.len(),
                num_attention_heads: 15,
                num_key_value_heads: 5,
                vocab_size,
                rms_norm_eps: 1e-5,
                rope_theta: 10000.0,
                rope_scaling: None,
                eos_token_id: serde_json::json!(2),
            }
        };

        let rope_inv_freq = config.build_rope_inv_freq();
        let eos_ids = config.eos_token_ids();

        let lm_head = if weights.contains_key("lm_head.weight") {
            get_linear!("lm_head.weight")
        } else {
            println!(" Tied Embeddings detected! Re-using embed_tokens for lm_head.");
            let q4_lm_head = tensor::q4::QuantizedTensorQ4_0::quantize(&embed_weight);
            Linear::new_q4(q4_lm_head, None)
        };

        Self {
            tokenizer,
            embedding: Embedding {
                weight: embed_weight,
            },
            blocks,
            final_norm: get_fp32!("model.norm.weight"),
            lm_head,
            config,
            rope_inv_freq,
            eos_ids,
        }
    }

    fn is_eos(&self, token_id: u32, word: &str) -> bool {
        self.eos_ids.contains(&token_id)
            || token_id == 0
            || token_id == 2
            || word.contains("<|im_end|>")
            || word.contains("<|endoftext|>")
            || word.contains("<|eot_id|>")
            || word.contains("<|end_of_text|>")
    }

    /// Batched Prefill (M > 1): runs all `tokens` through all layers in one GEMM pass
    /// and returns the [1, vocab_size] logits tensor for the final token (row M - 1).
    pub fn prefill_batch(&self, tokens: &[u32], kv_cache: &mut KVCache) -> Tensor {
        let m = tokens.len();
        let start_pos = kv_cache.current_seq_len;
        let hidden_dim = self.config.hidden_size;

        // 1. Gather embeddings into a flat [M, hidden_dim] tensor
        let mut batch_data = Vec::with_capacity(m * hidden_dim);
        for &tok_id in tokens {
            let row = self.embedding.forward(tok_id as usize);
            batch_data.extend_from_slice(&row.data);
        }
        let mut hidden_states = Tensor::new(batch_data, vec![m, hidden_dim]).unwrap();

        // 2. Run all Transformer layers in batched mode
        for (i, block) in self.blocks.iter().enumerate() {
            hidden_states = block
                .forward_batch(
                    &hidden_states,
                    start_pos,
                    i,
                    kv_cache,
                    &self.rope_inv_freq,
                    self.config.rms_norm_eps,
                )
                .unwrap();
        }
        kv_cache.current_seq_len += m;

        // 3. Final norm + lm_head on the last token only (row M - 1)
        let last_start = (m - 1) * hidden_dim;
        let last_row = Tensor::new(
            hidden_states.data[last_start..last_start + hidden_dim].to_vec(),
            vec![1, hidden_dim],
        )
        .unwrap();
        let last_norm = last_row
            .rms_norm(&self.final_norm, self.config.rms_norm_eps)
            .unwrap();
        self.lm_head.forward(&last_norm).unwrap()
    }

    pub fn generate_streaming<F>(
        &self,
        prompt: &str,
        config: GenerationConfig,
        mut on_token: F,
    ) -> GenerationOutput
    where
        F: FnMut(&str) -> bool,
    {
        let mut tokens = self.tokenizer.encode(prompt);
        let prompt_len = tokens.len();
        let num_layers = self.blocks.len();
        let head_dim = self.config.hidden_size / self.config.num_attention_heads;
        let mut kv_cache = KVCache::new(num_layers, 2048, head_dim);

        let start_time = std::time::Instant::now();
        let mut generated_count = 0;
        let mut output_text = String::new();

        if prompt_len == 0 {
            return GenerationOutput {
                text: String::new(),
                prompt_tokens: 0,
                completion_tokens: 0,
                ttft_ms: 0,
                total_latency_ms: 0,
                kv_memory_mb: 0.0,
            };
        }

        // 1. BATCHED PREFILL PHASE (M > 1)
        let logits = self.prefill_batch(&tokens, &mut kv_cache);
        let next_token = Sampler::sample(&logits, &config, &tokens);
        let next_word = self.tokenizer.decode(next_token);
        let ttft_ms = start_time.elapsed().as_millis() as u64;

        let kv_dim = self.config.num_key_value_heads * head_dim;
        let bytes_per_token = 2 * num_layers * kv_dim * 4;

        if !self.is_eos(next_token, &next_word) {
            output_text.push_str(&next_word);
            tokens.push(next_token);
            generated_count += 1;
            if !on_token(&next_word) {
                return GenerationOutput {
                    text: output_text,
                    prompt_tokens: prompt_len,
                    completion_tokens: generated_count,
                    ttft_ms,
                    total_latency_ms: start_time.elapsed().as_millis() as u64,
                    kv_memory_mb: (bytes_per_token * tokens.len()) as f32 / (1024.0 * 1024.0),
                };
            }
        } else {
            return GenerationOutput {
                text: output_text,
                prompt_tokens: prompt_len,
                completion_tokens: 0,
                ttft_ms,
                total_latency_ms: start_time.elapsed().as_millis() as u64,
                kv_memory_mb: (bytes_per_token * tokens.len()) as f32 / (1024.0 * 1024.0),
            };
        }

        // 2. DECODE PHASE (M = 1) — zero per-token / per-layer heap allocations
        let intermediate_dim = self.blocks[0].ffn_gate.weight.out_features();
        let mut scratch = tensor::nn::DecodeScratch::new(
            self.config.hidden_size,
            kv_dim,
            intermediate_dim,
            self.config.vocab_size,
            2048,
        )
        .unwrap();

        for _ in 0..config.max_tokens {
            let token_id = *tokens.last().unwrap();
            let pos = tokens.len() - 1;

            let embed_row = self.embedding.forward(token_id as usize);
            scratch.x_curr.data.copy_from_slice(&embed_row.data);

            for (i, block) in self.blocks.iter().enumerate() {
                block
                    .forward_scratch(
                        pos,
                        i,
                        &mut kv_cache,
                        &self.rope_inv_freq,
                        self.config.rms_norm_eps,
                        &mut scratch,
                    )
                    .unwrap();
            }
            kv_cache.current_seq_len += 1;

            // Final norm into scratch.x_norm, then GEMV directly into scratch.logits
            let dim = scratch.x_curr.data.len();
            let mut ss = 0.0f32;
            for &val in &scratch.x_curr.data {
                ss += val * val;
            }
            let inv_rms = 1.0 / ((ss / dim as f32) + self.config.rms_norm_eps).sqrt();
            for i in 0..dim {
                scratch.x_norm.data[i] = scratch.x_curr.data[i] * inv_rms * self.final_norm.data[i];
            }

            self.lm_head
                .forward_gemv_into(&scratch.x_norm.data, &mut scratch.logits.data)
                .unwrap();

            let next_token = Sampler::sample(&scratch.logits, &config, &tokens);
            let next_word = self.tokenizer.decode(next_token);

            if self.is_eos(next_token, &next_word) {
                break;
            }

            output_text.push_str(&next_word);
            tokens.push(next_token);
            generated_count += 1;
            if !on_token(&next_word) {
                break;
            }
        }
        let total_kv_mb = (bytes_per_token * tokens.len()) as f32 / (1024.0 * 1024.0);

        GenerationOutput {
            text: output_text,
            prompt_tokens: prompt_len,
            completion_tokens: generated_count,
            ttft_ms,
            total_latency_ms: start_time.elapsed().as_millis() as u64,
            kv_memory_mb: total_kv_mb,
        }
    }

    pub fn generate_speculative(
        draft_engine: &LlmEngine,
        target_engine: &LlmEngine,
        prompt: &str,
        k_drafts: usize,
    ) {
        let prompt_tokens = draft_engine.tokenizer.encode(prompt);
        if prompt_tokens.is_empty() {
            return;
        }

        let draft_head_dim =
            draft_engine.config.hidden_size / draft_engine.config.num_attention_heads;
        let target_head_dim =
            target_engine.config.hidden_size / target_engine.config.num_attention_heads;
        let mut draft_kv = KVCache::new(draft_engine.blocks.len(), 2048, draft_head_dim);
        let mut target_kv = KVCache::new(target_engine.blocks.len(), 2048, target_head_dim);

        if prompt_tokens.len() > 1 {
            let prefix = &prompt_tokens[..prompt_tokens.len() - 1];
            target_engine.prefill_tokens(prefix, &mut target_kv);
            draft_engine.prefill_tokens(prefix, &mut draft_kv);
        }

        let mut last_token = *prompt_tokens.last().unwrap();
        let mut generated_count = 0;

        while generated_count < 200 {
            let base_seq_len = target_kv.current_seq_len;

            let mut draft_predictions = Vec::with_capacity(k_drafts);
            let mut draft_input = last_token;
            for _ in 0..k_drafts {
                let next_token = draft_engine.forward_single_token(draft_input, &mut draft_kv);
                draft_predictions.push(next_token);
                draft_input = next_token;
            }

            let mut verify_inputs = Vec::with_capacity(k_drafts + 1);
            verify_inputs.push(last_token);
            verify_inputs.extend_from_slice(&draft_predictions);

            let target_predictions = target_engine.forward_batch(&verify_inputs, &mut target_kv);

            let mut accepted_count = 0;
            let mut hit_eos = false;

            for i in 0..k_drafts {
                if draft_predictions[i] == target_predictions[i] {
                    accepted_count += 1;
                    let word = target_engine.tokenizer.decode(draft_predictions[i]);
                    if target_engine.is_eos(draft_predictions[i], &word) {
                        hit_eos = true;
                        break;
                    }
                    print!("{}", word);
                } else {
                    break;
                }
            }

            if hit_eos {
                io::stdout().flush().unwrap();
                break;
            }

            let correction_token = target_predictions[accepted_count];
            let correction_word = target_engine.tokenizer.decode(correction_token);
            if target_engine.is_eos(correction_token, &correction_word) {
                io::stdout().flush().unwrap();
                break;
            }

            print!("{}", correction_word);
            io::stdout().flush().unwrap();

            let valid_len = base_seq_len + 1 + accepted_count;
            target_kv.rewind(valid_len);

            if accepted_count == k_drafts {
                draft_engine.forward_single_token(draft_predictions[k_drafts - 1], &mut draft_kv);
            } else {
                draft_kv.rewind(valid_len);
            }

            last_token = correction_token;
            generated_count += accepted_count + 1;
        }
    }

    fn greedy_token(logits: &Tensor) -> u32 {
        logits
            .data
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, _)| idx as u32)
            .unwrap_or(0)
    }

    fn forward_single_token(&self, token_id: u32, kv_cache: &mut KVCache) -> u32 {
        let pos = kv_cache.current_seq_len;
        let mut hidden_state = self.embedding.forward(token_id as usize);

        for (i, block) in self.blocks.iter().enumerate() {
            hidden_state = block
                .forward(
                    &hidden_state,
                    pos,
                    i,
                    kv_cache,
                    &self.rope_inv_freq,
                    self.config.rms_norm_eps,
                )
                .unwrap();
        }
        kv_cache.current_seq_len += 1;

        hidden_state = hidden_state
            .rms_norm(&self.final_norm, self.config.rms_norm_eps)
            .unwrap();
        let logits = self.lm_head.forward(&hidden_state).unwrap();
        Self::greedy_token(&logits)
    }

    fn prefill_tokens(&self, tokens: &[u32], kv_cache: &mut KVCache) {
        if !tokens.is_empty() {
            let _ = self.prefill_batch(tokens, kv_cache);
        }
    }

    fn forward_batch(&self, tokens: &[u32], kv_cache: &mut KVCache) -> Vec<u32> {
        let mut predictions = Vec::with_capacity(tokens.len());
        for &token_id in tokens {
            predictions.push(self.forward_single_token(token_id, kv_cache));
        }
        predictions
    }

    pub fn generate_for_api(&self, prompt: &str, config: GenerationConfig) -> GenerationOutput {
        self.generate_streaming(prompt, config, |_| true)
    }

    pub fn generate(&self, prompt: &str, config: GenerationConfig) {
        let formatted_prompt = if prompt.contains("<|im_start|>")
            || prompt.contains("<|start_header_id|>")
        {
            prompt.to_string()
        } else if self.config.vocab_size >= 128256 {
            format!(
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a helpful, concise programming and AI assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                prompt
            )
        } else {
            format!(
                "<|im_start|>system\nYou are a helpful, concise programming and AI assistant.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                prompt
            )
        };

        println!("--------------------------------------------------");
        println!("Generation: {}", prompt);
        io::stdout().flush().unwrap();

        let output = self.generate_streaming(&formatted_prompt, config, |token| {
            print!("{}", token);
            io::stdout().flush().unwrap();
            true
        });
        let decode_ms = output.total_latency_ms.saturating_sub(output.ttft_ms);
        let tok_per_sec = if decode_ms > 0 {
            (output.completion_tokens as f64) / (decode_ms as f64 / 1000.0)
        } else {
            0.0
        };

        println!("\n--------------------------------------------------");
        println!(" Performance Benchmarks:");
        println!(
            "   - TTFT:    {} ms ({} prompt tok)",
            output.ttft_ms, output.prompt_tokens
        );
        println!(
            "   - Decode:  {} tok in {} ms ({:.2} tok/s)",
            output.completion_tokens, decode_ms, tok_per_sec
        );
        println!("   - Latency: {} ms", output.total_latency_ms);
        println!("   - Memory:  {:.2} MB", output.kv_memory_mb);
    }
}
