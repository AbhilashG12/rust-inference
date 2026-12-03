use crate::config::ModelConfig;
use crate::tokenizer::Tokenizer;
use tensor::cache::KVCache;
use tensor::nn::{DecodeScratch, Embedding, Linear, TransformerBlock};
use tensor::sampler::{GenerationConfig, JsonFsm, Sampler};
use tensor::tensor::Tensor;

const FSM_CONSTRAIN_MAX_TOKENS: usize = 14;

fn is_balanced_json_object(s: &str) -> bool {
    let trimmed = s.trim_start();
    if !trimmed.starts_with('{') {
        return false;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for ch in trimmed.chars() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
        } else if ch == '"' {
            in_string = true;
        } else if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return true;
            }
        }
    }
    false
}

pub struct TurnStats {
    pub delta_prefill_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: u64,
    pub total_ms: u64,
    pub kv_memory_mb: f32,
}

pub struct AgentSession<'a> {
    tokenizer: &'a Tokenizer,
    embedding: &'a Embedding,
    blocks: &'a [TransformerBlock],
    final_norm: &'a Tensor,
    lm_head: &'a Linear,
    config: &'a ModelConfig,
    rope_inv_freq: &'a [f32],
    eos_ids: &'a [u32],

    kv_cache: KVCache,
    /// Full token sequence representing the conversation prefix + assistant output so far.
    pub tokens: Vec<u32>,
    /// Number of tokens already committed into `kv_cache` (0..=kv_cache.current_seq_len).
    pub prefilled_len: usize,
}

impl<'a> AgentSession<'a> {
    pub fn new(
        tokenizer: &'a Tokenizer,
        embedding: &'a Embedding,
        blocks: &'a [TransformerBlock],
        final_norm: &'a Tensor,
        lm_head: &'a Linear,
        config: &'a ModelConfig,
        rope_inv_freq: &'a [f32],
        eos_ids: &'a [u32],
        system_prompt: &str,
        max_seq_len: usize,
    ) -> Self {
        let head_dim = config.hidden_size / config.num_attention_heads;
        let mut session = Self {
            tokenizer,
            embedding,
            blocks,
            final_norm,
            lm_head,
            config,
            rope_inv_freq,
            eos_ids,
            kv_cache: KVCache::new(blocks.len(), max_seq_len, head_dim),
            tokens: Vec::with_capacity(max_seq_len),
            prefilled_len: 0,
        };
        if !system_prompt.is_empty() {
            session.append_text(system_prompt);
        }
        session
    }

    pub fn append_text(&mut self, text: &str) {
        let encoded = self.tokenizer.encode(text);
        self.tokens.extend(encoded);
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

    fn run_prefill_delta(
        &mut self,
        kv_dim: usize,
        intermediate_dim: usize,
    ) -> (Tensor, usize, DecodeScratch) {
        let mut scratch = DecodeScratch::new(
            self.config.hidden_size,
            kv_dim,
            intermediate_dim,
            self.config.vocab_size,
            self.kv_cache.max_seq_len,
        )
        .unwrap();

        let delta = &self.tokens[self.prefilled_len..];
        let delta_len = delta.len();

        if delta_len == 0 {
            let last_id = *self.tokens.last().expect("session tokens empty");
            let pos = self.kv_cache.current_seq_len.saturating_sub(1);
            let mut hidden = self.embedding.forward(last_id as usize);
            for (i, block) in self.blocks.iter().enumerate() {
                hidden = block
                    .forward(
                        &hidden,
                        pos,
                        i,
                        &mut self.kv_cache,
                        self.rope_inv_freq,
                        self.config.rms_norm_eps,
                    )
                    .unwrap();
            }
            let normed = hidden
                .rms_norm(self.final_norm, self.config.rms_norm_eps)
                .unwrap();
            let logits = self.lm_head.forward(&normed).unwrap();
            return (logits, 0, scratch);
        }

        if delta_len == 1 {
            let tok_id = delta[0];
            let pos = self.kv_cache.current_seq_len;
            let embed_row = self.embedding.forward(tok_id as usize);
            scratch.x_curr.data.copy_from_slice(&embed_row.data);

            for (i, block) in self.blocks.iter().enumerate() {
                block
                    .forward_scratch(
                        pos,
                        i,
                        &mut self.kv_cache,
                        self.rope_inv_freq,
                        self.config.rms_norm_eps,
                        &mut scratch,
                    )
                    .unwrap();
            }
            self.kv_cache.current_seq_len += 1;
            self.prefilled_len = self.tokens.len();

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
            let logits =
                Tensor::new(scratch.logits.data.clone(), vec![1, self.config.vocab_size]).unwrap();
            return (logits, 1, scratch);
        }

        let m = delta_len;
        let start_pos = self.kv_cache.current_seq_len;
        let hidden_dim = self.config.hidden_size;

        let mut batch_data = Vec::with_capacity(m * hidden_dim);
        for &tok_id in delta {
            let row = self.embedding.forward(tok_id as usize);
            batch_data.extend_from_slice(&row.data);
        }
        let mut hidden_states = Tensor::new(batch_data, vec![m, hidden_dim]).unwrap();

        for (i, block) in self.blocks.iter().enumerate() {
            hidden_states = block
                .forward_batch(
                    &hidden_states,
                    start_pos,
                    i,
                    &mut self.kv_cache,
                    self.rope_inv_freq,
                    self.config.rms_norm_eps,
                )
                .unwrap();
        }
        self.kv_cache.current_seq_len += m;
        self.prefilled_len = self.tokens.len();

        let last_start = (m - 1) * hidden_dim;
        let last_row = Tensor::new(
            hidden_states.data[last_start..last_start + hidden_dim].to_vec(),
            vec![1, hidden_dim],
        )
        .unwrap();
        let last_norm = last_row
            .rms_norm(self.final_norm, self.config.rms_norm_eps)
            .unwrap();
        let logits = self.lm_head.forward(&last_norm).unwrap();
        (logits, delta_len, scratch)
    }

    fn pick_next_token(
        &self,
        logits: &Tensor,
        config: &GenerationConfig,
        fsm: &mut Option<JsonFsm>,
        generated_count: usize,
    ) -> u32 {
        if let Some(machine) = fsm {
            if generated_count < FSM_CONSTRAIN_MAX_TOKENS {
                let tok = Sampler::sample_constrained(
                    logits,
                    config,
                    &self.tokens,
                    |id| self.tokenizer.decode(id),
                    machine,
                );
                let word = self.tokenizer.decode(tok);
                machine.advance(&word);
                return tok;
            }
        }
        Sampler::sample(logits, config, &self.tokens)
    }

    /// Generates assistant tokens while reusing the prefix KV cache.
    /// Enable `constrain_json = true` during JSON tool-call turns; keep `false` for prose/final answers.
    pub fn generate_turn<F>(
        &mut self,
        config: &GenerationConfig,
        constrain_json: bool,
        mut on_token: F,
    ) -> (String, TurnStats)
    where
        F: FnMut(&str) -> bool,
    {
        let start_time = std::time::Instant::now();
        let head_dim = self.config.hidden_size / self.config.num_attention_heads;
        let kv_dim = self.config.num_key_value_heads * head_dim;
        let intermediate_dim = self.blocks[0].ffn_gate.weight.out_features();
        let bytes_per_token = 2 * self.blocks.len() * kv_dim * 4;

        let mut fsm = if constrain_json {
            Some(JsonFsm::new())
        } else {
            None
        };

        let (mut logits, delta_prefill_tokens, mut scratch) =
            self.run_prefill_delta(kv_dim, intermediate_dim);

        let mut generated_count = 0usize;
        let mut next_token = self.pick_next_token(&logits, config, &mut fsm, generated_count);
        let mut next_word = self.tokenizer.decode(next_token);
        let ttft_ms = start_time.elapsed().as_millis() as u64;

        let mut out_text = String::new();

        if self.is_eos(next_token, &next_word) {
            return (
                out_text,
                TurnStats {
                    delta_prefill_tokens,
                    completion_tokens: 0,
                    ttft_ms,
                    total_ms: start_time.elapsed().as_millis() as u64,
                    kv_memory_mb: (bytes_per_token * self.tokens.len()) as f32 / (1024.0 * 1024.0),
                },
            );
        }

        out_text.push_str(&next_word);
        self.tokens.push(next_token);
        generated_count += 1;
        if !on_token(&next_word) {
            self.prefilled_len = self.tokens.len();
            return (
                out_text,
                TurnStats {
                    delta_prefill_tokens,
                    completion_tokens: generated_count,
                    ttft_ms,
                    total_ms: start_time.elapsed().as_millis() as u64,
                    kv_memory_mb: (bytes_per_token * self.tokens.len()) as f32 / (1024.0 * 1024.0),
                },
            );
        }

        for _ in 1..config.max_tokens {
            let token_id = *self.tokens.last().unwrap();
            let pos = self.tokens.len() - 1;

            let embed_row = self.embedding.forward(token_id as usize);
            scratch.x_curr.data.copy_from_slice(&embed_row.data);

            for (i, block) in self.blocks.iter().enumerate() {
                block
                    .forward_scratch(
                        pos,
                        i,
                        &mut self.kv_cache,
                        self.rope_inv_freq,
                        self.config.rms_norm_eps,
                        &mut scratch,
                    )
                    .unwrap();
            }
            self.kv_cache.current_seq_len += 1;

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

            logits =
                Tensor::new(scratch.logits.data.clone(), vec![1, self.config.vocab_size]).unwrap();

            next_token = self.pick_next_token(&logits, config, &mut fsm, generated_count);
            next_word = self.tokenizer.decode(next_token);

            if self.is_eos(next_token, &next_word) {
                break;
            }

            out_text.push_str(&next_word);
            self.tokens.push(next_token);
            generated_count += 1;

            // Stop right after a balanced root closing brace (ignoring braces inside JSON strings)
            if constrain_json && next_word.contains('}') && is_balanced_json_object(&out_text) {
                on_token(&next_word);
                break;
            }

            if !on_token(&next_word) {
                break;
            }
        }

        self.prefilled_len = self.tokens.len();

        let total_kv_mb = (bytes_per_token * self.tokens.len()) as f32 / (1024.0 * 1024.0);
        (
            out_text,
            TurnStats {
                delta_prefill_tokens,
                completion_tokens: generated_count,
                ttft_ms,
                total_ms: start_time.elapsed().as_millis() as u64,
                kv_memory_mb: total_kv_mb,
            },
        )
    }
}
