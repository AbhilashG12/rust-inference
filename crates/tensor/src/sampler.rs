use crate::tensor::Tensor;
use std::collections::HashSet;

#[derive(Clone, Debug, PartialEq, Eq)]
enum JsonState {
    /// Before the opening `{` (allows leading whitespace or `{`)
    ExpectOpenBrace,
    /// Inside JSON structure outside string literals; tracks `{` depth (`depth >= 1`)
    InStructure { depth: usize },
    /// Inside `"..."` string literal; tracks brace depth outside strings
    InString { depth: usize, escaped: bool },
    /// Root `{` closed (`depth == 0`); only whitespace or EOS allowed
    Finished,
}

#[derive(Clone, Debug)]
pub struct JsonFsm {
    state: JsonState,
    started: bool,
}

impl JsonFsm {
    pub fn new() -> Self {
        Self {
            state: JsonState::ExpectOpenBrace,
            started: false,
        }
    }

    pub fn is_complete(&self) -> bool {
        self.started && self.state == JsonState::Finished
    }

    /// Simulates feeding a decoded token string without mutating `self`.
    pub fn can_accept(&self, piece: &str) -> bool {
        if piece.is_empty() {
            return false;
        }
        let mut clone = self.clone();
        for ch in piece.chars() {
            if !clone.step_char(ch) {
                return false;
            }
        }
        true
    }

    /// Commits a decoded token string to the FSM state.
    pub fn advance(&mut self, piece: &str) {
        for ch in piece.chars() {
            let _ = self.step_char(ch);
        }
    }

    fn step_char(&mut self, ch: char) -> bool {
        match &mut self.state {
            JsonState::ExpectOpenBrace => {
                if ch.is_ascii_whitespace() {
                    true
                } else if ch == '{' {
                    self.started = true;
                    self.state = JsonState::InStructure { depth: 1 };
                    true
                } else {
                    false
                }
            }
            JsonState::InStructure { depth } => {
                if ch.is_ascii_whitespace() {
                    true
                } else if ch == '"' {
                    self.state = JsonState::InString {
                        depth: *depth,
                        escaped: false,
                    };
                    true
                } else if ch == '{' {
                    *depth += 1;
                    true
                } else if ch == '}' {
                    if *depth == 0 {
                        return false;
                    }
                    *depth -= 1;
                    if *depth == 0 {
                        self.state = JsonState::Finished;
                    }
                    true
                } else {
                    // Numbers, booleans, null, colons, commas, brackets
                    matches!(
                        ch,
                        ':' | ',' | '[' | ']' | '-' | '+' | '.' | 'e' | 'E' | '0'..='9'
                            | 't' | 'r' | 'u' | 'f' | 'a' | 'l' | 's' | 'n' | 'o'
                    )
                }
            }
            JsonState::InString { depth, escaped } => {
                if *escaped {
                    *escaped = false;
                    true
                } else if ch == '\\' {
                    *escaped = true;
                    true
                } else if ch == '"' {
                    self.state = JsonState::InStructure { depth: *depth };
                    true
                } else {
                    // Control characters outside escape sequences break JSON strings
                    (ch as u32) >= 0x20
                }
            }
            JsonState::Finished => ch.is_ascii_whitespace(),
        }
    }
}

pub struct GenerationConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub max_tokens: usize,
    pub repetition_penalty: f32,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            max_tokens: 200,
            repetition_penalty: 1.2,
        }
    }
}

pub struct Sampler;

impl Sampler {
        
    pub fn sample_constrained<F>(
        logits: &Tensor,
        config: &GenerationConfig,
        history: &[u32],
        mut decode_id: F,
        fsm: &mut JsonFsm,
    ) -> u32
    where
        F: FnMut(u32) -> String,
    {
        if fsm.is_complete() {
            // Once a complete JSON object is closed, stop generating further tokens
            let mut masked = logits.data.clone();
            for v in &mut masked {
                *v = f32::NEG_INFINITY;
            }
            // Prefer EOS / newline-like low IDs if needed; caller checks `fsm.is_complete()`
            return 0;
        }

        let mut masked_logits = logits.data.clone();
        let mut allowed_count = 0usize;

        for (idx, logit) in masked_logits.iter_mut().enumerate() {
            let piece = decode_id(idx as u32);
            if !fsm.can_accept(&piece) {
                *logit = f32::NEG_INFINITY;
            } else {
                allowed_count += 1;
            }
        }

        // Fallback safety: if no single token can transition, allow all rather than NaN-ing
        if allowed_count == 0 {
            masked_logits.copy_from_slice(&logits.data);
        }

        let masked_tensor = Tensor::new(masked_logits, logits.shape.dims().to_vec())
            .unwrap_or_else(|_| logits.clone());
        let chosen = Self::sample(&masked_tensor, config, history);

        let chosen_piece = decode_id(chosen);
        fsm.advance(&chosen_piece);
        chosen
    }


    pub fn sample(logits: &Tensor, config: &GenerationConfig, history: &[u32]) -> u32 {
        let vocab_size = *logits.shape.dims().last().unwrap();
        let mut data = logits.data.clone();

        // 0. REPETITION PENALTY
        if config.repetition_penalty > 1.0 {
            let mut seen = HashSet::new();
            for &token in history.iter().rev().take(20) {
                seen.insert(token as usize);
            }

            for idx in seen {
                if idx < vocab_size {
                    let logit = data[idx];
                    // The standard HuggingFace penalty formula
                    if logit < 0.0 {
                        data[idx] = logit * config.repetition_penalty;
                    } else {
                        data[idx] = logit / config.repetition_penalty;
                    }
                }
            }
        }

        // 1. GREEDY
        if config.temperature == 0.0 {
            let mut max_idx = 0;
            let mut max_val = f32::NEG_INFINITY;
            for (i, &val) in data.iter().enumerate() {
                if val > max_val {
                    max_val = val;
                    max_idx = i;
                }
            }
            return max_idx as u32;
        }

        let mut temp_scaled: Vec<(usize, f32)> = data
            .iter()
            .enumerate()
            .map(|(i, &val)| (i, val / config.temperature))
            .collect();

        temp_scaled.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        if config.top_k > 0 && config.top_k < vocab_size {
            temp_scaled.truncate(config.top_k);
        }

        let max_logit = temp_scaled[0].1;
        let mut sum_exp = 0.0;
        let mut probs = Vec::with_capacity(temp_scaled.len());

        for &(idx, val) in &temp_scaled {
            let exp_val = (val - max_logit).exp();
            probs.push((idx, exp_val));
            sum_exp += exp_val;
        }

        let mut cumulative_prob = 0.0;
        let mut final_candidates = Vec::new();

        for (idx, exp_val) in probs {
            let prob = exp_val / sum_exp;
            cumulative_prob += prob;
            final_candidates.push((idx, prob));

            if cumulative_prob >= config.top_p {
                break;
            }
        }

        final_candidates[0].0 as u32
    }
}
