# Rust Inference Engine (v1.2.0)

A pure-Rust LLM inference runtime, air-gapped RAG engine, and local coding agent built from first principles — no PyTorch, ONNX, llama.cpp, or external vector database dependencies anywhere in the execution core.

This project loads pretrained HuggingFace models (`Llama-3.2-3B-Instruct`, `SmolLM2` decoders, and `MiniLM` BERT encoders) directly from SafeTensors, manages memory layouts with custom strided tensors, executes hardware-accelerated `Q8_0` AVX2 SIMD inference with batched prefill and KV cache prefix reuse, and runs both an offline hybrid RAG REPL and a multi-step local coding agent.

## What is this?

This is **not** a wrapper around PyTorch, ONNX, llama.cpp, or a third-party vector DB. It is a custom-built systems-level inference, retrieval, and agent runtime:

- **Decoder Runtime (Llama 3.2 3B / SmolLM2):** RMSNorm, Rotary Positional Embeddings (RoPE), Grouped Query Attention (GQA), SwiGLU feed-forward networks, batched `M > 1` prefill (`forward_batch`), and a flat transposed KV Cache with prefix reuse (`AgentSession`).
- **Encoder Runtime (BERT / MiniLM):** LayerNorm, GELU, bi-directional self-attention, `token_type_embeddings`, `[PAD]` token filtering, Mean Pooling, and L2 Normalization.
- **Zero-Allocation Vector Store:** Flat contiguous `Vec<f32>` embedding matrix, dot-product cosine similarity, hybrid dense + lexical scoring, and zero-dependency `.ridx` binary index caching.
- **Local Coding Agent (`agent` subcommand):** Multi-step tool-calling loop over `read_file`, `create_file`, `edit_file`, `search_codebase`, and human-gated `run_command` execution, engineered to run reliably even on 3B-parameter local models.

**On dependencies:** the tensor, attention, quantization, vector search, and SIMD execution core — the actual mathematical engine — is hand-built with no ML framework underneath it. External crates are used only for solved, non-core problems: `safetensors` (weight file parsing), `tokenizers` (HuggingFace BPE/WordPiece tokenization), `memmap2` (zero-copy file loading), `serde`/`serde_json` (config & tool-call parsing), `clap` (CLI), `rayon` (CPU parallelism), `core_affinity` (thread pinning), and `thiserror` (error handling).

## Architecture

```text
                    ┌─────────────────────┐      ┌──────────────────────┐
                    │ HuggingFace Models  │      │ Local Workspace      │
                    │ (Llama 3.2 / MiniLM)│      │ (.rs, .html, .css,   │
                    │                     │      │  .js, .md, .txt, .csv)│
                    └──────────┬──────────┘      └──────────┬───────────┘
                               │                            │
                               ▼                            ▼
                    ┌─────────────────────┐      ┌──────────────────────┐
                    │ SafeTensors Loader  │      │ DocumentStore        │
                    │ (Dynamic Q8_0 Block)│      │ Chunking + CSV Prose │
                    └──────────┬──────────┘      └──────────┬───────────┘
                               │                            │
                               │                            ▼
                               │                 ┌──────────────────────┐
                               │                 │ EmbedderEngine       │
                               │                 │ (MiniLM-L6-v2 BERT)  │
                               │                 └──────────┬───────────┘
                               │                            │
                               │                            ▼
                               │                 ┌──────────────────────┐
                               │                 │ VectorStore (.ridx)  │
                               │                 │ Flat Matrix + Hybrid │
                               │                 └──────────┬───────────┘
                               │                            │ Top-K Context
                               ▼                            ▼
              ┌──────────────────────────────────────────────────────────┐
              │                Rust Inference Runtime                    │
              │                                                          │
              │  AgentSession (Incremental KV Cache Prefix Reuse)        │
              │        ↓                                                 │
              │  Batched Prefill (M > 1 GEMM) + AVX2 SIMD Q8_0 GEMV      │
              │        ↓                                                 │
              │  RMSNorm → RoPE → GQA (Transposed KV Cache) → SwiGLU     │
              │        ↓                                                 │
              │  Autoregressive Decode + JsonFsm / String-Aware Stop     │
              └────────────────────────────┬─────────────────────────────┘
                                           │
                      ┌────────────────────┴────────────────────┐
                      ▼                                         ▼
              Grounded RAG Output                       Local Coding Agent
                                                (read / create / edit / search /
                                                 gated run_command → final_answer)
```

## Local Coding Agent (v1.2)

The `agent` subcommand turns the inference engine and `.ridx` vector store into an offline coding assistant powered by `AgentSession` KV cache prefix reuse:

- **Stateful KV Cache Prefix Reuse (`AgentSession::run_prefill_delta`):** Commits the system prompt and prior tool observations into the KV cache once, tracking `prefilled_len`. Each subsequent agent step only prefills the new delta tokens (`&self.tokens[self.prefilled_len..]`) via batched `forward_batch`, avoiding redundant prompt recomputation across multi-turn loops.

**Built-In Tool Suite:**

- **`read_file`:** Reads bounded line ranges from workspace files.
- **`create_file`:** Creates brand-new files (HTML, CSS, JS, Rust) with automatic parent directory creation (`fs::create_dir_all`).
- **`edit_file`:** Performs exact, unique string replacements on existing files.
- **`search_codebase`:** Runs hybrid semantic + lexical search against the cached `.ridx` index.
- **`run_command`:** Executes shell commands (PowerShell on Windows, `sh` on Unix) behind an interactive `[y/N]` confirmation gate with configurable timeouts and duplicate-execution protection.

**Small-Model Resilience (3B Engineering):**

- **String-aware balanced brace detection (`is_balanced_json_object`)** so `{ ... }` blocks inside CSS/HTML or Rust code strings never trigger premature stop conditions.
- **Tolerant tool-call extraction (`parse_tool_call`)** with alias normalization and fallback extractors for malformed 3B JSON wrappers.
- **Direct raw-file generation fast path** for `create_file` tasks with automatic markdown code-fence stripping, eliminating JSON-escaping failures when generating HTML/CSS/code files.

## Air-Gapped RAG Pipeline (v1.1+)

The engine includes a complete 4-phase Retrieval-Augmented Generation pipeline built directly into the binary:

**Phase 1 — Pure-Rust BERT Embedder (`all-MiniLM-L6-v2`):** Runs bi-directional attention and GELU feed-forward layers over Q8_0 weights with FP32 bias broadcasting. Explicitly filters `[PAD]` tokens before Mean Pooling and L2 Normalization to prevent embedding collapse.

**Phase 2 — Native Document & Codebase Ingestion (`DocumentStore`):** Recursively crawls `.txt`, `.md`, `.csv`, `.rs`, `.html`, `.css`, and `.js` directories while skipping `target`, `.git`, and `node_modules`. Uses delimiter-aware sliding-window chunking within MiniLM's 128-token window, prepends `[File: <name>]` headers, and linearizes `.csv` rows into natural-language prose records.

**Phase 3 — Zero-Allocation Vector Store (`VectorStore`):** Stores all N document embeddings in a single contiguous `Vec<f32>` (`[N, 384]`) to eliminate heap pointer chasing. Because vectors are L2-normalized, cosine similarity reduces to a pure dot product. Combines dense similarity with an exact-keyword lexical boost, `BinaryHeap` Top-K selection, score-gap filtering, rayon parallel indexing, and zero-dependency binary persistence (`.ridx`).

**Phase 4 — Context-Aware Generation & REPL:** Boots both models and the binary index once into RAM for interactive `rag>` queries. Includes zero-match short-circuiting (refusing out-of-domain queries in ~20ms without touching the LLM), callback-based early decode aborts (`on_token -> bool`), and live telemetry (prompt tokens, TTFT, decode tok/s, and KV cache footprint).

## Engineering Journey & Challenges

### Productionizing & Achieving Accuracy

Wiring up pretrained Transformer models from scratch required tensor-by-tensor parity checks against a PyTorch golden reference:

- **SIMD Contiguity & Transposition:** The MatMul kernels use AVX2 hardware acceleration, which requires strict row-major contiguous memory. The loader physically allocates and flattens transposed matrices in RAM.
- **Tied Embeddings:** Models like SmolLM2 and Llama-3.2-3B omit `lm_head.weight` and reuse `embed_tokens`. The engine dynamically detects this and quantizes the shared matrix for final logits projection.
- **RoPE Rotation Order:** Adopted HuggingFace's split-half sinusoidal rotation across the head dimension rather than interleaved adjacent pairs.
- **Multi-Head Attention & GQA:** Splits queries into distinct heads, routes them to grouped key/value heads, and scales dot products by `1/sqrt(d_k)` before Softmax.
- **SwiGLU Gate:** Multiplies the SiLU-activated `gate_proj` with `up_proj` before `down_proj`.
- **Multi-Precision SafeTensors Ingestion (BF16 / F16 → F32):** Parses BF16 and F16 byte chunks directly into F32 execution tensors using zero-dependency IEEE 754 bitwise shifts.
- **Chat Templates & Structured Stopping:** Preserves special control tokens (`<|im_start|>`, `<|im_end|>`, `<|start_header_id|>`, `<|eot_id|>`), scopes Repetition Penalty to recent context, and supports immediate callback-driven early stopping.

### Systems Engineering & Performance Optimizations

- **Block-Wise Integer Quantization (Q8_0):** Groups every 32 weights into a block with 1 `f32` scale factor and `i8` weights, slashing memory-bandwidth traffic by 4x during decoding.
- **Batched Prefill (M > 1 GEMM) & Delta Caching:** Multi-token prompt deltas are processed in a single batched pass (`forward_batch`) instead of token-by-token, and committed into the KV cache so multi-turn agent sessions never re-prefill prior context.
- **SIMD-Optimized KV Cache Layouts:** Pre-allocated flat ring-buffer with physically transposed Key cache `[num_heads, head_dim, seq_len]` for linear L1-friendly scans, plus `KVCache::rewind` for speculative decoding rollback.
- **Zero-Allocation Decode Scratchpad (`DecodeScratch`):** Reuses pre-allocated buffers across autoregressive decode steps to eliminate per-token heap allocations.
- **Asymmetric Thread-Pool Pinning:** Uses `core_affinity` to permanently pin Rayon worker threads to physical CPU cores at boot, chunking matrices coarsely to eliminate OS scheduler overhead.

## Reproducible Benchmark

### Environment & Setup

| Setting | This Engine | llama.cpp (baseline) |
|---------|-------------|----------------------|
| Model | SmolLM2-360M-Instruct | SmolLM2-360M-Instruct |
| Precision | Q8_0 (8-bit block quantization) | Q8_0 (GGUF) |
| Backend | Rust CPU (AVX2 SIMD, Pinned Cores) | GGML (CPU) |
| Target CPU | `target-cpu=native` | Native |
| Prompt | "Explain quantum entanglement in detail " | "Explain quantum entanglement in detail " |

### Decode Performance & Profiling

| Engine | Decode Speed | Compute Precision | Engine Architecture |
|--------|--------------|-------------------|---------------------|
| This engine | ~15.5–24.9 tok/s | Q8_0 | Safe Rust, SIMD Auto-vectorization |
| llama.cpp | 19.4 tok/s | Q8_0 | C/Assembly, hand-tuned micro-kernels |

Operator profiling on the decode pass confirms ~89% of time is spent in `VecMatMul_Q8` and ~11% in `Attention_KVCached`.

### RAG Pipeline Benchmarks (180 Chunks / 160-Row CSV + Docs)

| Stage | Metric |
|-------|--------|
| Parallel Indexing (180 chunks, 12 cores) | ~3.60 s |
| Binary Cache Load (`rag_index.ridx`) | < 0.01 s |
| Hybrid Vector Search (MiniLM + Flat Matrix) | 15 – 34 ms |
| Out-of-Domain Short-Circuit | ~20 ms (0 LLM tokens) |

## Download Models & Tokenizers

```bash
# 1. SmolLM2-360M-Instruct (Lightweight Decoder LLM)
curl -L -o smollm-instruct.safetensors https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/model.safetensors
curl -L -o smollm_instruct_tokenizer.json https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/tokenizer.json

# 2. all-MiniLM-L6-v2 (BERT Embedder for RAG & Agent Codebase Search)
curl -L -o minilm-l6-v2.safetensors https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/model.safetensors
curl -L -o minilm_tokenizer.json https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json
```

For the local coding agent, place Llama-3.2-3B-Instruct SafeTensors weights (`llama32-3b.safetensors`), tokenizer (`llama32_3b_tokenizer.json`), and config (`llama32_3b_config.json`) in the workspace root.

> **Windows (PowerShell):** use `curl.exe` instead of `curl`, since `curl` is an alias for `Invoke-WebRequest`.

## Usage

Ensure `target-cpu=native` is enabled in `.cargo/config.toml` (or `$env:RUSTFLAGS = "-C target-cpu=native"`) to unlock hardware AVX2 acceleration.

### Local Coding Agent

```powershell
# 1. Inspect a source file and summarize architecture
cargo run --release -- agent `
  --llm llama32-3b.safetensors `
  --llm-tokenizer llama32_3b_tokenizer.json `
  --llm-config llama32_3b_config.json `
  --docs-dir crates `
  --index crates_index.ridx `
  --task "Inspect crates/model/src/session.rs and summarize how KV cache prefix reuse works." `
  --max-steps 4 `
  --threads 8

# 2. Generate a new standalone file (HTML/CSS/JS/Rust)
cargo run --release -- agent `
  --llm llama32-3b.safetensors `
  --llm-tokenizer llama32_3b_tokenizer.json `
  --llm-config llama32_3b_config.json `
  --docs-dir crates `
  --index crates_index.ridx `
  --task "Use create_file to build a clean dark-mode landing page in demo_web/index.html with embedded CSS for a Rust inference engine." `
  --max-steps 4 `
  --threads 8

# 3. Run a gated shell command (prompts [y/N] before executing)
cargo run --release -- agent `
  --llm llama32-3b.safetensors `
  --llm-tokenizer llama32_3b_tokenizer.json `
  --llm-config llama32_3b_config.json `
  --docs-dir crates `
  --index crates_index.ridx `
  --task "Run cargo check -p model using run_command and report whether it succeeded." `
  --max-steps 4 `
  --threads 8
```

### Air-Gapped RAG & Generation

```bash
# 1. Interactive Air-Gapped RAG REPL (builds & caches rag_index.ridx on first run)
cargo run --release -- rag --docs-dir "./docs" --reindex

# 2. Subsequent RAG runs (instant binary cache load)
cargo run --release -- rag --docs-dir "./docs"

# 3. One-Shot RAG Query
cargo run --release -- rag --docs-dir "./docs" --prompt "What port does quantum-vault run on?"

# 4. Standard Instruction / Code Generation (automatically wrapped in ChatML)
cargo run --release -- generate --model smollm-instruct.safetensors --tokenizer smollm_instruct_tokenizer.json --prompt "Write a for loop in java" --profile

# 5. Inspect SafeTensors architecture without executing
cargo run --release -- inspect --model smollm-instruct.safetensors
```

## Future Work (v1.3 and Beyond)

- **Interactive Agent REPL:** Keep the 3B model weights and `.ridx` index hot in RAM across multiple interactive tasks instead of reloading per command.
- **Speculative Decoding CLI:** Wire the implemented `generate_speculative` and `KVCache::rewind` primitives to a draft/target CLI flag.
- **Axum HTTP API Server:** Expose the local inference, RAG, and agent runtime behind an OpenAI-compatible `/v1/chat/completions` endpoint.
