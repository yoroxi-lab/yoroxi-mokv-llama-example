# yoroxi-mokv-llama-example

[日本語版 README (README.ja.md)](README.ja.md) | [Core MoKV Repo](https://github.com/yoroxi-lab/yoroxi-mokv) | [MoKV Prefill Repo](https://github.com/yoroxi-lab/yoroxi-mokv-prefill)

**Native C++20 MoKV (Mixture of KV) + $O(L)$ Block Prefill integrated with upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp)** — zero patches to `llama.cpp` internals, built purely on `libllama`'s public C API!

> **Upstream Contributions Welcome**: This reference implementation is MIT-licensed. If you are interested in bringing native MoKV support (e.g., into `llama-server` or `llama-cli`) to upstream `llama.cpp`, you are welcome to submit a PR upstream at your own discretion (attribution to `yoroxi-mokv` is appreciated).

---

## How It Works (Zero-Patch Upstream `llama.cpp` Integration)

| MoKV Operation | Native `llama.cpp` Public C API | Benefit |
|---|---|---|
| **Remember (`.mokv_kv` encode)** | `llama_decode(seq=1)` + `llama_state_seq_save_file` | Quantized KV snapshot saved directly to disk |
| **Prefill (100% Immutable)** | `llama_decode(seq=0, pos=[0..L1-1])` | Prompt prefix is **never mutated or recomputed** |
| **Dynamic KV Mount (Decode)** | `llama_state_seq_load_file(seq=2)` + **`llama_memory_seq_add`** (native GPU RoPE shift) + **`llama_memory_seq_cp(2 -> 0)`** (zero-copy mount) | Sub-millisecond C++ routing + native GPU RoPE alignment |
| **Expert Switch / Unmount** | `llama_memory_seq_rm(seq=0, L1, -1)` | Clears only reserve/tail slots; prefix `[0..L1-1]` stays 100% intact |
| **Instant Exact Unlearning** | `std::filesystem::remove(kv_path)` | Exact deletion in 1 syscall |
| **$O(L)$ Block Prefill** | Fixed `256`-token chunks encoded independently | Linear $O(L)$ encode, flat $O(1)$ peak VRAM |

---

## Build (CUDA / Metal / Vulkan / CPU)

`third_party/llama.cpp` is pinned as a Git submodule to the verified upstream commit [`5090ef28`](https://github.com/ggml-org/llama.cpp/commit/5090ef2882aa8c665218b633b840ef48afd186c0) (CMake also falls back to fetching this exact commit automatically if cloned without `--recursive`).

```bash
# Clone with pinned upstream llama.cpp submodule
git clone --recursive https://github.com/yoroxi-lab/yoroxi-mokv-llama-example.git
cd yoroxi-mokv-llama-example

# CUDA build (or pass -DLLAMA_CPP_DIR=/path/to/existing/llama.cpp)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --target mokv-llama -j

# CPU-only build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target mokv-llama -j
```

---

## Quick Demo

```bash
# 1) Built-in 5-step verification (mokv_off -> mokv_on -> recall -> 0% FP -> post-forget)
./build/mokv-llama --model /path/to/model.gguf --demo

# 2) Built-in 3-way C++ benchmark (no_memory vs rag_prompt vs mokv_on, 20 knowledge + 10 unrelated)
./build/mokv-llama --model /path/to/model.gguf --bench --bench-out benchmarks/raw/benchmark_out.json

# 3) O(L) Block Prefill on any long file + query at +0 prompt tokens
./build/mokv-llama --model /path/to/model.gguf --block-prefill ./long_doc.txt --prompt "What is the melting point?"

# 4) Batch TSV evaluation (used by large-scale SQuAD / SpecPrefill harnesses)
./build/mokv-llama --model /path/to/model.gguf --docs-tsv docs.tsv --queries-tsv queries.tsv --top-k 1 --kv-cap 1024

# 5) Interactive REPL (/remember, /forget, /list, /quit)
./build/mokv-llama --model /path/to/model.gguf
```

---

## Measured Live Results (Single Idle RTX 5060 Ti 16 GB, CUDA 13.4)

### 1. Built-In 5-Step `--demo` (`+0` Prompt Tokens, Zero Fork Patches)

| Model (GGUF) | Step | Prompt Tok | Mount Latency | Decode Speed | Experts | Output |
|---|---|---:|---:|---:|---:|---|
| **`Qwen3-0.6B-Q5_K_M`** | `1. mokv_off` | 24 | 0.00 ms | 495.2 tok/s | 0 | `1,000°C` (hallucinated) |
| | **`2. mokv_on` (Hyperion-9)** | **24 (+0)** | **2.64 ms** | **484.2 tok/s** | **1** | **`1842 K` (✓)** |
| | **`3. mokv_on` (Aurelia-7)** | **23 (+0)** | **2.85 ms** | **483.5 tok/s** | **1** | **`Veridite` (✓)** |
| | `4. mokv_on` (unrelated) | 17 | 0.00 ms | 492.5 tok/s | **0 (0% FP)** | `Paris` (✓) |
| | `5. mokv_on` (post-forget) | 24 | 0.00 ms | 501.1 tok/s | **0** | `1,000°C` (exact unlearning ✓) |
| **`Gemma-4-E4B-it-Q4_K_M`** | `1. mokv_off` | 25 | 0.00 ms | 73.0 tok/s | 0 | `1,850°C` (hallucinated) |
| | **`2. mokv_on` (Hyperion-9)** | **25 (+0)** | **4.11 ms** | **80.9 tok/s** | **1** | **`1842 Kelvin.` (✓)** |
| | **`3. mokv_on` (Aurelia-7)** | **23 (+0)** | **5.60 ms** | **68.2 tok/s** | **1** | **`Veridite.` (✓)** |
| | `4. mokv_on` (unrelated) | 17 | 0.00 ms | 54.2 tok/s | **0 (0% FP)** | `Paris.` (✓) |
| | `5. mokv_on` (post-forget) | 25 | 0.00 ms | 86.5 tok/s | **0** | `1,850°C.` (exact unlearning ✓) |

### 2. 3-Way C++ Benchmark (`--bench`, 20 Knowledge + 10 Unrelated = 30 Queries)

Raw JSONs: [`benchmarks/raw/benchmark_qwen3_0.6b.json`](benchmarks/raw/benchmark_qwen3_0.6b.json) | [`benchmarks/raw/benchmark_gemma4_e4b.json`](benchmarks/raw/benchmark_gemma4_e4b.json)

| Model (GGUF, 20-Expert Encode) | Condition | Knowledge Recall | Unrelated FP | Mean Prompt Tok | Prefill | Mount | Decode Speed | Total Wall (30q) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3-0.6B-Q5_K_M`** (`169.3 ms`) | `1_no_memory` | 0/20 (0%) | 0/10 | 21.77 | 1.15 ms | 0.00 ms | 482.28 tok/s | 1.53 s |
| | `2_rag_prompt` (same router) | 20/20 (100%) | 1/10 | 36.63 (+68%) | 0.39 ms | 0.00 ms | 477.25 tok/s | 1.52 s |
| | **`3_mokv_on` (`.mokv_kv`)** | **19/20 (95%)** | 1/10 | **21.77 (+0%)** | **0.39 ms** | **2.01 ms** | **456.42 tok/s** | **1.59 s** |
| **`Gemma-4-E4B-it-Q4_K_M`** (`279.1 ms`) | `1_no_memory` | 0/20 (0%) | 0/10 | 21.27 | 1.76 ms | 0.00 ms | 82.53 tok/s | 2.60 s |
| | `2_rag_prompt` (same router) | 20/20 (100%) | 1/10 | 36.27 (+71%) | 0.83 ms | 0.00 ms | 79.83 tok/s | 2.47 s |
| | **`3_mokv_on` (`.mokv_kv`)** | **20/20 (100%)** | 1/10 | **21.27 (+0%)** | **0.82 ms** | **4.45 ms** | **83.70 tok/s (fastest)** | **2.94 s** |

*(Note: `1/10` unrelated FP is identical between `2_rag_prompt` and `3_mokv_on` because both use the exact same C++ router. On `Gemma-4-E4B-it-Q4_K_M`, `3_mokv_on` matches `20/20 (100%)` recall at `+0` prompt tokens with **higher decode throughput (`83.70` vs `79.83 tok/s`)** than prompt-injected RAG.)*

### 3. $O(L)$ `--block-prefill` (`Gemma-4-E4B-it-Q4_K_M`, 20 Blocks)

- Encoded 20 fixed `256`-token blocks with a mid-document needle (`Reactor Solis-88 → 412 seconds`).
- Query at **`ptok = 24` (`+0` context tokens)**, **`mount = 7.63 ms`**, **`experts = 1`** → **`412 seconds.` (✓)**!

---

## License

MIT License — see [`LICENSE`](LICENSE).
