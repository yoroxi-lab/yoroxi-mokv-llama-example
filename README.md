# yoroxi-mokv-llama-example

[日本語版 README (README.ja.md)](README.ja.md) | [Core MoKV Repo](https://github.com/yoroxi-lab/yoroxi-mokv) | [MoKV Prefill Repo](https://github.com/yoroxi-lab/yoroxi-mokv-prefill)

**Give your existing `llama.cpp` GGUF models external memory without lengthening your prompts — fast native C++20 speed, zero patches to `llama.cpp`.**

> **Which MoKV repo should I use?**
> - **Want to try in Python / OpenAI API server?** → [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv)
> - **Want fast native GGUF (`llama.cpp`) on your GPU/CPU?** → **This repo (`yoroxi-mokv-llama-example`)**
> - **Want to read long 8K–32K+ documents on small VRAM without OOM?** → [`yoroxi-mokv-prefill`](https://github.com/yoroxi-lab/yoroxi-mokv-prefill)
> - **Want a minimal Hybrid Linear+Full Attention (2-bit MoE) PoC?** → [`yoroxi-mokv-strata-example`](https://github.com/yoroxi-lab/yoroxi-mokv-strata-example)

## Key Benefits

1. **Works With Your Existing GGUF Models**: Just pass any `.gguf` file and run `--demo` to see MoKV remember new facts, ignore unrelated questions, and forget on command in under a minute.
2. **Faster Than RAG on Real Documents (With Explicit Accuracy/FP Trade-off)**: Keeps prompts short (`+0` extra document tokens), running **`1.60×` faster** than Dense Embedding RAG on 500-question SQuAD v1.1 (`78.7 s` vs `126.1 s`) at native C++ GPU speed (`80–490 tok/s`). *Trade-off*: on this 500-Q benchmark, Substring Accuracy is `-6.2 pt` lower than Dense Embedding RAG (`66.4%` vs `72.6%`) and Unrelated FP is `6/20 (30%)` with Dense + Z-Gate (`19/20` without Z-Gate) — see the full table below.
3. **Zero Patches to `llama.cpp`**: Built purely on upstream `llama.cpp`'s public C API (`third_party/llama.cpp` pinned to verified commit [`5090ef28`](https://github.com/ggml-org/llama.cpp/commit/5090ef2882aa8c665218b633b840ef48afd186c0)).

> **Upstream Contributions Welcome**: MIT-licensed. If you want to bring native MoKV support (e.g., into `llama-server` or `llama-cli`) to upstream `llama.cpp`, you are welcome to submit a PR upstream at your own discretion (attribution to `yoroxi-mokv` is appreciated).
>
> **Storage Format Note**: `mokv-llama` persists expert snapshots as `.mokv_kv` using `llama.cpp`'s native `llama_state_seq_save_file` API (separate from Python `yoroxi-mokv`'s `YRNKV002` `.mokv` binary format).

---

## How It Works (For Developers: Zero-Patch `llama.cpp` C API)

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

*(Note: On 1-sentence 15-token facts, prompt-RAG adds only `+15` tokens, so `4.45 ms` mount overhead and slightly more verbose answers make total wall time `2.94 s` vs `2.47 s` despite MoKV's faster decode throughput `83.70` vs `79.83 tok/s`. On real multi-sentence paragraphs below, MoKV is **`1.60×` faster in total wall time**.)*

### 3. Unbiased Public Dataset — 48-Article 500-Q Stanford SQuAD v1.1 (`Gemma-4-E4B-it-Q4_K_M`, 2,560 C++ GPU Queries)

Raw JSON: [`benchmarks/raw/benchmark_squad_v11_500q_gemma4_e4b.json`](benchmarks/raw/benchmark_squad_v11_500q_gemma4_e4b.json) | Reproduction script: [`scripts/benchmark_squad_v11_500q.py`](scripts/benchmark_squad_v11_500q.py)

| Condition | Substring Acc (500 Q) | Token F1 | Unrelated FP (20 Q) | Mean Prompt Tok | Mean Mount | 500-Q Wall Time |
|---|---:|---:|---:|---:|---:|---:|
| `1_no_memory` | `73/500 (14.6%)` | `7.8` | — | `26.8` | `0.00 ms` | `109.79 s` |
| `2_dense_embedding_rag` (`all-MiniLM-L6-v2` text) | **`363/500 (72.6%)`** | `28.4` | — | `188.7` (`+604%`) | `0.00 ms` | `126.14 s` |
| **`3_mokv_lexical_kv`** (C++ `MoKVRouter` → KV) | `332/500 (66.4%)` | **`47.5` (`+19.1`)** | `19/20`\* | **`26.8` (`+0%`)** | `13.67 ms` | **`78.70 s` (`1.60×` faster)** |
| **`4_mokv_dense_kv`** (`all-MiniLM-L6-v2` → KV) | `331/500 (66.2%)` | **`44.8` (`+16.4`)** | `20/20` | **`26.8` (`+0%`)** | `7.82 ms` | **`78.89 s` (`1.60×` faster)** |
| **`5_mokv_dense_zgate_kv`** (Dense + Z-Gate → KV) | `331/500 (66.2%)` | **`44.4` (`+16.0`)** | **`6/20` (`-70%`)** | **`26.8` (`+0%`)** | **`7.61 ms`** | **`79.58 s` (`1.59×` faster)** |

*(\*Across 500 Wikipedia paragraphs spanning all 48 articles — zero article-order bias — MoKV runs **`1.60×` faster than Dense Embedding RAG** at `+0` prompt tokens, while Dense RAG retains a `+6.2%` edge on Substring Accuracy. Note on Token F1: when the full paragraph is pasted into the prompt (`2_dense_embedding_rag`), `Gemma-4-E4B` tends to produce longer explanatory sentences, lowering F1 precision (`28.4`), whereas MoKV outputs shorter direct answers (`44.4–47.5`). Adding a Z-Gate to Dense retrieval cuts unrelated-query false positives by **`-70%` (`20/20 → 6/20`)** with zero accuracy loss. The minimal C++ lexical router does not yet include Python `yoroxi-mokv`'s `log10(N)` `min_raw` floor, which causes `19/20` lexical FP when general-knowledge nouns appear across 500 Wikipedia paragraphs.)*

### 4. $O(L)$ `--block-prefill` (`Gemma-4-E4B-it-Q4_K_M`, 20 Blocks)

- Encoded 20 fixed `256`-token blocks with a mid-document needle (`Reactor Solis-88 → 412 seconds`).
- Query at **`ptok = 24` (`+0` context tokens)**, **`mount = 7.63 ms`**, **`experts = 1`** → **`412 seconds.` (✓)**!

---

## Acknowledgments

This repository is an **example MoKV integration built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** (pinned unmodified as a submodule at commit [`5090ef28`](https://github.com/ggml-org/llama.cpp/commit/5090ef2882aa8c665218b633b840ef48afd186c0)). It is not an official `llama.cpp` release. We deeply thank Georgi Gerganov, the GGML team, and all `llama.cpp` contributors for building such a clean, fast, and extensible open-source inference engine — please visit the [upstream `llama.cpp` repository](https://github.com/ggml-org/llama.cpp) for the official project and latest releases.

## License

MIT License — see [`LICENSE`](LICENSE).
