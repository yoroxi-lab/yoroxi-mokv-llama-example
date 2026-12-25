# yoroxi-mokv-llama-example

[日本語版 README (README.ja.md)](README.ja.md) | [Core MoKV Repo](https://github.com/yoroxi-lab/yoroxi-mokv) | [MoKV Prefill Repo](https://github.com/yoroxi-lab/yoroxi-mokv-prefill)

**Give your existing `llama.cpp` GGUF models external memory without lengthening your prompts — fast native C++20 speed, zero patches to `llama.cpp`.**

> **Which MoKV repo should I use?**
> - **Want to try in Python / OpenAI API server?** → [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv)
> - **Want fast native GGUF (`llama.cpp`) on your GPU/CPU?** → **This repo (`yoroxi-mokv-llama-example`)**
> - **Want to read long 8K–32K+ documents on small VRAM without OOM?** → [`yoroxi-mokv-prefill`](https://github.com/yoroxi-lab/yoroxi-mokv-prefill)
> - **Want a minimal Hybrid Linear+Full Attention (2-bit MoE) PoC?** → [`yoroxi-mokv-strata-example`](https://github.com/yoroxi-lab/yoroxi-mokv-strata-example)

## Why `mokv-llama`? (Benefits & Trade-Offs)

### Benefits
- **Works With Your Existing GGUF Models**: Pass any `.gguf` file and run `--demo` to see MoKV remember new facts, ignore unrelated questions, and forget on command.
- **Faster Than Dense RAG on Multi-Sentence Paragraphs**: Keeps prompts short (`+0` extra document tokens), running **`1.60×` faster** than Dense Embedding RAG on 500-question SQuAD v1.1 (`0.62×` wall time).
- **Zero Patches to `llama.cpp`**: Built purely on upstream `llama.cpp`'s public C API (`third_party/llama.cpp` pinned unmodified at [`5090ef28`](https://github.com/ggml-org/llama.cpp/commit/5090ef2882aa8c665218b633b840ef48afd186c0)).

### Trade-Offs & Scope
- **Accuracy / FP trade-off on SQuAD 500-Q**: Substring Accuracy is `-6.2 pt` lower than Dense Embedding RAG (`66.4%` vs `72.6%`), and Unrelated FP is `6/20 (30%)` with Dense + Z-Gate (`19/20` without Z-Gate).
- **Short 1-sentence facts**: When prompt-RAG adds only `+15` tokens, mount latency makes total wall time `1.05×–1.19×` of RAG despite equal or faster decode throughput (`1.05×` on `Gemma-4-E4B`); MoKV wins in wall time on multi-sentence documents.
- **Separate binary format**: Uses `llama.cpp`'s native `llama_state_seq_save_file` (`.mokv_kv`), separate from Python `yoroxi-mokv`'s `YRNKV002` `.mokv` format.

> **Upstream Contributions Welcome**: MIT-licensed. If you want to bring native MoKV support (e.g., into `llama-server` or `llama-cli`) to upstream `llama.cpp`, you are welcome to submit a PR upstream at your own discretion (attribution to `yoroxi-mokv` is appreciated).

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

## Measured Results (MoKV vs. Non-MoKV Baselines)

*All ratios below compare MoKV against the non-MoKV baseline on the same model and hardware (single idle RTX 5060 Ti 16 GB, CUDA 13.4). See the linked raw JSON files for absolute timings (`s`/`ms`) and `tok/s`.*

### 1. Built-In 5-Step `--demo` (`+0` Prompt Tokens, Zero Fork Patches)

| Model (GGUF) | Step | Prompt Tok | Decode Speed vs. `mokv_off` | Experts | Output |
|---|---|---:|---:|---:|---|
| **`Qwen3-0.6B-Q5_K_M`** | `1. mokv_off` (baseline) | 24 | `1.00×` | 0 | `1,000°C` *(hallucinated)* |
| | **`2. mokv_on` (Hyperion-9)** | **24 (`+0`)** | `0.98×` | **1** | **`1842 K` (✓)** |
| | **`3. mokv_on` (Aurelia-7)** | **23 (`+0`)** | `0.98×` | **1** | **`Veridite` (✓)** |
| | `4. mokv_on` (unrelated) | 17 | `0.99×` | **0 (0% FP)** | `Paris` (✓) |
| | `5. mokv_on` (post-forget) | 24 | `1.01×` | **0** | `1,000°C` *(exact unlearning ✓)* |
| **`Gemma-4-E4B-it-Q4_K_M`** | `1. mokv_off` (baseline) | 25 | `1.00×` | 0 | `1,850°C` *(hallucinated)* |
| | **`2. mokv_on` (Hyperion-9)** | **25 (`+0`)** | **`1.11×`** | **1** | **`1842 Kelvin.` (✓)** |
| | **`3. mokv_on` (Aurelia-7)** | **23 (`+0`)** | `0.93×` | **1** | **`Veridite.` (✓)** |
| | `4. mokv_on` (unrelated) | 17 | `0.74×` | **0 (0% FP)** | `Paris.` (✓) |
| | `5. mokv_on` (post-forget) | 25 | **`1.18×`** | **0** | `1,850°C.` *(exact unlearning ✓)* |

### 2. 3-Way C++ Benchmark (`--bench`, 20 Knowledge + 10 Unrelated = 30 Queries)

Raw JSONs: [`benchmarks/raw/benchmark_qwen3_0.6b.json`](benchmarks/raw/benchmark_qwen3_0.6b.json) | [`benchmarks/raw/benchmark_gemma4_e4b.json`](benchmarks/raw/benchmark_gemma4_e4b.json)

| Model (GGUF) | Condition | Knowledge Recall | Unrelated FP | Prompt Tok vs. Baseline | Decode Speed vs. `no_memory` | Wall Time vs. RAG |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen3-0.6B-Q5_K_M`** | `1_no_memory` | 0/20 (0%) | 0/10 | `1.00×` | `1.00×` | `1.01×` |
| | `2_rag_prompt` (same router) | 20/20 (100%) | 1/10 | `1.68×` (`+68%`) | `0.99×` | `1.00×` (baseline) |
| | **`3_mokv_on` (`.mokv_kv`)** | **19/20 (95%)** | 1/10 | **`1.00×` (`+0%`)** | `0.95×` | `1.05×` |
| **`Gemma-4-E4B-it-Q4_K_M`** | `1_no_memory` | 0/20 (0%) | 0/10 | `1.00×` | `1.00×` | `1.05×` |
| | `2_rag_prompt` (same router) | 20/20 (100%) | 1/10 | `1.71×` (`+71%`) | `0.97×` | `1.00×` (baseline) |
| | **`3_mokv_on` (`.mokv_kv`)** | **20/20 (100%)** | 1/10 | **`1.00×` (`+0%`)** | **`1.01×` (`1.05×` vs. RAG)** | `1.19×` |

*(Note: On 1-sentence 15-token facts, prompt-RAG adds only `+15` tokens, so mount latency makes total wall time `1.05×–1.19×` of RAG. On real multi-sentence paragraphs below, MoKV is **`1.60×` faster** in total wall time.)*

### 3. Unbiased Public Dataset — 48-Article 500-Q Stanford SQuAD v1.1 (`Gemma-4-E4B-it-Q4_K_M`, 2,560 C++ GPU Queries)

Raw JSON: [`benchmarks/raw/benchmark_squad_v11_500q_gemma4_e4b.json`](benchmarks/raw/benchmark_squad_v11_500q_gemma4_e4b.json) | Reproduction script: [`scripts/benchmark_squad_v11_500q.py`](scripts/benchmark_squad_v11_500q.py)

| Condition | Substring Acc (500 Q) | Token F1 | Unrelated FP (20 Q) | Prompt Tok vs. Baseline | Speedup vs. Dense RAG |
|---|---:|---:|---:|---:|---:|
| `1_no_memory` | `73/500 (14.6%)` | `7.8` | — | `1.00×` | `1.15×` |
| `2_dense_embedding_rag` (`all-MiniLM-L6-v2` text) | **`363/500 (72.6%)`** | `28.4` | — | `7.04×` (`+604%`) | `1.00×` (baseline) |
| **`3_mokv_lexical_kv`** (C++ `MoKVRouter` → KV) | `332/500 (66.4%)` | **`47.5` (`+19.1`)** | `19/20`\* | **`1.00×` (`+0%`)** | **`1.60×` faster** |
| **`4_mokv_dense_kv`** (`all-MiniLM-L6-v2` → KV) | `331/500 (66.2%)` | **`44.8` (`+16.4`)** | `20/20` | **`1.00×` (`+0%`)** | **`1.60×` faster** |
| **`5_mokv_dense_zgate_kv`** (Dense + Z-Gate → KV) | `331/500 (66.2%)` | **`44.4` (`+16.0`)** | **`6/20` (`-70%`)** | **`1.00×` (`+0%`)** | **`1.59×` faster** |

*(\*Across 500 Wikipedia paragraphs spanning all 48 articles — zero article-order bias — MoKV runs **`1.60×` faster than Dense Embedding RAG** at `+0` prompt tokens, while Dense RAG retains a `+6.2%` edge on Substring Accuracy. Note on Token F1: when the full paragraph is pasted into the prompt (`2_dense_embedding_rag`), `Gemma-4-E4B` tends to produce longer explanatory sentences, lowering F1 precision (`28.4`), whereas MoKV outputs shorter direct answers (`44.4–47.5`). Adding a Z-Gate to Dense retrieval cuts unrelated-query false positives by **`-70%` (`20/20 → 6/20`)** with zero accuracy loss. The minimal C++ lexical router does not yet include Python `yoroxi-mokv`'s `log10(N)` `min_raw` floor, which causes `19/20` lexical FP when general-knowledge nouns appear across 500 Wikipedia paragraphs.)*

### 4. $O(L)$ `--block-prefill` (`Gemma-4-E4B-it-Q4_K_M`, 20 Blocks)

- Encoded 20 fixed `256`-token blocks with a mid-document needle (`Reactor Solis-88 → 412 seconds`).
- Query at **`ptok = 24` (`+0` context tokens)**, **`mount = 7.63 ms`**, **`experts = 1`** → **`412 seconds.` (✓)**!

---

## Acknowledgments

This repository is an **example MoKV integration built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** (pinned unmodified as a submodule at commit [`5090ef28`](https://github.com/ggml-org/llama.cpp/commit/5090ef2882aa8c665218b633b840ef48afd186c0)). It is not an official `llama.cpp` release. We deeply thank Georgi Gerganov, the GGML team, and all `llama.cpp` contributors for building such a clean, fast, and extensible open-source inference engine — please visit the [upstream `llama.cpp` repository](https://github.com/ggml-org/llama.cpp) for the official project and latest releases.

## License

MIT License — see [`LICENSE`](LICENSE).
