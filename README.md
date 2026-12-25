# yoroxi-mokv-llama-example

[日本語版 README (README.ja.md)](README.ja.md) | [Core MoKV Repo](https://github.com/yoroxi-lab/yoroxi-mokv) | [MoKV Prefill Repo](https://github.com/yoroxi-lab/yoroxi-mokv-prefill)

**Native C++20 MoKV (Mixture of KV) + $O(L)$ Block Prefill integrated with upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp)** — zero patches to `llama.cpp` internals, built purely on `libllama`'s public C API!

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

```bash
# CUDA build (automatically fetches upstream llama.cpp, or pass -DLLAMA_CPP_DIR=/path/to/llama.cpp)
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

# 2) O(L) Block Prefill on any long file + query at +0 prompt tokens
./build/mokv-llama --model /path/to/model.gguf --block-prefill ./long_doc.txt --prompt "What is the melting point?"

# 3) Interactive REPL (/remember, /forget, /list, /quit)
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

### 2. $O(L)$ `--block-prefill` (`Gemma-4-E4B-it-Q4_K_M`, 20 Blocks)

- Encoded 20 fixed `256`-token blocks with a mid-document needle (`Reactor Solis-88 → 412 seconds`).
- Query at **`ptok = 24` (`+0` context tokens)**, **`mount = 7.63 ms`**, **`experts = 1`** → **`412 seconds.` (✓)**!

---

## License

MIT License — see [`LICENSE`](LICENSE).
