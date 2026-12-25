# yoroxi-mokv-llama-example

[English README (README.md)](README.md) | [MoKV 本体リポジトリ](https://github.com/yoroxi-lab/yoroxi-mokv) | [MoKV Prefill リポジトリ](https://github.com/yoroxi-lab/yoroxi-mokv-prefill)

**上流 [`llama.cpp`](https://github.com/ggml-org/llama.cpp) の公開 C API のみで動作する、ネイティブ C++20 MoKV（Mixture of KV）＋ $O(L)$ ブロック Prefill の参考実装**です（`llama.cpp` 本体へのフォークパッチ不要！）。

> **上流への PR・統合について**: 本プロジェクトは MIT ライセンスで公開しています。もし興味のある方がいれば、ご自身の責任のうえ上流 `llama.cpp`（例：`llama-server` や `llama-cli` へのネイティブ統合など）へ PR を出していただいて構いません（`yoroxi-mokv` へのクレジット表記を歓迎します）。

---

## 仕組み（パッチ不要・上流 `llama.cpp` ネイティブ統合）

| MoKV 操作 | 使用する `llama.cpp` 公開 C API | メリット |
|---|---|---|
| **記憶化（`.mokv_kv` 保存）** | `llama_decode(seq=1)` ＋ `llama_state_seq_save_file` | 量子化済み KV キャッシュをそのままディスク保存 |
| **Prefill（100% 不変）** | `llama_decode(seq=0, pos=[0..L1-1])` | プロンプト Prefix を一切改変・再計算しない |
| **Decode 時動的 KV マウント** | `llama_state_seq_load_file(seq=2)` ＋ **`llama_memory_seq_add`**（GPU ネイティブ RoPE シフト）＋ **`llama_memory_seq_cp(2 -> 0)`**（ゼロコピー統合） | ミリ秒級の C++ ルーティング＋GPU ネイティブ RoPE 整合 |
| **エキスパート切替** | `llama_memory_seq_rm(seq=0, L1, -1)` | 予約枠 `[L1..-1]` のみ解放し Prefix `[0..L1-1]` を 100% 維持 |
| **即時完全忘却** | `std::filesystem::remove(kv_path)` | ファイル削除のみで完全忘却 |
| **$O(L)$ ブロック Prefill** | 固定 `256` トークン単位の独立エンコード | 線形 $O(L)$ エンコード・ピーク VRAM 一定 $O(1)$ |

---

## ビルド方法（CUDA / Metal / Vulkan / CPU）

`third_party/llama.cpp` は動作確認済みの上流コミット [`5090ef28`](https://github.com/ggml-org/llama.cpp/commit/5090ef2882aa8c665218b633b840ef48afd186c0) に Git submodule で固定されています（`--recursive` なしで clone した場合も CMake が同じコミットを自動取得します）。

```bash
# 検証済み llama.cpp submodule 付きで clone
git clone --recursive https://github.com/yoroxi-lab/yoroxi-mokv-llama-example.git
cd yoroxi-mokv-llama-example

# CUDA ビルド（既存ローカル利用時は -DLLAMA_CPP_DIR=/path/to/llama.cpp）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --target mokv-llama -j

# CPU ビルド
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target mokv-llama -j
```

---

## クイックデモ

```bash
# 1) 組み込み 5 ステップ検証（mokv_off -> mokv_on -> 想起 -> 無関係 0% FP -> 削除後忘却）
./build/mokv-llama --model /path/to/model.gguf --demo

# 2) 組み込み C++ 3 条件ベンチマーク（no_memory vs rag_prompt vs mokv_on、20 知識＋10 無関係）
./build/mokv-llama --model /path/to/model.gguf --bench --bench-out benchmarks/raw/benchmark_out.json

# 3) 任意の長文ファイルに対する O(L) ブロック Prefill ＋ +0 トークン質問
./build/mokv-llama --model /path/to/model.gguf --block-prefill ./long_doc.txt --prompt "What is the melting point?"

# 4) TSV バッチ評価（大規模 SQuAD / SpecPrefill 検証ハーネスから利用）
./build/mokv-llama --model /path/to/model.gguf --docs-tsv docs.tsv --queries-tsv queries.tsv --top-k 1 --kv-cap 1024

# 5) 対話 REPL（/remember, /forget, /list, /quit）
./build/mokv-llama --model /path/to/model.gguf
```

---

## 実測結果（単一アイドル RTX 5060 Ti 16 GB, CUDA 13.4）

### 1. 組み込み 5 ステップ `--demo`（プロンプト `+0` トークン・フォークパッチゼロ）

| モデル（GGUF） | ステップ | Prompt tok | マウント遅延 | Decode 速度 | 活性 Expert | 出力 |
|---|---|---:|---:|---:|---:|---|
| **`Qwen3-0.6B-Q5_K_M`** | `1. mokv_off` | 24 | 0.00 ms | 495.2 tok/s | 0 | `1,000°C`（幻覚） |
| | **`2. mokv_on` (Hyperion-9)** | **24 (+0)** | **2.64 ms** | **484.2 tok/s** | **1** | **`1842 K` (✓)** |
| | **`3. mokv_on` (Aurelia-7)** | **23 (+0)** | **2.85 ms** | **483.5 tok/s** | **1** | **`Veridite` (✓)** |
| | `4. mokv_on`（無関係） | 17 | 0.00 ms | 492.5 tok/s | **0 (0% FP)** | `Paris` (✓) |
| | `5. mokv_on`（削除後） | 24 | 0.00 ms | 501.1 tok/s | **0** | `1,000°C`（即時完全忘却 ✓） |
| **`Gemma-4-E4B-it-Q4_K_M`** | `1. mokv_off` | 25 | 0.00 ms | 73.0 tok/s | 0 | `1,850°C`（幻覚） |
| | **`2. mokv_on` (Hyperion-9)** | **25 (+0)** | **4.11 ms** | **80.9 tok/s** | **1** | **`1842 Kelvin.` (✓)** |
| | **`3. mokv_on` (Aurelia-7)** | **23 (+0)** | **5.60 ms** | **68.2 tok/s** | **1** | **`Veridite.` (✓)** |
| | `4. mokv_on`（無関係） | 17 | 0.00 ms | 54.2 tok/s | **0 (0% FP)** | `Paris.` (✓) |
| | `5. mokv_on`（削除後） | 25 | 0.00 ms | 86.5 tok/s | **0** | `1,850°C.`（即時完全忘却 ✓） |

### 2. C++ 3 条件ベンチマーク（`--bench`, 20 知識＋10 無関係＝計 30 問）

生 JSON：[`benchmarks/raw/benchmark_qwen3_0.6b.json`](benchmarks/raw/benchmark_qwen3_0.6b.json) | [`benchmarks/raw/benchmark_gemma4_e4b.json`](benchmarks/raw/benchmark_gemma4_e4b.json)

| モデル（GGUF, 20 件記憶化時間） | 条件 | 知識想起 | 無関係 FP | 平均 Prompt tok | Prefill | マウント | Decode 速度 | 総時間 (30問) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3-0.6B-Q5_K_M`** (`169.3 ms`) | `1_no_memory` | 0/20 (0%) | 0/10 | 21.77 | 1.15 ms | 0.00 ms | 482.28 tok/s | 1.53 s |
| | `2_rag_prompt`（同一ルーター） | 20/20 (100%) | 1/10 | 36.63 (+68%) | 0.39 ms | 0.00 ms | 477.25 tok/s | 1.52 s |
| | **`3_mokv_on`（`.mokv_kv`）** | **19/20 (95%)** | 1/10 | **21.77 (+0%)** | **0.39 ms** | **2.01 ms** | **456.42 tok/s** | **1.59 s** |
| **`Gemma-4-E4B-it-Q4_K_M`** (`279.1 ms`) | `1_no_memory` | 0/20 (0%) | 0/10 | 21.27 | 1.76 ms | 0.00 ms | 82.53 tok/s | 2.60 s |
| | `2_rag_prompt`（同一ルーター） | 20/20 (100%) | 1/10 | 36.27 (+71%) | 0.83 ms | 0.00 ms | 79.83 tok/s | 2.47 s |
| | **`3_mokv_on`（`.mokv_kv`）** | **20/20 (100%)** | 1/10 | **21.27 (+0%)** | **0.82 ms** | **4.45 ms** | **83.70 tok/s（最速）** | **2.94 s** |

*（注：無関係 FP `1/10` は同一 C++ ルーターを共有する `2_rag_prompt` と `3_mokv_on` で完全に一致しています。`Gemma-4-E4B-it-Q4_K_M` では、MoKV は **`20/20 (100%)` 想起**を `+0` プロンプトトークンで達成し、Decode スループット（`83.70` vs `79.83 tok/s`）でも RAG を上回りました。）*

### 3. $O(L)$ `--block-prefill`（`Gemma-4-E4B-it-Q4_K_M`, 20 ブロック）

- 256 トークン × 20 ブロックの長文中間（`Reactor Solis-88 → 412 seconds`）を $O(L)$ 独立エンコード。
- 質問時 **`ptok = 24`（`+0` コンテキスト）**・**`mount = 7.63 ms`**・**`experts = 1`** → **`412 seconds.` (✓)**！

---

## ライセンス

MIT License（[`LICENSE`](LICENSE) を参照）。
