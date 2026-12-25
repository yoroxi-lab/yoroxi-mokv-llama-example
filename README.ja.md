# yoroxi-mokv-llama-example

[English README (README.md)](README.md) | [MoKV 本体リポジトリ](https://github.com/yoroxi-lab/yoroxi-mokv) | [MoKV Prefill リポジトリ](https://github.com/yoroxi-lab/yoroxi-mokv-prefill)

**普段お使いの `llama.cpp`（GGUF モデル）のまま、プロンプトを長くせずに外部資料を覚えさせて高速に答えられる、ネイティブ C++20 実装です（`llama.cpp` 本体へのパッチ不要）。**

> **どのリポジトリを使えばいい？**
> - **Python や OpenAI 互換サーバーで気軽に試したい** → [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv)
> - **普段の GGUF モデル（`llama.cpp`）で高速に動かしたい** → **このリポジトリ（`yoroxi-mokv-llama-example`）**
> - **少ない VRAM で 8K〜32K+ の長文を OOM せずに速く読みたい** → [`yoroxi-mokv-prefill`](https://github.com/yoroxi-lab/yoroxi-mokv-prefill)
> - **Hybrid Linear+Full Attention（2-bit MoE）の最小 PoC を見たい** → [`yoroxi-mokv-strata-example`](https://github.com/yoroxi-lab/yoroxi-mokv-strata-example)

## なぜ `mokv-llama` なのか？（メリットとトレードオフ）

### メリット
- **手持ちの GGUF モデルでそのまま試せる**: `.gguf` ファイルを 1 つ指定して `--demo` を実行するだけで、記憶・想起・無関係質問のスルー・即時忘却まで体験できます。
- **実文書（複数文段落）では Dense RAG より高速**: プロンプトを増やさず（`+0` トークン）、500 問の SQuAD v1.1 評価で Dense Embedding RAG 比 **`1.60×` 高速**（総時間 `0.62×`）。
- **`llama.cpp` 本体への改造ゼロ**: 上流 `llama.cpp` の公開 C API のみで動作します（`third_party/llama.cpp` を未改変のまま [`5090ef28`](https://github.com/ggml-org/llama.cpp/commit/5090ef2882aa8c665218b633b840ef48afd186c0) に固定済み）。

### トレードオフと制約
- **SQuAD 500 問の精度・FP トレードオフ**: Substring 正答率は Dense RAG 比 `-6.2 pt`（`66.4%` vs `72.6%`）、無関係 FP は Dense + Z-Gate で `6/20 (30%)`（Z-Gate なしで `19/20`）。
- **1 文（約 15 トークン）の極短事実**: RAG の追加トークンが極小なため、マウント時間により総時間は RAG 比 `1.05×〜1.19×` になります（Decode スループットは `Gemma-4-E4B` で `1.05×`）。実文書（複数文段落）で `1.60×` 高速化します。
- **専用保存フォーマット**: `llama.cpp` 標準の `llama_state_seq_save_file`（`.mokv_kv`）を使用しており、Python 版 `yoroxi-mokv` の `YRNKV002`（`.mokv`）とは別形式です。

> **上流への PR・統合について**: MIT ライセンスで公開しています。もし興味のある方がいれば、ご自身の責任のうえ上流 `llama.cpp`（例：`llama-server` や `llama-cli` へのネイティブ統合など）へ PR を出していただいて構いません（`yoroxi-mokv` へのクレジット表記を歓迎します）。

---

## 仕組み（開発者向け：パッチ不要の `llama.cpp` C API 統合）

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

## 実測結果（非 MoKV ベースライン比）

*以下の比率はすべて同一モデル・同一ハードウェア（単一アイドル RTX 5060 Ti 16 GB, CUDA 13.4）における非 MoKV ベースラインとの比較です。絶対秒数・`ms`・`tok/s` はリンク先の生 JSON を参照してください。*

### 1. 組み込み 5 ステップ `--demo`（プロンプト `+0` トークン・フォークパッチゼロ）

| モデル（GGUF） | ステップ | Prompt tok | Decode 速度（`mokv_off` 比） | 活性 Expert | 出力 |
|---|---|---:|---:|---:|---|
| **`Qwen3-0.6B-Q5_K_M`** | `1. mokv_off`（基準） | 24 | `1.00×` | 0 | `1,000°C` *（幻覚）* |
| | **`2. mokv_on` (Hyperion-9)** | **24 (`+0`)** | `0.98×` | **1** | **`1842 K` (✓)** |
| | **`3. mokv_on` (Aurelia-7)** | **23 (`+0`)** | `0.98×` | **1** | **`Veridite` (✓)** |
| | `4. mokv_on`（無関係） | 17 | `0.99×` | **0 (0% FP)** | `Paris` (✓) |
| | `5. mokv_on`（削除後） | 24 | `1.01×` | **0** | `1,000°C` *（即時完全忘却 ✓）* |
| **`Gemma-4-E4B-it-Q4_K_M`** | `1. mokv_off`（基準） | 25 | `1.00×` | 0 | `1,850°C` *（幻覚）* |
| | **`2. mokv_on` (Hyperion-9)** | **25 (`+0`)** | **`1.11×`** | **1** | **`1842 Kelvin.` (✓)** |
| | **`3. mokv_on` (Aurelia-7)** | **23 (`+0`)** | `0.93×` | **1** | **`Veridite.` (✓)** |
| | `4. mokv_on`（無関係） | 17 | `0.74×` | **0 (0% FP)** | `Paris.` (✓) |
| | `5. mokv_on`（削除後） | 25 | **`1.18×`** | **0** | `1,850°C.` *（即時完全忘却 ✓）* |

### 2. C++ 3 条件ベンチマーク（`--bench`, 20 知識＋10 無関係＝計 30 問）

生 JSON：[`benchmarks/raw/benchmark_qwen3_0.6b.json`](benchmarks/raw/benchmark_qwen3_0.6b.json) | [`benchmarks/raw/benchmark_gemma4_e4b.json`](benchmarks/raw/benchmark_gemma4_e4b.json)

| モデル（GGUF） | 条件 | 知識想起 | 無関係 FP | Prompt tok（基準比） | Decode 速度（`no_memory` 比） | 総時間（RAG 比） |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen3-0.6B-Q5_K_M`** | `1_no_memory` | 0/20 (0%) | 0/10 | `1.00×` | `1.00×` | `1.01×` |
| | `2_rag_prompt`（同一ルーター） | 20/20 (100%) | 1/10 | `1.68×` (`+68%`) | `0.99×` | `1.00×`（基準） |
| | **`3_mokv_on`（`.mokv_kv`）** | **19/20 (95%)** | 1/10 | **`1.00×` (`+0%`)** | `0.95×` | `1.05×` |
| **`Gemma-4-E4B-it-Q4_K_M`** | `1_no_memory` | 0/20 (0%) | 0/10 | `1.00×` | `1.00×` | `1.05×` |
| | `2_rag_prompt`（同一ルーター） | 20/20 (100%) | 1/10 | `1.71×` (`+71%`) | `0.97×` | `1.00×`（基準） |
| | **`3_mokv_on`（`.mokv_kv`）** | **20/20 (100%)** | 1/10 | **`1.00×` (`+0%`)** | **`1.01×`（RAG 比 `1.05×`）** | `1.19×` |

*（注：1 文 15 トークンだけの極短事実では RAG の追加トークンが小さいため、マウント時間により総時間は RAG 比 `1.05×〜1.19×` となります。実際の段落規模である下の SQuAD 500 問では、総時間でも MoKV が **`1.60×` 高速** です。）*

### 3. 偏りのない公開データセット — 全 48 記事・500 問 Stanford SQuAD v1.1（`Gemma-4-E4B-it-Q4_K_M`, 計 2,560 C++ GPU クエリ）

生 JSON：[`benchmarks/raw/benchmark_squad_v11_500q_gemma4_e4b.json`](benchmarks/raw/benchmark_squad_v11_500q_gemma4_e4b.json) | 再現スクリプト：[`scripts/benchmark_squad_v11_500q.py`](scripts/benchmark_squad_v11_500q.py)

| 条件 | Substring 正答率 (500 問) | Token F1 | 無関係 FP (20 問) | Prompt tok（基準比） | 速度比（Dense RAG 比） |
|---|---:|---:|---:|---:|---:|
| `1_no_memory` | `73/500 (14.6%)` | `7.8` | — | `1.00×` | `1.15×` |
| `2_dense_embedding_rag`（`all-MiniLM-L6-v2` テキスト挿入） | **`363/500 (72.6%)`** | `28.4` | — | `7.04×` (`+604%`) | `1.00×`（基準） |
| **`3_mokv_lexical_kv`**（C++ `MoKVRouter` → KV） | `332/500 (66.4%)` | **`47.5` (`+19.1`)** | `19/20`\* | **`1.00×` (`+0%`)** | **`1.60×` 高速** |
| **`4_mokv_dense_kv`**（`all-MiniLM-L6-v2` → KV） | `331/500 (66.2%)` | **`44.8` (`+16.4`)** | `20/20` | **`1.00×` (`+0%`)** | **`1.60×` 高速** |
| **`5_mokv_dense_zgate_kv`**（Dense + Z-Gate → KV） | `331/500 (66.2%)` | **`44.4` (`+16.0`)** | **`6/20` (`-70%`)** | **`1.00×` (`+0%`)** | **`1.59×` 高速** |

*（\*全 48 記事に均等分散した 500 問で、MoKV は Dense Embedding RAG 比 **`1.60×` 高速**（プロンプト `+0` tok）、Substring 正答率では Dense RAG が `+6.2%` 上回る結果となりました。Token F1 に関する注記：段落全文をプロンプトに貼る `2_dense_embedding_rag` では `Gemma-4-E4B` が段落の説明文ごと長めに回答する傾向があるため F1 の Precision が下がり（`28.4`）、短く直接答えた MoKV が `44.4〜47.5` となっています。Dense 検索に Z-Gate を足すと正答率を一切落とさず無関係 FP を **`-70%`（`20/20 → 6/20`）** 削減できます。なお、最小構成の C++ 字面ルーターには Python 版の `log10(N)` 下限ゲートが未実装のため、500 段落の Wikipedia に対する一般常識語での字面 FP が `19/20` 出ています。）*

### 4. $O(L)$ `--block-prefill`（`Gemma-4-E4B-it-Q4_K_M`, 20 ブロック）

- 256 トークン × 20 ブロックの長文中間（`Reactor Solis-88 → 412 seconds`）を $O(L)$ 独立エンコード。
- 質問時 **`ptok = 24`（`+0` コンテキスト）**・**`mount = 7.63 ms`**・**`experts = 1`** → **`412 seconds.` (✓)**！

---

## 謝辞・クレジット

本リポジトリは、**[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)**（検証済みコミット [`5090ef28`](https://github.com/ggml-org/llama.cpp/commit/5090ef2882aa8c665218b633b840ef48afd186c0) を未改変のサブモジュールとして参照）の上に構築した **MoKV 統合サンプル実装** であり、`llama.cpp` の公式リリースではありません。素晴らしいオープンソース推論エンジンを開発・公開されている Georgi Gerganov 氏、GGML チーム、およびすべての `llama.cpp` コントリビューターの皆様に深く感謝いたします。公式の最新版については [上流 `llama.cpp` リポジトリ](https://github.com/ggml-org/llama.cpp) をご参照ください。

## ライセンス

MIT License（[`LICENSE`](LICENSE) を参照）。
