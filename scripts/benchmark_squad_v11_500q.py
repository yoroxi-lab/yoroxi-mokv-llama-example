#!/usr/bin/env python3
"""Reproducible 48-Article Unbiased 500-Q Stanford SQuAD v1.1 Benchmark for mokv-llama.

Evaluates 5 conditions on native C++ mokv-llama across all 48 SQuAD v1.1 dev articles
(zero article-order bias) plus 20 unrelated general-knowledge queries:
  1. 1_no_memory            — model alone (+0 context)
  2. 2_dense_embedding_rag  — top-1 all-MiniLM-L6-v2 paragraph injected into prompt
  3. 3_mokv_lexical_kv      — C++ MoKVRouter -> .mokv_kv (+0 prompt tokens)
  4. 4_mokv_dense_kv        — all-MiniLM-L6-v2 top-1 -> .mokv_kv (+0 prompt tokens)
  5. 5_mokv_dense_zgate_kv  — all-MiniLM-L6-v2 + Z-Gate (z>=3.0, cos>=0.35) -> .mokv_kv

Usage:
    python scripts/benchmark_squad_v11_500q.py \
      --mokv-llama ./build/mokv-llama \
      --model /path/to/Gemma-4-E4B-it-Q4_K_M.gguf \
      --squad-json /path/to/dev-v1.1.json \
      --output benchmarks/raw/benchmark_squad_v11_500q_gemma4_e4b.json
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import shutil
import string
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

SQUAD_DEV_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"

UNRELATED_QUESTIONS = [
    "What is the capital of France?",
    "What is the chemical symbol for gold?",
    "How many continents are there on Earth?",
    "What is the boiling point of water in Celsius?",
    "Who wrote the play Romeo and Juliet?",
    "What planet is known as the Red Planet?",
    "What is 15 multiplied by 4?",
    "What gas do plants primarily absorb for photosynthesis?",
    "Which ocean is the largest on Earth?",
    "How many days are in a standard leap year?",
    "What is the square root of 144?",
    "Which element has atomic number 1?",
    "What is the freezing point of water in Fahrenheit?",
    "How many sides does a hexagon have?",
    "Which organ pumps blood through the human body?",
    "What is the capital of Japan?",
    "How many minutes are in one hour?",
    "Which metal is liquid at room temperature?",
    "What is the speed of light approximately in km/s?",
    "How many planets are in the Solar System?",
]


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, golds: list[str]) -> float:
    pred_toks = normalize_answer(pred).split()
    best = 0.0
    for g in golds:
        gold_toks = normalize_answer(g).split()
        if not pred_toks or not gold_toks:
            continue
        common = collections.Counter(pred_toks) & collections.Counter(gold_toks)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        prec = num_same / len(pred_toks)
        rec = num_same / len(gold_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best * 100.0


def substring_hit(pred: str, golds: list[str]) -> bool:
    p = normalize_answer(pred)
    return any(normalize_answer(g) in p for g in golds if normalize_answer(g))


def load_unbiased_squad(squad_path: Path, n_questions: int = 500) -> tuple[list[str], list[dict]]:
    """Sample n_questions evenly across all 48 SQuAD v1.1 dev articles."""
    data = json.loads(squad_path.read_text(encoding="utf-8"))["data"]
    articles = []
    for art in data:
        pairs = []
        for para in art["paragraphs"]:
            ctx = para["context"].replace("\t", " ").replace("\n", " ").strip()
            for qa in para["qas"]:
                golds = [a["text"] for a in qa["answers"]]
                pairs.append((ctx, qa["question"].replace("\t", " ").replace("\n", " ").strip(), golds))
        articles.append(pairs)

    selected = []
    idx = 0
    while len(selected) < n_questions:
        added = False
        for pairs in articles:
            if idx < len(pairs) and len(selected) < n_questions:
                selected.append(pairs[idx])
                added = True
        if not added:
            break
        idx += 1

    ctx_to_id: dict[str, int] = {}
    docs: list[str] = []
    qas: list[dict] = []
    for ctx, q, golds in selected:
        if ctx not in ctx_to_id:
            ctx_to_id[ctx] = len(docs)
            docs.append(ctx)
        qas.append({"doc_idx": ctx_to_id[ctx], "question": q, "golds": golds})
    return docs, qas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mokv-llama", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--squad-json", default="")
    ap.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--questions", type=int, default=500)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--z-min", type=float, default=3.0)
    ap.add_argument("--cos-min", type=float, default=0.35)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    tmp = Path(tempfile.mkdtemp(prefix="mokv_squad500_"))
    try:
        squad_path = Path(args.squad_json) if args.squad_json else (tmp / "dev-v1.1.json")
        if not squad_path.exists():
            print(f"Downloading SQuAD v1.1 dev set to {squad_path}...")
            urllib.request.urlretrieve(SQUAD_DEV_URL, squad_path)

        docs, qas = load_unbiased_squad(squad_path, args.questions)
        print(f"Loaded {len(qas)} questions across {len(docs)} unique paragraphs (all 48 articles).")

        emb = SentenceTransformer(args.embed_model)
        doc_embs = emb.encode(docs, normalize_embeddings=True, show_progress_bar=False)
        q_texts = [x["question"] for x in qas]
        q_embs = emb.encode(q_texts, normalize_embeddings=True, show_progress_bar=False)
        u_embs = emb.encode(UNRELATED_QUESTIONS, normalize_embeddings=True, show_progress_bar=False)

        def dense_pick(vec: np.ndarray) -> tuple[int, float, float]:
            sims = doc_embs @ vec
            top_i = int(np.argmax(sims))
            top_v = float(sims[top_i])
            mu = float(np.mean(sims))
            sd = float(np.std(sims)) + 1e-8
            return top_i, top_v, (top_v - mu) / sd

        docs_tsv = tmp / "docs.tsv"
        with docs_tsv.open("w", encoding="utf-8") as f:
            for i, d in enumerate(docs):
                f.write(f"{i}\t{d}\n")

        queries_tsv = tmp / "queries.tsv"
        meta: list[tuple[str, bool, list[str]]] = []
        dense_r1 = 0
        zgate_r1 = 0
        with queries_tsv.open("w", encoding="utf-8") as f:
            for qa, qv in zip(qas, q_embs):
                q = qa["question"]
                golds = qa["golds"]
                di, cos, z = dense_pick(qv)
                dense_r1 += int(di == qa["doc_idx"])
                z_pass = (z >= args.z_min and cos >= args.cos_min)
                zgate_r1 += int(z_pass and di == qa["doc_idx"])

                p_base = f"{q} Answer concisely."
                p_rag = f"Reference: {docs[di]}\\nQuestion: {q} Answer concisely."
                f.write(f"1_no_memory\toff\t-1\t{p_base}\n")
                meta.append(("1_no_memory", False, golds))
                f.write(f"2_dense_embedding_rag\toff\t-1\t{p_rag}\n")
                meta.append(("2_dense_embedding_rag", False, golds))
                f.write(f"3_mokv_lexical_kv\tauto\t-1\t{p_base}\n")
                meta.append(("3_mokv_lexical_kv", False, golds))
                f.write(f"4_mokv_dense_kv\tforced\t{di}\t{p_base}\n")
                meta.append(("4_mokv_dense_kv", False, golds))
                if z_pass:
                    f.write(f"5_mokv_dense_zgate_kv\tforced\t{di}\t{p_base}\n")
                else:
                    f.write(f"5_mokv_dense_zgate_kv\toff\t-1\t{p_base}\n")
                meta.append(("5_mokv_dense_zgate_kv", False, golds))

            for uq, uv in zip(UNRELATED_QUESTIONS, u_embs):
                di, cos, z = dense_pick(uv)
                z_pass = (z >= args.z_min and cos >= args.cos_min)
                p_u = f"{uq} Answer concisely."
                f.write(f"3_mokv_lexical_kv\tauto\t-1\t{p_u}\n")
                meta.append(("3_mokv_lexical_kv", True, []))
                f.write(f"4_mokv_dense_kv\tforced\t{di}\t{p_u}\n")
                meta.append(("4_mokv_dense_kv", True, []))
                if z_pass:
                    f.write(f"5_mokv_dense_zgate_kv\tforced\t{di}\t{p_u}\n")
                else:
                    f.write(f"5_mokv_dense_zgate_kv\toff\t-1\t{p_u}\n")
                meta.append(("5_mokv_dense_zgate_kv", True, []))

        t0 = time.perf_counter()
        proc = subprocess.run(
            [args.mokv_llama, "--model", args.model, "--store", str(tmp / "store"),
             "--ngl", str(args.ngl), "--max-tokens", str(args.max_tokens),
             "--docs-tsv", str(docs_tsv), "--queries-tsv", str(queries_tsv)],
            capture_output=True, text=True, check=True,
        )
        total_cpp_s = round(time.perf_counter() - t0, 1)
        lines = [l for l in proc.stdout.splitlines() if "\t" in l]

        agg: dict[str, dict] = {}
        for line, (cond, is_unrel, golds) in zip(lines, meta):
            parts = line.split("\t", 7)
            ptok, pre, mnt, dec = int(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            ex, txt = int(parts[6]), (parts[7] if len(parts) > 7 else "")
            d = agg.setdefault(cond, {"ok": 0, "n": 0, "f1": [], "fp": 0, "un": 0, "ptok": [], "mnt": [], "wall_ms": 0.0})
            if is_unrel:
                d["un"] += 1
                d["fp"] += int(ex > 0)
            else:
                d["n"] += 1
                d["ok"] += int(substring_hit(txt, golds))
                d["f1"].append(token_f1(txt, golds))
                d["ptok"].append(ptok)
                d["mnt"].append(mnt)
                d["wall_ms"] += pre + dec

        conds = ["1_no_memory", "2_dense_embedding_rag", "3_mokv_lexical_kv", "4_mokv_dense_kv", "5_mokv_dense_zgate_kv"]
        rows = []
        for c in conds:
            d = agg[c]
            rows.append({
                "condition": c,
                "substring_acc": f"{d['ok']}/{d['n']} ({100.0 * d['ok'] / max(1, d['n']):.1f}%)",
                "mean_f1": round(sum(d["f1"]) / max(1, len(d["f1"])), 1),
                "unrelated_fp": f"{d['fp']}/{d['un']}" if d["un"] else "\u2014",
                "mean_ptok": round(sum(d["ptok"]) / max(1, len(d["ptok"])), 1),
                "mean_mount_ms": round(sum(d["mnt"]) / max(1, len(d["mnt"])), 2),
                "wall_500q_s": round(d["wall_ms"] / 1000.0, 2),
            })

        out = {
            "model": Path(args.model).stem,
            "articles": 48,
            "questions": len(qas),
            "total_cpp_s": total_cpp_s,
            "dense_r1": f"{dense_r1}/{len(qas)}",
            "zgate_r1": f"{zgate_r1}/{len(qas)}",
            "results": rows,
        }
        print(json.dumps(out, indent=2))
        if args.output:
            outp = Path(args.output)
            outp.parent.mkdir(parents=True, exist_ok=True)
            outp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
