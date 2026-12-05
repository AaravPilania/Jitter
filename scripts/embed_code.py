"""Frozen neural embeddings for IDoFT test sources.

Default model is MiniLM (CPU-feasible for ~250k rows). Pass --model microsoft/codebert-base
with --sample N for a Flakify-style CodeBERT probe on a stratified subset.

Writes:
  data/processed/<tag>_embeddings.f16.memmap
  data/processed/<tag>_embeddings.index.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "data" / "processed" / "idoft_tests.csv.gz"
SOURCES = ROOT / "data" / "processed" / "idoft_sources.csv.gz"


def tag_for(model: str) -> str:
    return re.sub(r"[^\w.-]+", "_", model.split("/")[-1]).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--sample", type=int, default=0, help="if >0, stratified sample this many rows")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tag = tag_for(args.model)
    out_emb = ROOT / "data" / "processed" / f"{tag}_embeddings.f16.memmap"
    out_idx = ROOT / "data" / "processed" / f"{tag}_embeddings.index.json"

    tests = pd.read_csv(TESTS, usecols=["project", "test_id", "tokens", "flaky"], keep_default_na=False)
    src = (
        pd.read_csv(SOURCES, keep_default_na=False).drop_duplicates(["project", "test_id"], keep="first")
        if SOURCES.exists() else pd.DataFrame()
    )
    merged = tests.merge(src, on=["project", "test_id"], how="left") if len(src) else tests.assign(source="")
    if len(merged) != len(tests):
        raise SystemExit(f"source merge changed row count {len(tests)} → {len(merged)}")
    texts = []
    for _, r in merged.iterrows():
        s = str(r.get("source") or "").strip()
        if len(s) < 8:
            s = str(r.get("tokens") or "")[:500]
        texts.append(s if s else "empty")
    texts = np.array(texts, dtype=object)
    n_all = len(texts)
    idx = np.arange(n_all)
    if args.sample and args.sample < n_all:
        rng = np.random.default_rng(args.seed)
        flaky = merged["flaky"].to_numpy() == 1
        pos = idx[flaky]
        neg = idx[~flaky]
        n_pos = min(len(pos), args.sample // 2)
        n_neg = min(len(neg), args.sample - n_pos)
        idx = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)])
        rng.shuffle(idx)
        print(f"sample {len(idx)} / {n_all} (pos={n_pos} neg={n_neg})")

    use_st = "sentence-transformers" in args.model or args.model.startswith("sentence-transformers") or "MiniLM" in args.model or "codesearch" in args.model
    # default MiniLM path uses ST; CodeBERT uses transformers
    use_st = "codebert" not in args.model.lower() and "unixcoder" not in args.model.lower() and "codet5" not in args.model.lower()

    t0 = time.time()
    if use_st:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(args.model, device="cpu")
        dim = model.get_sentence_embedding_dimension()
        emb = np.memmap(out_emb, dtype=np.float16, mode="w+", shape=(n_all, dim))
        emb[:] = 0
        # encode selected rows in batches
        selected_texts = texts[idx].tolist()
        vecs = model.encode(
            selected_texts, batch_size=args.batch, show_progress_bar=True,
            convert_to_numpy=True, normalize_embeddings=True,
        ).astype(np.float16)
        emb[idx] = vecs
        emb.flush()
    else:
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModel.from_pretrained(args.model).eval()
        dim = model.config.hidden_size
        emb = np.memmap(out_emb, dtype=np.float16, mode="w+", shape=(n_all, dim))
        emb[:] = 0
        with torch.inference_mode():
            for i in range(0, len(idx), args.batch):
                batch_idx = idx[i : i + args.batch]
                chunk = texts[batch_idx].tolist()
                batch = tok(chunk, padding=True, truncation=True, max_length=args.max_len, return_tensors="pt")
                out = model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = ((out * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy().astype(np.float16)
                emb[batch_idx] = pooled
                if (i // args.batch) % 10 == 0:
                    rate = max(i + args.batch, 1) / max(time.time() - t0, 1e-6)
                    print(f"  {min(i+args.batch,len(idx))}/{len(idx)}  {rate:.1f} seq/s", flush=True)
                    emb.flush()
        emb.flush()

    meta = {
        "model": args.model, "tag": tag, "n": n_all, "dim": int(dim),
        "written_rows": int(len(idx)), "row_indices": idx.tolist() if args.sample else None,
        "sample": args.sample or None, "seconds": round(time.time() - t0, 1),
        "path": str(out_emb.relative_to(ROOT)), "backend": "sentence-transformers" if use_st else "transformers",
    }
    out_idx.write_text(json.dumps(meta, indent=2))
    print(f"done in {meta['seconds']}s → {out_emb} dim={dim}")


if __name__ == "__main__":
    main()
