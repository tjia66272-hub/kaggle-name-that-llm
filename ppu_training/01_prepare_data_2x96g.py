#!/usr/bin/env python3
"""
01_prepare_data_2x96g.py — Leakage-Free Data Preparation for 2x96GB PPU Training
================================================================================
Reads from /work/ntl/data (OSS) and writes fast parquets to /tmp/ntl_data (2.1TB local NVMe):
  - train_folds.parquet         : Canonical 5-Fold StratifiedGroupKFold(prompt_id) on train.csv
  - stage1_ext_balanced.parquet : Up to 180,000 domain-matched, leakage-free Stage-1 passages
                                  (10,000 / class across 18 models; match_weight-prioritized)

Strict Leakage Guardrails:
  1. OpenPool v20: drops flag_train_prompt_regen == True AND any boolean column matching
     *train*prompt* / *near_train* / *overlap* == True.
  2. Claude-24k: strictly keeps prompt_type == 'new_prompt' (drops train_prompt_replay).
  3. Exact-text & normalized-text deduplication against official train.csv.
  4. Preserves 100% of typographic punctuation (curly quotes, em-dashes, straight quotes, casing).
"""

import argparse
import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
LABEL2ID = {c: i for i, c in enumerate(LABELS)}


def find_one(root: Path, patterns):
    for pat in patterns:
        hits = sorted(glob.glob(str(root / pat), recursive=True))
        if hits:
            return Path(hits[0])
    return None


def light_clean(t: str) -> str:
    """Only strip outer whitespace and full-passage **...** wrapper; keep ALL punctuation/casing."""
    if not isinstance(t, str):
        return ""
    t = t.strip()
    t = re.sub(r"^\*\*(.*)\*\*$", r"\1", t, flags=re.DOTALL).strip()
    return t


def norm_key(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip()).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/work/ntl/data", help="OSS directory containing uploaded files")
    ap.add_argument("--out_dir", default="/tmp/ntl_data", help="Fast local NVMe output directory")
    ap.add_argument("--max_per_class", type=int, default=10000, help="Balanced Stage-1 cap per class (18*10000=180k)")
    ap.add_argument("--min_words", type=int, default=25)
    ap.add_argument("--max_words", type=int, default=450)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Official train.csv -> Canonical 5-Fold StratifiedGroupKFold(prompt_id)
    tr_path = find_one(data_dir, ["train.csv", "**/train.csv"])
    assert tr_path is not None, f"train.csv not found under {data_dir}"
    train = pd.read_csv(tr_path, dtype={"id": str})
    train["text"] = train["text"].fillna("").astype(str)
    train["label"] = train["model"].map(LABEL2ID).astype(int)
    assert train["label"].notna().all() and len(train) >= 2600

    sgkf = StratifiedGroupKFold(n_splits=5)
    train["fold"] = -1
    for fold, (_, va_idx) in enumerate(
        sgkf.split(train, train["label"].to_numpy(), train["prompt_id"].to_numpy())
    ):
        train.loc[va_idx, "fold"] = fold
    assert (train["fold"] >= 0).all()

    train_folds_nvme = out_dir / "train_folds.parquet"
    train_folds_oss = data_dir / "train_folds.parquet"
    train.to_parquet(train_folds_nvme, index=False)
    train.to_parquet(train_folds_oss, index=False)
    print(f"[Train] {len(train):,} rows, {train['prompt_id'].nunique()} prompts -> {train_folds_nvme}", flush=True)

    train_exact = set(train["text"].str.strip())
    train_norm = set(train["text"].map(norm_key))

    parts = []

    # 2. High-purity Claude-24k (STRICTLY new_prompt only!)
    cl_path = find_one(data_dir, ["claude_generations.parquet", "**/claude_generations.parquet"])
    if cl_path is not None:
        df_cl = pd.read_parquet(cl_path)
        before = len(df_cl)
        if "prompt_type" in df_cl.columns:
            df_cl = df_cl[df_cl["prompt_type"] == "new_prompt"].copy()
        df_cl = df_cl[df_cl["model"].isin(LABEL2ID)][["model", "text"]].copy()
        df_cl["src"] = "claude24k"
        df_cl["priority"] = 2
        df_cl["match_weight"] = 1.0
        parts.append(df_cl)
        print(f"[Ext] Claude-24k: {before:,} -> {len(df_cl):,} (new_prompt only)", flush=True)

    # 3. High-purity All18-13k API responses
    a18_path = find_one(data_dir, ["train_competition_format.csv", "**/train_competition_format.csv"])
    if a18_path is not None:
        df_a18 = pd.read_csv(a18_path, usecols=["model", "text"])
        df_a18 = df_a18[df_a18["model"].isin(LABEL2ID)].copy()
        df_a18["src"] = "all18_13k"
        df_a18["priority"] = 2
        df_a18["match_weight"] = 1.0
        parts.append(df_a18)
        print(f"[Ext] All18-13k: {len(df_a18):,} rows", flush=True)

    # 4. OpenPool v20 (348k route-checked + match_weight + leakage flags)
    op_path = find_one(data_dir, ["ntl_open_pool.parquet", "**/ntl_open_pool.parquet"])
    if op_path is not None:
        import pyarrow.parquet as pq
        schema_cols = pq.read_schema(op_path).names
        print(f"[Ext] OpenPool v20 columns: {schema_cols}", flush=True)
        keep_cols = [c for c in schema_cols if c in ("model", "text", "match_weight") or c.startswith("flag_")]
        df_op = pd.read_parquet(op_path, columns=keep_cols)
        before = len(df_op)
        # Drop any train-prompt leakage flags
        leak_flags = [
            c for c in df_op.columns
            if c.startswith("flag_") and any(k in c.lower() for k in ("train", "near", "overlap", "leak", "regen"))
        ]
        for fc in leak_flags:
            n_drop = int(df_op[fc].fillna(False).astype(bool).sum())
            df_op = df_op[~df_op[fc].fillna(False).astype(bool)].copy()
            print(f"  [Leakage Guard] Dropped {n_drop:,} rows with {fc}=True", flush=True)
        df_op = df_op[df_op["model"].isin(LABEL2ID)].copy()
        if "match_weight" not in df_op.columns:
            df_op["match_weight"] = 1.0
        else:
            mw = np.nan_to_num(df_op["match_weight"].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            df_op["match_weight"] = np.clip(mw, 1e-6, None)
        df_op = df_op[["model", "text", "match_weight"]].copy()
        df_op["src"] = "openpool_v20"
        df_op["priority"] = 1
        parts.append(df_op)
        print(f"[Ext] OpenPool v20 clean: {before:,} -> {len(df_op):,} rows", flush=True)
    else:
        print("[WARNING] ntl_open_pool.parquet not found yet! Only using uploaded small corpora.", flush=True)

    assert parts, "No external datasets found!"
    ext = pd.concat(parts, ignore_index=True)
    ext["text"] = ext["text"].fillna("").astype(str).map(light_clean)
    wc = ext["text"].str.split().str.len()
    ext = ext[wc.between(args.min_words, args.max_words)].copy()

    # Exact + normalized deduplication against train.csv and within external pool
    ext["_nk"] = ext["text"].map(norm_key)
    before_dedup = len(ext)
    ext = ext[(~ext["text"].isin(train_exact)) & (~ext["_nk"].isin(train_norm))].copy()
    ext = ext.sort_values(["priority", "match_weight"], ascending=[False, False])
    ext = ext.drop_duplicates(subset=["_nk"], keep="first").drop(columns=["_nk"]).reset_index(drop=True)
    print(f"[Clean] Deduplicated & length-filtered: {before_dedup:,} -> {len(ext):,} rows", flush=True)

    # Balanced per-class sampling: take ALL priority=2 rows first (up to cap), then fill with match_weight-weighted OpenPool
    rng = np.random.RandomState(args.seed)
    selected = []
    for m, g in ext.groupby("model", sort=True):
        cap = args.max_per_class
        if len(g) <= cap:
            selected.append(g)
            continue
        hi = g[g["priority"] == 2]
        lo = g[g["priority"] == 1]
        if len(hi) >= cap:
            chosen = hi.sample(n=cap, random_state=args.seed)
        else:
            need = cap - len(hi)
            w = lo["match_weight"].to_numpy(dtype=np.float64)
            w = np.clip(np.nan_to_num(w, nan=0.0), 1e-6, None)
            p = w / w.sum()
            idx = rng.choice(len(lo), size=min(need, len(lo)), replace=False, p=p)
            chosen = pd.concat([hi, lo.iloc[idx]], ignore_index=True)
        selected.append(chosen)

    ext_bal = pd.concat(selected, ignore_index=True)
    ext_bal = ext_bal.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    ext_bal["label"] = ext_bal["model"].map(LABEL2ID).astype(int)
    ext_bal["char_len"] = ext_bal["text"].str.len().astype(np.int32)

    out_s1 = out_dir / "stage1_ext_balanced.parquet"
    ext_bal[["model", "label", "text", "src", "char_len"]].to_parquet(out_s1, index=False)

    summary = {
        "train_rows": int(len(train)),
        "stage1_rows": int(len(ext_bal)),
        "max_per_class": int(args.max_per_class),
        "by_source": {k: int(v) for k, v in ext_bal["src"].value_counts().items()},
        "by_model": {k: int(v) for k, v in ext_bal["model"].value_counts().sort_index().items()},
    }
    (out_dir / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (data_dir / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Stage-1 Balanced Corpus Ready ===", flush=True)
    print(f"Total rows: {len(ext_bal):,} -> {out_s1}", flush=True)
    print("By source:", summary["by_source"], flush=True)
    print(ext_bal["model"].value_counts().sort_index().to_string(), flush=True)


if __name__ == "__main__":
    main()
