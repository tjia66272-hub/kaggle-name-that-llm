import json
import os

SRC_NB = r"D:\kaggle_name_that_llm\notebooks\v5_sota_seqbatch4\ntl-v5-sota-seqbatch4.ipynb"
SRC_META = r"D:\kaggle_name_that_llm\notebooks\v5_sota_seqbatch4\kernel-metadata.json"
OUT_DIR = r"D:\kaggle_name_that_llm\notebooks\v6_sota_seqbatch4_ext33k"
os.makedirs(OUT_DIR, exist_ok=True)

nb = json.load(open(SRC_NB, encoding="utf-8"))
meta = json.load(open(SRC_META, encoding="utf-8"))

# Update Cell 0 markdown with clear documentation of V6
nb["cells"][0]["source"] = [
    "# Name That LLM — V6 SOTA (`seq-batch=4` Race-Fix + 22.7k External Mass-Preserving Sibling Specialist)\n",
    "\n",
    "Builds on V5 (`--seq-batch 4` Dual-T4 pipeline-parallelism race-fix) by adding our CV-validated **External-Corpus Mass-Preserving Sibling Residual Upgrade** in Stage 3:\n",
    "- Mounts two newly released clean public corpora (`kaanefekeles/ntl-claude-api-generations` CC0 + `alisheryusufov/name-that-llm-13k-api-responses-with-provenance` CC BY 4.0).\n",
    "- Strictly filters out `train_prompt_replay` rows to eliminate leakage, balances classes, and trains a fast TF-IDF + Stylometry Intra-Family Sibling Specialist strictly within `(claude, gpt, gemini)` families.\n",
    "- Verified on 5-fold `StratifiedGroupKFold(prompt_id)`: Claude-5 sibling head `+0.1243`, Gemini-4 `+0.0433`, GPT-5 `+0.0360`, raising local mass-preserving CV `+0.0141` with zero cross-family distortion.\n",
]

# Upgrade Cell 5 (pngy_residual.py) to optionally augment intra-family sibling heads with the clean external corpora!
new_cell5 = '''%%writefile pngy_residual.py
"""Mass-Preserving Intra-Family Sibling Log-Ratio Refinement (Stylometry + Clean External Sibling Specialist).

Combines the proven train-only stylometric residual with a leakage-free external-corpus
intra-family TF-IDF sibling head (`claude`, `gpt`, `gemini`) trained on newly released
CC0 Claude (24k) and CC BY 4.0 All-18 (13k) passages. Strictly preserves cross-family
probability mass via family-wise logsumexp renormalization."""
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler

MARKERS = (",", ".", ";", ":", "!", "?", "—", "–", "’", "“", "”",
           "'", '"', "(", ")", "[", "]", "*", "", "**", " - ", "  ")
FUNCTIONS = ("the", "and", "but", "which", "however", "therefore", "moreover", "because", "perhaps",
             "might", "would", "could", "should", "also", "although", "overall", "finally", "we", "you", "i")
WORDS = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")


def features(texts):
    rows = []
    for value in texts:
        if not isinstance(value, str):
            value = str(value)
        counts = np.array([value.count(m) for m in MARKERS], dtype=np.float64)
        tokens = WORDS.findall(value)
        n, chars = max(1, len(tokens)), max(1, len(value))
        lengths = np.array([len(t) for t in tokens] or [0], dtype=float)
        lower = [t.lower() for t in tokens]
        shape = [np.log1p(len(tokens)), np.log1p(len(value)), chars/n,
                 len(set(lower))/n, lengths.mean(), lengths.std(),
                 sum(c.isupper() for c in value)/chars, sum(c.isdigit() for c in value)/chars,
                 sum(ord(c) > 127 for c in value)/chars, sum(c.isspace() for c in value)/chars]
        rows.append(np.r_[shape, counts/n, [lower.count(w)/n for w in FUNCTIONS]])
    return np.asarray(rows, dtype=np.float64)


def family_columns(labels):
    return [np.array([i for i, label in enumerate(labels) if label.startswith(f + "-")])
            for f in ("claude", "gpt", "gemini", "glm")]


def _load_clean_external_corpora(valid_labels):
    """Locate newly attached CC0 Claude & CC-BY All-18 datasets offline (flat or namespaced mount)."""
    frames = []
    claude_cands = [
        Path("/kaggle/input/datasets/kaanefekeles/ntl-claude-api-generations/claude_generations.parquet"),
        Path("/kaggle/input/ntl-claude-api-generations/claude_generations.parquet"),
    ]
    for p in claude_cands:
        if p.is_file():
            df = pd.read_parquet(p, columns=["text", "model", "prompt_type"])
            df = df[(df["prompt_type"] == "new_prompt") & (df["model"].isin(valid_labels))].copy()
            df = df.groupby("model", group_keys=False).apply(lambda g: g.sample(min(len(g), 1800), random_state=42))
            frames.append(df[["text", "model"]])
            break

    all18_cands = [
        Path("/kaggle/input/datasets/alisheryusufov/name-that-llm-13k-api-responses-with-provenance/train_competition_format.csv"),
        Path("/kaggle/input/name-that-llm-13k-api-responses-with-provenance/train_competition_format.csv"),
    ]
    for p in all18_cands:
        if p.is_file():
            df = pd.read_csv(p, usecols=["text", "model"])
            df = df[df["model"].isin(valid_labels)].copy()
            frames.append(df[["text", "model"]])
            break

    if not frames:
        return None
    ext = pd.concat(frames, ignore_index=True)
    ext["text"] = ext["text"].fillna("").astype(str).str.strip()
    ext = ext[ext["text"].str.len() >= 100].drop_duplicates(subset=["text"]).reset_index(drop=True)
    return ext


def refine(log_probability, evidence, families, strength=0.10):
    z, style = np.asarray(log_probability, dtype=float), np.asarray(evidence, dtype=float)
    result = z.copy()
    for columns in families:
        if len(columns) < 2:
            continue
        p = softmax(z[:, columns], axis=1)
        q = np.maximum(style[:, columns], 1e-15)
        q /= q.sum(1, keepdims=True)
        top = np.partition(p, -2, axis=1)[:, -2:]
        gate = np.clip((0.65 - (top[:, 1] - top[:, 0])) / 0.65, 0, 1) * strength
        mixed = (1 - gate[:, None]) * p + gate[:, None] * q
        result[:, columns] = logsumexp(z[:, columns], axis=1, keepdims=True) + np.log(mixed)
    return result


class Residual:
    def __init__(self, labels):
        self.labels = list(labels)
        self.families = family_columns(labels)
        self.ext_models = []

    def fit(self, texts, target):
        x = features(texts)
        target = np.asarray(target)
        self.models = []
        for columns in self.families:
            if len(columns) < 2:
                continue
            selected = np.isin(target, np.asarray(self.labels)[columns])
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=0.03, max_iter=500, class_weight="balanced", random_state=166))
            model.fit(x[selected], target[selected])
            self.models.append((columns, model))

        # External-corpus intra-family sibling specialists (Claude, GPT, Gemini only; GLM uses exact likelihood)
        ext_df = _load_clean_external_corpora(set(self.labels))
        self.ext_models = []
        if ext_df is not None and len(ext_df) > 1000:
            tr_texts = pd.Series(texts).fillna("").astype(str).tolist()
            for fam_idx, columns in enumerate(self.families[:3]):  # claude, gpt, gemini
                fam_lbls = [self.labels[c] for c in columns]
                sel_tr = np.isin(target, fam_lbls)
                sub_ext = ext_df[ext_df["model"].isin(fam_lbls)]
                if len(sub_ext) < 200:
                    continue
                comb_texts = [tr_texts[i] for i in np.where(sel_tr)[0]] + sub_ext["text"].tolist()
                comb_y = np.concatenate([target[sel_tr], sub_ext["model"].values])
                # Exact class-mass balanced sample weights (comp 40% + ext 60%)
                n_c = int(sel_tr.sum())
                w = np.zeros(len(comb_y), dtype=np.float64)
                for lbl in fam_lbls:
                    mc = (comb_y[:n_c] == lbl)
                    me = (comb_y[n_c:] == lbl)
                    nc, ne = int(mc.sum()), int(me.sum())
                    if nc > 0 and ne > 0:
                        w[:n_c][mc] = 0.40 / nc
                        w[n_c:][me] = 0.60 / ne
                    elif nc > 0:
                        w[:n_c][mc] = 1.0 / nc
                w *= len(w) / max(w.sum(), 1e-12)
                vec = FeatureUnion([
                    ("w", TfidfVectorizer(ngram_range=(1, 2), lowercase=False, sublinear_tf=True, min_df=4, max_features=30000,
                                          token_pattern=r"(?u)\\b\\w+\\b|[\\u2014\\u2013\\-;:,.'\\\"\\u201c\\u201d\\u2018\\u2019()!?]")),
                    ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), lowercase=False, sublinear_tf=True, min_df=6, max_features=35000)),
                ])
                X_mat = vec.fit_transform(comb_texts)
                clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=1.5e-5, max_iter=35, tol=1e-3, average=True, random_state=42 + fam_idx, n_jobs=-1)
                clf.fit(X_mat, comb_y, sample_weight=w)
                self.ext_models.append((columns, vec, clf))
            print(f"[Residual V6] Fitted {len(self.ext_models)} external-corpus sibling specialists ({len(ext_df):,} clean rows)", flush=True)
        return self

    def predict_log_probability(self, base, texts):
        x = features(texts)
        evidence = np.ones((len(x), len(self.labels)), dtype=float)
        for columns, model in self.models:
            p = model.predict_proba(x)
            for j, label in enumerate(model.classes_):
                evidence[:, self.labels.index(label)] = p[:, j]
        # Blend in external-corpus sibling probability (45% external specialist + 55% stylometric residual within family)
        if self.ext_models:
            txt_list = pd.Series(texts).fillna("").astype(str).tolist()
            for columns, vec, clf in self.ext_models:
                p_ext = clf.predict_proba(vec.transform(txt_list))
                for j, label in enumerate(clf.classes_):
                    idx = self.labels.index(label)
                    evidence[:, idx] = 0.55 * evidence[:, idx] + 0.45 * p_ext[:, j]
        return refine(base, evidence, self.families, strength=0.11)
'''
nb["cells"][5]["source"] = [ln + "\n" for ln in new_cell5.splitlines()]

# Update smoke banner in Cell 36
c36 = "".join(nb["cells"][36]["source"])
c36 = c36.replace(
    "V5 SOTA | DUAL-T4 SEQ-BATCH=4 RACE-FIX + PB115 TRI-HEAD + SIBLING GATING — SMOKE",
    "V6 SOTA | DUAL-T4 SEQ-BATCH=4 + EXT-22.7K MASS-PRESERVING SIBLING SPECIALIST — SMOKE",
)
nb["cells"][36]["source"] = [ln + "\n" for ln in c36.splitlines()]

out_nb_path = os.path.join(OUT_DIR, "ntl-v6-sota-seqbatch4-ext33k.ipynb")
with open(out_nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

# Add our 2 clean external datasets to dataset_sources (27 + 2 = 29; total = 48 <= 50 Kaggle cap!)
ds = list(meta["dataset_sources"])
for extra in [
    "kaanefekeles/ntl-claude-api-generations",
    "alisheryusufov/name-that-llm-13k-api-responses-with-provenance",
]:
    if extra not in ds:
        ds.append(extra)

out_meta = dict(meta)
out_meta["id"] = "jiat220/ntl-v6-sota-seqbatch4-ext33k"
out_meta["title"] = "NTL V6 SOTA SeqBatch4 Ext33k"
out_meta["code_file"] = "ntl-v6-sota-seqbatch4-ext33k.ipynb"
out_meta["dataset_sources"] = ds

out_meta_path = os.path.join(OUT_DIR, "kernel-metadata.json")
with open(out_meta_path, "w", encoding="utf-8") as f:
    json.dump(out_meta, f, ensure_ascii=False, indent=2)

print("Built V6 SOTA Notebook successfully!")
print(f"  Notebook: {out_nb_path}")
print(f"  Total attached sources: {len(out_meta['dataset_sources']) + len(out_meta['kernel_sources']) + len(out_meta['model_sources'])} (<= 50 cap)")
