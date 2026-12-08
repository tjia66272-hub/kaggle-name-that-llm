import math
import os
import re
import time
import warnings
import zlib
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.sparse import hstack, vstack, csr_matrix
from scipy.special import softmax, logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from catboost import CatBoostClassifier

t0 = time.time()

# 1. Resolve competition & external paths robustly (flat or namespaced mount)
for cand in ["/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm"]:
    if os.path.exists(os.path.join(cand, "train.csv")):
        DATA_DIR = cand
        break
else:
    raise FileNotFoundError("name-that-llm data not found")

train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

MODEL_ORDER = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "glm-5.3", "glm-5.3-flash", "qwen3.8-max", "kimi-k3",
]
CLASSES = np.array(MODEL_ORDER)
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
y = train["model"].map(CLS_TO_IDX).values
groups = train["prompt_id"].values
n_train, n_test, n_classes = len(train), len(test), len(CLASSES)

# Load clean leakage-free external corpora
train_text_set = set(train["text"].fillna("").str.strip())
ext_frames = []
for p in [
    Path("/kaggle/input/datasets/kaanefekeles/ntl-claude-api-generations/claude_generations.parquet"),
    Path("/kaggle/input/ntl-claude-api-generations/claude_generations.parquet"),
]:
    if p.is_file():
        df_c = pd.read_parquet(p, columns=["text", "model", "prompt_type"])
        df_c = df_c[(df_c["prompt_type"] == "new_prompt") & (df_c["model"].isin(CLS_TO_IDX))].copy()
        df_c = df_c.groupby("model", group_keys=False).apply(lambda g: g.sample(min(len(g), 2000), random_state=42))
        ext_frames.append(df_c[["text", "model"]])
        break

for p in [
    Path("/kaggle/input/datasets/alisheryusufov/name-that-llm-13k-api-responses-with-provenance/train_competition_format.csv"),
    Path("/kaggle/input/name-that-llm-13k-api-responses-with-provenance/train_competition_format.csv"),
]:
    if p.is_file():
        df_a = pd.read_csv(p, usecols=["text", "model"])
        df_a = df_a[df_a["model"].isin(CLS_TO_IDX)].copy()
        ext_frames.append(df_a[["text", "model"]])
        break

ext_df = pd.concat(ext_frames, ignore_index=True)
ext_df["text"] = ext_df["text"].fillna("").astype(str).str.strip()
ext_df = ext_df[(ext_df["text"].str.len() >= 100) & (~ext_df["text"].isin(train_text_set))].drop_duplicates(subset=["text"]).reset_index(drop=True)
y_ext = ext_df["model"].map(CLS_TO_IDX).values
print(f"Loaded clean external corpus: {len(ext_df):,} rows ({time.time()-t0:.1f}s)", flush=True)

# 2. Fast Forensic Stylometry Engine (core high-gain 105 features)
_ALPHA_RE = re.compile(r"[A-Za-z]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CONTRACTION_RE = re.compile(r"\b[A-Za-z]+(?:['’](?:t|s|re|ve|ll|d|m))\b", re.IGNORECASE)
_HYPHEN_WORD_RE = re.compile(r"[A-Za-z]-[A-Za-z]")
_EM_SPACED_RE = re.compile(r"\s\u2014\s")
_EM_TIGHT_RE = re.compile(r"\S\u2014\S")
DISCOURSE_PATS = {w: re.compile(rf"\b{w}\b", re.IGNORECASE) for w in [
    "however", "rather", "yet", "indeed", "notably", "crucially", "ultimately",
    "essentially", "moreover", "furthermore", "thus", "therefore", "perhaps",
    "simply", "actually", "specifically", "fundamentally", "particularly",
    "because", "while", "though", "although", "whereas", "despite", "often", "merely",
]}
CLAUSE_PATS = {
    "oxford_and": re.compile(r",\s+and\b", re.IGNORECASE),
    "comma_but": re.compile(r",\s+but\b", re.IGNORECASE),
    "comma_which": re.compile(r",\s+which\b", re.IGNORECASE),
    "not_only": re.compile(r"\bnot\s+(?:only|just|merely)\b", re.IGNORECASE),
    "passive_be": re.compile(r"\b(?:is|are|was|were|be|been|being)\s+[a-z]+ed\b", re.IGNORECASE),
    "modal_verbs": re.compile(r"\b(?:can|could|may|might|must|shall|should|will|would)\b", re.IGNORECASE),
    "pron_1pl": re.compile(r"\b(?:we|our|us|ours|ourselves)\b", re.IGNORECASE),
    "pron_it": re.compile(r"\b(?:it|its|itself)\b", re.IGNORECASE),
    "pron_they": re.compile(r"\b(?:they|them|their|theirs)\b", re.IGNORECASE),
}
SUFFIX_PATS = {
    "suf_tion": re.compile(r"\b[a-z]+(?:tion|sion)\b"),
    "suf_ly": re.compile(r"\b[a-z]{3,}ly\b"),
    "suf_ing": re.compile(r"\b[a-z]{3,}ing\b"),
    "suf_ed": re.compile(r"\b[a-z]{3,}ed\b"),
    "suf_ive_ous": re.compile(r"\b[a-z]{3,}(?:ive|ous)\b"),
}


def extract_feat(text):
    t = "" if text is None else str(text).strip()
    nc = len(t); kc = max(nc, 1) / 1000.0
    rw = t.split(); nw = len(rw); kw = max(nw, 1) / 1000.0
    aw = _ALPHA_RE.findall(t); lw = [w.lower() for w in aw]; na = max(len(lw), 1)
    wl = [len(w) for w in aw] if aw else [0]
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(t) if s.strip()] or [t]
    ns = len(sents); swl = [len(s.split()) for s in sents]
    asl = float(np.mean(swl)); ssl = float(np.std(swl)) if ns > 1 else 0.0
    c_em, c_em_sp, c_em_ti = t.count("\u2014"), len(_EM_SPACED_RE.findall(t)), len(_EM_TIGHT_RE.findall(t))
    c_cdq, c_sdq = t.count("\u201c") + t.count("\u201d"), t.count('"')
    c_cap, c_sap = t.count("\u2018") + t.count("\u2019"), t.count("'")
    c_semi, c_col, c_par, c_com, c_per = t.count(";"), t.count(":"), t.count("("), t.count(","), t.count(".")
    wc = Counter(lw); V = len(wc)
    rb = t.encode("utf-8")
    f = [
        nc, nw, ns, math.log1p(nw), float(np.mean(wl)), float(np.std(wl)),
        sum(1 for l in wl if l <= 3) / na, sum(1 for l in wl if l >= 7) / na,
        asl, ssl, ssl / max(asl, 1e-5), swl[0] / max(asl, 1e-5), swl[-1] / max(asl, 1e-5),
        nc / max(nw, 1),
        c_em / kc, c_em_sp / kc, c_em_ti / kc, (c_em_sp / c_em) if c_em > 0 else -1.0,
        t.count("\u2013") / kc, len(_HYPHEN_WORD_RE.findall(t)) / kc,
        c_cdq / kc, c_sdq / kc, c_cap / kc, c_sap / kc,
        float((c_cdq + c_cap) > 0), float((c_sdq + c_sap) > 0), float(c_em_ti > 0), float(c_em_sp > 0),
        c_semi / kc, c_col / kc, c_par / kc, c_com / kc, c_com / max(ns, 1),
        (c_com + c_per + c_semi + c_col + c_em + c_par) / kc,
        sum(1 for c in t if ord(c) > 127) / kc, sum(1 for c in t if c.isdigit()) / kc,
        sum(1 for c in t if c.isupper()) / kc,
        V / na, V / math.sqrt(na), sum(1 for c in wc.values() if c == 1) / na,
        len(zlib.compress(rb, 6)) / max(len(rb), 1),
        len(_CONTRACTION_RE.findall(t)) / kw,
    ]
    for pat in CLAUSE_PATS.values():
        f.append(len(pat.findall(t)) / kw)
    lj = " ".join(lw)
    for pat in SUFFIX_PATS.values():
        f.append(len(pat.findall(lj)) / na)
    for pat in DISCOURSE_PATS.values():
        f.append(len(pat.findall(t)) / kw)
    return f


def extract_matrix(texts):
    return np.asarray([extract_feat(x) for x in texts], dtype=np.float32)


print("Extracting forensic stylometry features...", flush=True)
Xs_tr = extract_matrix(train["text"].fillna(""))
Xs_te = extract_matrix(test["text"].fillna(""))

# 3. Competition-domain 5-fold base ensemble (strong cross-family probabilities)
sgkf = StratifiedGroupKFold(n_splits=5)
folds = np.zeros(n_train, dtype=int)
for f, (_, vi) in enumerate(sgkf.split(train, y, groups)):
    folds[vi] = f

vec_comp = FeatureUnion([
    ("word_raw", TfidfVectorizer(ngram_range=(1, 3), lowercase=False, sublinear_tf=True, min_df=2, max_features=70000,
                                 token_pattern=r"(?u)\b\w+\b|[\u2014\u2013\-;:,.'\"\u201c\u201d\u2018\u2019()!?\u2026]")),
    ("char_raw", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=100000)),
])
Xsp_all = vec_comp.fit_transform(train["text"].fillna("").tolist() + test["text"].fillna("").tolist())
Xsp_tr, Xsp_te = Xsp_all[:n_train], Xsp_all[n_train:]

oof_lr = np.zeros((n_train, n_classes), dtype=np.float32)
oof_cat = np.zeros((n_train, n_classes), dtype=np.float32)
oof_lgb = np.zeros((n_train, n_classes), dtype=np.float32)
te_lr = np.zeros((n_test, n_classes), dtype=np.float32)
te_cat = np.zeros((n_test, n_classes), dtype=np.float32)
te_lgb = np.zeros((n_test, n_classes), dtype=np.float32)

for fold in range(5):
    ti, vi = np.where(folds != fold)[0], np.where(folds == fold)[0]
    sc = StandardScaler()
    s_ti = sc.fit_transform(Xs_tr[ti]) * 0.12
    s_vi = sc.transform(Xs_tr[vi]) * 0.12
    s_te = sc.transform(Xs_te) * 0.12

    clf = LogisticRegression(C=4.0, max_iter=1000, class_weight="balanced")
    clf.fit(hstack([Xsp_tr[ti], csr_matrix(s_ti)]).tocsr(), y[ti])
    oof_lr[vi] = clf.predict_proba(hstack([Xsp_tr[vi], csr_matrix(s_vi)]).tocsr())
    te_lr += clf.predict_proba(hstack([Xsp_te, csr_matrix(s_te)]).tocsr()) / 5.0

    m_cat = CatBoostClassifier(loss_function="MultiClass", iterations=800, learning_rate=0.05, depth=5, l2_leaf_reg=5.0, random_seed=42 + fold, early_stopping_rounds=50, verbose=0, thread_count=-1)
    m_cat.fit(Xs_tr[ti], y[ti], eval_set=(Xs_tr[vi], y[vi]))
    oof_cat[vi] = m_cat.predict_proba(Xs_tr[vi])
    te_cat += m_cat.predict_proba(Xs_te) / 5.0

    m_lgb = lgb.LGBMClassifier(objective="multiclass", num_class=n_classes, n_estimators=800, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=2.0, random_state=42 + fold, n_jobs=-1, verbose=-1)
    m_lgb.fit(Xs_tr[ti], y[ti], eval_set=[(Xs_tr[vi], y[vi])], callbacks=[lgb.early_stopping(50, verbose=False)])
    oof_lgb[vi] = m_lgb.predict_proba(Xs_tr[vi])
    te_lgb += m_lgb.predict_proba(Xs_te) / 5.0

oof_comp = softmax(0.55 * np.log(np.clip(oof_lr, 1e-6, 1)) + 0.25 * np.log(np.clip(oof_cat, 1e-6, 1)) + 0.20 * np.log(np.clip(oof_lgb, 1e-6, 1)), axis=1)
te_comp = softmax(0.55 * np.log(np.clip(te_lr, 1e-6, 1)) + 0.25 * np.log(np.clip(te_cat, 1e-6, 1)) + 0.20 * np.log(np.clip(te_lgb, 1e-6, 1)), axis=1)
print(f"Comp-domain Base CV: {balanced_accuracy_score(y, oof_comp.argmax(1)):.5f} ({time.time()-t0:.1f}s)", flush=True)

# 4. External-Corpus Exact Class-Mass Balanced Model + Mass-Preserving Intra-Family Sibling Refinement
vec_ext = FeatureUnion([
    ("word_raw", TfidfVectorizer(ngram_range=(1, 2), lowercase=False, sublinear_tf=True, min_df=5, max_features=45000,
                                 token_pattern=r"(?u)\b\w+\b|[\u2014\u2013\-;:,.'\"\u201c\u201d\u2018\u2019()!?\u2026]")),
    ("char_wb", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), lowercase=False, sublinear_tf=True, min_df=8, max_features=55000)),
])
X_ext_all = vec_ext.fit_transform(train["text"].fillna("").tolist() + ext_df["text"].tolist() + test["text"].fillna("").tolist())
Xe_tr = X_ext_all[:n_train]
Xe_ext = X_ext_all[n_train:n_train + len(ext_df)]
Xe_te = X_ext_all[n_train + len(ext_df):]


def exact_weights(yc, ye, ratio=0.60):
    wc = np.zeros(len(yc), dtype=np.float64)
    we = np.zeros(len(ye), dtype=np.float64)
    for cls in range(n_classes):
        mc, me = (yc == cls), (ye == cls)
        nc, ne = int(mc.sum()), int(me.sum())
        if nc > 0 and ne > 0:
            wc[mc] = (1.0 - ratio) / nc
            we[me] = ratio / ne
        elif nc > 0:
            wc[mc] = 1.0 / nc
    w = np.concatenate([wc, we])
    return w * (len(w) / max(w.sum(), 1e-12))


oof_ext_m = np.zeros((n_train, n_classes), dtype=np.float32)
te_ext_m = np.zeros((n_test, n_classes), dtype=np.float32)
for fold in range(5):
    ti, vi = np.where(folds != fold)[0], np.where(folds == fold)[0]
    sw = exact_weights(y[ti], y_ext, ratio=0.60)
    clf_e = SGDClassifier(loss="log_loss", penalty="l2", alpha=1.5e-5, max_iter=40, tol=1e-3, average=True, random_state=42 + fold, n_jobs=-1)
    clf_e.fit(vstack([Xe_tr[ti], Xe_ext]).tocsr(), np.concatenate([y[ti], y_ext]), sample_weight=sw)
    oof_ext_m[vi] = clf_e.predict_proba(Xe_tr[vi])
    te_ext_m += clf_e.predict_proba(Xe_te) / 5.0

# Mass-Preserving Intra-Family Sibling Refinement (preserves comp cross-family mass!)
families = [[i for i, c in enumerate(MODEL_ORDER) if c.startswith(p)] for p in ("gpt-", "claude-", "gemini-", "glm-")]


def mass_preserving_fuse(p_base, p_sib, alpha=0.45):
    z = np.log(np.clip(p_base, 1e-7, 1.0))
    z_out = z.copy()
    for cols in families:
        p = softmax(z[:, cols], axis=1)
        q = p_sib[:, cols] / np.clip(p_sib[:, cols].sum(1, keepdims=True), 1e-12, None)
        mixed = (1.0 - alpha) * p + alpha * q
        z_out[:, cols] = logsumexp(z[:, cols], axis=1, keepdims=True) + np.log(np.clip(mixed, 1e-12, 1.0))
    return z_out


z_oof = mass_preserving_fuse(oof_comp, oof_ext_m, alpha=0.45)
z_te = mass_preserving_fuse(te_comp, te_ext_m, alpha=0.45)

# Apply canonical zero-violation typographic invariants
no_curly = np.array([c.startswith("claude-") or c.startswith("glm-") for c in CLASSES])
spaced_ok = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
no_spaced = np.array([c not in spaced_ok for c in CLASSES])
for i, txt in enumerate(test["text"].fillna("").astype(str)):
    if any(ch in txt for ch in ("\u2018", "\u2019", "\u201c", "\u201d")):
        z_te[i, no_curly] -= 3.5
    if _EM_SPACED_RE.search(txt):
        z_te[i, no_spaced] -= 2.5

print(f"V3 Mass-Preserving External-22.7k CV: {balanced_accuracy_score(y, z_oof.argmax(1)):.5f} ({time.time()-t0:.1f}s)", flush=True)

sub = pd.DataFrame({"id": test["id"].astype(str), "model": CLASSES[z_te.argmax(1)]})
assert len(sub) == n_test and sub["model"].isin(CLASSES).all() and not sub.isna().any().any()
sub.to_parquet("submission.parquet", index=False)
print("Saved submission.parquet:", sub.shape)
print(sub.head())
