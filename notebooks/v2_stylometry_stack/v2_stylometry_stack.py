import math
import os
import re
import time
import warnings
import zlib
from collections import Counter

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from scipy.special import softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

t0 = time.time()

# ----------------------------------------------------------------------
# 1. Resolve competition data path
# ----------------------------------------------------------------------
for cand in [
    "/kaggle/input/competitions/name-that-llm",
    "/kaggle/input/name-that-llm",
]:
    if os.path.exists(os.path.join(cand, "train.csv")):
        DATA_DIR = cand
        break
else:
    raise FileNotFoundError("Could not locate name-that-llm data")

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

# ----------------------------------------------------------------------
# 2. 143-Feature Forensic Stylometry & Typographic Invariant Engine
# ----------------------------------------------------------------------
_ALPHA_RE = re.compile(r"[A-Za-z]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CONTRACTION_RE = re.compile(r"\b[A-Za-z]+(?:['’](?:t|s|re|ve|ll|d|m))\b", re.IGNORECASE)
_HYPHEN_WORD_RE = re.compile(r"[A-Za-z]-[A-Za-z]")
_EM_SPACED_RE = re.compile(r"\s\u2014\s")
_EM_TIGHT_RE = re.compile(r"\S\u2014\S")

DISCOURSE_MARKERS = [
    "however", "rather", "yet", "indeed", "notably", "crucially",
    "ultimately", "essentially", "moreover", "furthermore", "thus", "therefore",
    "perhaps", "simply", "actually", "specifically", "fundamentally", "particularly",
    "meanwhile", "because", "while", "though", "although", "whereas",
    "despite", "beyond", "within", "across", "often", "merely",
    "precisely", "effectively", "instead", "still", "whether", "neither",
]
_DISCOURSE_PATS = {w: re.compile(rf"\b{w}\b", re.IGNORECASE) for w in DISCOURSE_MARKERS}

PRONOUN_GROUPS = {
    "pron_1pl": re.compile(r"\b(?:we|our|us|ours|ourselves)\b", re.IGNORECASE),
    "pron_1sg": re.compile(r"\b(?:i|me|my|mine|myself)\b", re.IGNORECASE),
    "pron_2": re.compile(r"\b(?:you|your|yours|yourself|yourselves)\b", re.IGNORECASE),
    "pron_it": re.compile(r"\b(?:it|its|itself)\b", re.IGNORECASE),
    "pron_they": re.compile(r"\b(?:they|them|their|theirs|themselves)\b", re.IGNORECASE),
    "pron_one": re.compile(r"\b(?:one|one's|one’s)\b", re.IGNORECASE),
}

CLAUSE_PATS = {
    "oxford_and": re.compile(r",\s+and\b", re.IGNORECASE),
    "comma_but": re.compile(r",\s+but\b", re.IGNORECASE),
    "comma_which": re.compile(r",\s+which\b", re.IGNORECASE),
    "comma_while": re.compile(r",\s+while\b", re.IGNORECASE),
    "comma_or": re.compile(r",\s+or\b", re.IGNORECASE),
    "not_only": re.compile(r"\bnot\s+(?:only|just|merely)\b", re.IGNORECASE),
    "that_is": re.compile(r"\bthat\s+is\b", re.IGNORECASE),
    "in_other_words": re.compile(r"\bin\s+other\s+words\b", re.IGNORECASE),
    "as_a_result": re.compile(r"\bas\s+a\s+result\b", re.IGNORECASE),
    "for_example": re.compile(r"\b(?:for\s+example|for\s+instance)\b", re.IGNORECASE),
    "passive_be": re.compile(r"\b(?:is|are|was|were|be|been|being)\s+[a-z]+ed\b", re.IGNORECASE),
    "modal_verbs": re.compile(r"\b(?:can|could|may|might|must|shall|should|will|would)\b", re.IGNORECASE),
    "hedge_words": re.compile(r"\b(?:seem|seems|appear|appears|likely|often|tend|tends|generally|typically|largely|roughly|approximately)\b", re.IGNORECASE),
}

SENT_START_WORDS = ["the", "in", "this", "it", "when", "while", "yet", "however", "by", "a", "for", "as"]
SUFFIX_PATS = {
    "suf_tion": re.compile(r"\b[a-z]+(?:tion|sion)\b"),
    "suf_ment": re.compile(r"\b[a-z]+ment\b"),
    "suf_ity": re.compile(r"\b[a-z]+(?:ity|ty)\b"),
    "suf_ness": re.compile(r"\b[a-z]+ness\b"),
    "suf_ly": re.compile(r"\b[a-z]{3,}ly\b"),
    "suf_ing": re.compile(r"\b[a-z]{3,}ing\b"),
    "suf_ed": re.compile(r"\b[a-z]{3,}ed\b"),
    "suf_ive_ous": re.compile(r"\b[a-z]{3,}(?:ive|ous)\b"),
}


def _shannon_entropy(items):
    n = len(items)
    if n == 0:
        return 0.0
    counts = Counter(items)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _mattr(tokens, window=30):
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(tokens)) / n
    return float(np.mean([len(set(tokens[i:i + window])) / window for i in range(n - window + 1)]))


def extract_single_text_features(text):
    t_strip = "" if text is None else str(text).strip()
    n_chars = len(t_strip)
    k_char = max(n_chars, 1) / 1000.0
    raw_words = t_strip.split()
    n_words = len(raw_words)
    k_word = max(n_words, 1) / 1000.0
    alpha_words = _ALPHA_RE.findall(t_strip)
    lower_words = [w.lower() for w in alpha_words]
    n_alpha = max(len(lower_words), 1)
    word_lens = [len(w) for w in alpha_words] if alpha_words else [0]

    sents = [s.strip() for s in _SENT_SPLIT_RE.split(t_strip) if s.strip()] or [t_strip]
    n_sents = len(sents)
    sent_word_lens = [len(s.split()) for s in sents]
    avg_sent_len = float(np.mean(sent_word_lens))
    std_sent_len = float(np.std(sent_word_lens)) if n_sents > 1 else 0.0

    f = {
        "n_chars": float(n_chars), "n_words": float(n_words), "n_sents": float(n_sents),
        "log_n_words": math.log1p(n_words), "avg_word_len": float(np.mean(word_lens)),
        "std_word_len": float(np.std(word_lens)), "max_word_len": float(max(word_lens)),
        "pct_word_le3": sum(1 for l in word_lens if l <= 3) / n_alpha,
        "pct_word_ge7": sum(1 for l in word_lens if l >= 7) / n_alpha,
        "pct_word_ge10": sum(1 for l in word_lens if l >= 10) / n_alpha,
        "avg_sent_len": avg_sent_len, "std_sent_len": std_sent_len,
        "min_sent_len": float(min(sent_word_lens)), "max_sent_len": float(max(sent_word_lens)),
        "sent_len_cv": std_sent_len / max(avg_sent_len, 1e-5),
        "sent_len_range": float(max(sent_word_lens) - min(sent_word_lens)),
        "first_sent_len_ratio": sent_word_lens[0] / max(avg_sent_len, 1e-5),
        "last_sent_len_ratio": sent_word_lens[-1] / max(avg_sent_len, 1e-5),
        "chars_per_word": n_chars / max(n_words, 1),
    }

    c_em = t_strip.count("\u2014")
    c_em_sp = len(_EM_SPACED_RE.findall(t_strip))
    c_em_ti = len(_EM_TIGHT_RE.findall(t_strip))
    c_en = t_strip.count("\u2013")
    c_dh = t_strip.count("--")
    c_hy = len(_HYPHEN_WORD_RE.findall(t_strip))
    c_cdq = t_strip.count("\u201c") + t_strip.count("\u201d")
    c_sdq = t_strip.count('"')
    c_cap = t_strip.count("\u2018") + t_strip.count("\u2019")
    c_sap = t_strip.count("'")
    c_uell = t_strip.count("\u2026")
    c_aell = t_strip.count("...")
    c_semi, c_col, c_par, c_brk = t_strip.count(";"), t_strip.count(":"), t_strip.count("("), t_strip.count("[")
    c_exc, c_qst, c_com, c_per = t_strip.count("!"), t_strip.count("?"), t_strip.count(","), t_strip.count(".")
    c_non_ascii = sum(1 for ch in t_strip if ord(ch) > 127)
    c_digits = sum(1 for ch in t_strip if ch.isdigit())
    c_upper = sum(1 for ch in t_strip if ch.isupper())

    f.update({
        "em_dash_rate": c_em / k_char, "em_dash_spaced_rate": c_em_sp / k_char,
        "em_dash_tight_rate": c_em_ti / k_char,
        "em_dash_spaced_share": c_em_sp / max(c_em, 1) if c_em > 0 else -1.0,
        "en_dash_rate": c_en / k_char, "double_hyphen_rate": c_dh / k_char,
        "hyphen_word_rate": c_hy / k_char, "curly_dquote_rate": c_cdq / k_char,
        "straight_dquote_rate": c_sdq / k_char,
        "curly_dquote_share": c_cdq / max(c_cdq + c_sdq, 1) if (c_cdq + c_sdq) > 0 else -1.0,
        "curly_apos_rate": c_cap / k_char, "straight_apos_rate": c_sap / k_char,
        "curly_apos_share": c_cap / max(c_cap + c_sap, 1) if (c_cap + c_sap) > 0 else -1.0,
        "has_any_curly": float((c_cdq + c_cap) > 0),
        "has_any_straight_q": float((c_sdq + c_sap) > 0),
        "has_tight_emdash": float(c_em_ti > 0), "has_spaced_emdash": float(c_em_sp > 0),
        "ellipsis_unicode_rate": c_uell / k_char, "ellipsis_ascii_rate": c_aell / k_char,
        "semicolon_rate": c_semi / k_char, "colon_rate": c_col / k_char,
        "parens_rate": c_par / k_char, "bracket_rate": c_brk / k_char,
        "exclam_rate": c_exc / k_char, "question_rate": c_qst / k_char,
        "comma_rate": c_com / k_char, "comma_per_sent": c_com / max(n_sents, 1),
        "punct_total_rate": (c_com + c_per + c_semi + c_col + c_em + c_par + c_qst + c_exc) / k_char,
        "non_ascii_rate": c_non_ascii / k_char, "digit_rate": c_digits / k_char,
        "upper_rate": c_upper / k_char, "newline_count": float(t_strip.count("\n")),
        "allcaps_rate": sum(1 for w in alpha_words if len(w) >= 2 and w.isupper()) / n_alpha,
    })

    mid_caps = sum(sum(1 for w in _ALPHA_RE.findall(s)[1:] if w[0].isupper()) for s in sents if len(_ALPHA_RE.findall(s)) > 1)
    f["mid_sent_cap_rate"] = mid_caps / n_alpha

    wc = Counter(lower_words)
    V = len(wc)
    m2 = sum((freq ** 2) * count for freq, count in Counter(wc.values()).items())
    raw_bytes = t_strip.encode("utf-8")
    bigrams = list(zip(lower_words[:-1], lower_words[1:]))
    L100 = (sum(word_lens) / n_alpha) * 100.0
    S100 = (n_sents / max(n_words, 1)) * 100.0
    f.update({
        "ttr": V / n_alpha, "root_ttr": V / math.sqrt(n_alpha),
        "log_ttr": math.log(max(V, 1)) / max(math.log(max(n_alpha, 2)), 1e-5),
        "mattr_30": _mattr(lower_words, 30),
        "hapax_ratio": sum(1 for c in wc.values() if c == 1) / n_alpha,
        "dis_ratio": sum(1 for c in wc.values() if c == 2) / n_alpha,
        "yules_k": 1e4 * (m2 - n_alpha) / max(n_alpha ** 2, 1),
        "char_entropy": _shannon_entropy(t_strip),
        "word_entropy": _shannon_entropy(lower_words),
        "zlib_ratio": len(zlib.compress(raw_bytes, level=6)) / max(len(raw_bytes), 1),
        "bigram_unique_ratio": len(set(bigrams)) / max(len(bigrams), 1),
        "coleman_liau": 0.0588 * L100 - 0.296 * S100 - 15.8,
        "ari": 4.71 * (sum(word_lens) / n_alpha) + 0.5 * avg_sent_len - 21.43,
        "contraction_rate": len(_CONTRACTION_RE.findall(t_strip)) / k_word,
    })

    for name, pat in PRONOUN_GROUPS.items():
        f[name] = len(pat.findall(t_strip)) / k_word
    for name, pat in CLAUSE_PATS.items():
        f[name] = len(pat.findall(t_strip)) / k_word
    lower_joined = " ".join(lower_words)
    for name, pat in SUFFIX_PATS.items():
        f[name] = len(pat.findall(lower_joined)) / n_alpha
    starts = [_ALPHA_RE.findall(s)[0].lower() for s in sents if _ALPHA_RE.findall(s)]
    n_st = max(len(starts), 1)
    for sw in SENT_START_WORDS:
        f[f"start_{sw}"] = sum(1 for x in starts if x == sw) / n_st
    f["start_unique_ratio"] = len(set(starts)) / n_st
    for w, pat in _DISCOURSE_PATS.items():
        f[f"kw_{w}"] = len(pat.findall(t_strip)) / k_word
    return f


def extract_stylometry_matrix(texts):
    return pd.DataFrame([extract_single_text_features(t) for t in texts]).astype(np.float32).values


def build_vectorizer():
    return FeatureUnion([
        ("word_raw", TfidfVectorizer(
            ngram_range=(1, 3), lowercase=False, sublinear_tf=True, min_df=2,
            max_features=80000,
            token_pattern=r"(?u)\b\w+\b|[\u2014\u2013\-;:,.'\"\u201c\u201d\u2018\u2019()!?\u2026]",
        )),
        ("word_lower", TfidfVectorizer(
            ngram_range=(1, 2), lowercase=True, sublinear_tf=True, min_df=2,
            max_features=50000,
        )),
        ("char_raw", TfidfVectorizer(
            analyzer="char", ngram_range=(2, 6), lowercase=False, sublinear_tf=True,
            min_df=3, max_features=120000,
        )),
        ("char_wb", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), lowercase=False, sublinear_tf=True,
            min_df=3, max_features=80000,
        )),
    ])


print(f"Extracting 143 stylometric features for train ({n_train}) & test ({n_test})...", flush=True)
X_style_tr = extract_stylometry_matrix(train["text"].fillna(""))
X_style_te = extract_stylometry_matrix(test["text"].fillna(""))

sgkf = StratifiedGroupKFold(n_splits=5)
folds = np.zeros(n_train, dtype=int)
for fold, (_, va_idx) in enumerate(sgkf.split(train, y, groups)):
    folds[va_idx] = fold

model_names = ["v1_lr", "v1_svc", "v1_sgd", "v2_sp_lr", "v2_sp_svc", "lgb", "xgb", "cat"]
oofs = {m: np.zeros((n_train, n_classes), dtype=np.float32) for m in model_names}
tests = {m: np.zeros((n_test, n_classes), dtype=np.float32) for m in model_names}

for fold in range(5):
    tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]
    vec = build_vectorizer()
    X_tr_sp = vec.fit_transform(train["text"].iloc[tr_idx].fillna(""))
    X_va_sp = vec.transform(train["text"].iloc[va_idx].fillna(""))
    X_te_sp = vec.transform(test["text"].fillna(""))

    # Sparse linear models
    clf_lr = LogisticRegression(C=5.0, max_iter=1500, class_weight="balanced")
    clf_lr.fit(X_tr_sp, y[tr_idx])
    oofs["v1_lr"][va_idx] = clf_lr.predict_proba(X_va_sp)
    tests["v1_lr"] += clf_lr.predict_proba(X_te_sp) / 5.0

    cal_svc = CalibratedClassifierCV(LinearSVC(C=0.6, class_weight="balanced", random_state=42), cv=3, method="sigmoid")
    cal_svc.fit(X_tr_sp, y[tr_idx])
    oofs["v1_svc"][va_idx] = cal_svc.predict_proba(X_va_sp)
    tests["v1_svc"] += cal_svc.predict_proba(X_te_sp) / 5.0

    clf_sgd = SGDClassifier(loss="log_loss", penalty="elasticnet", l1_ratio=0.05, alpha=5e-5, max_iter=1000, class_weight="balanced", random_state=42 + fold)
    clf_sgd.fit(X_tr_sp, y[tr_idx])
    oofs["v1_sgd"][va_idx] = clf_sgd.predict_proba(X_va_sp)
    tests["v1_sgd"] += clf_sgd.predict_proba(X_te_sp) / 5.0

    # Early fusion Sparse + 143 Stylometry
    sc = StandardScaler()
    Xs_tr = sc.fit_transform(X_style_tr[tr_idx]) * 0.12
    Xs_va = sc.transform(X_style_tr[va_idx]) * 0.12
    Xs_te = sc.transform(X_style_te) * 0.12
    X_tr_c = hstack([X_tr_sp, csr_matrix(Xs_tr)]).tocsr()
    X_va_c = hstack([X_va_sp, csr_matrix(Xs_va)]).tocsr()
    X_te_c = hstack([X_te_sp, csr_matrix(Xs_te)]).tocsr()

    clf_clr = LogisticRegression(C=4.0, max_iter=1500, class_weight="balanced")
    clf_clr.fit(X_tr_c, y[tr_idx])
    oofs["v2_sp_lr"][va_idx] = clf_clr.predict_proba(X_va_c)
    tests["v2_sp_lr"] += clf_clr.predict_proba(X_te_c) / 5.0

    cal_csvc = CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=42), cv=3, method="sigmoid")
    cal_csvc.fit(X_tr_c, y[tr_idx])
    oofs["v2_sp_svc"][va_idx] = cal_csvc.predict_proba(X_va_c)
    tests["v2_sp_svc"] += cal_csvc.predict_proba(X_te_c) / 5.0

    # GBDT trio on 143 Forensic Stylometry features
    m_lgb = lgb.LGBMClassifier(
        objective="multiclass", num_class=n_classes, n_estimators=1000, learning_rate=0.03,
        num_leaves=15, min_child_samples=20, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=1.0, reg_lambda=2.0, random_state=42 + fold, n_jobs=-1, verbose=-1,
    )
    m_lgb.fit(X_style_tr[tr_idx], y[tr_idx], eval_set=[(X_style_tr[va_idx], y[va_idx])], callbacks=[lgb.early_stopping(60, verbose=False)])
    oofs["lgb"][va_idx] = m_lgb.predict_proba(X_style_tr[va_idx])
    tests["lgb"] += m_lgb.predict_proba(X_style_te) / 5.0

    m_xgb = xgb.XGBClassifier(
        objective="multi:softprob", num_class=n_classes, n_estimators=800, learning_rate=0.03,
        max_depth=4, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=2.0,
        early_stopping_rounds=50, eval_metric="mlogloss", random_state=42 + fold, n_jobs=-1, verbosity=0,
    )
    m_xgb.fit(X_style_tr[tr_idx], y[tr_idx], eval_set=[(X_style_tr[va_idx], y[va_idx])], verbose=False)
    oofs["xgb"][va_idx] = m_xgb.predict_proba(X_style_tr[va_idx])
    tests["xgb"] += m_xgb.predict_proba(X_style_te) / 5.0

    m_cat = CatBoostClassifier(
        loss_function="MultiClass", iterations=1000, learning_rate=0.05, depth=5,
        l2_leaf_reg=5.0, random_seed=42 + fold, early_stopping_rounds=60, verbose=0, thread_count=-1,
    )
    m_cat.fit(X_style_tr[tr_idx], y[tr_idx], eval_set=(X_style_tr[va_idx], y[va_idx]))
    oofs["cat"][va_idx] = m_cat.predict_proba(X_style_tr[va_idx])
    tests["cat"] += m_cat.predict_proba(X_style_te) / 5.0
    print(f"Fold {fold} complete ({time.time()-t0:.1f}s)", flush=True)

# Level-2 Stacking + Log-Odds Blend
Z_oof = np.hstack([np.log(np.clip(oofs[m], 1e-6, 1.0)) for m in model_names])
Z_te = np.hstack([np.log(np.clip(tests[m], 1e-6, 1.0)) for m in model_names])
oof_stack = np.zeros((n_train, n_classes), dtype=np.float32)
test_stack = np.zeros((n_test, n_classes), dtype=np.float32)

for fold in range(5):
    tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]
    sc = StandardScaler()
    meta = LogisticRegression(C=0.05, max_iter=1500, class_weight="balanced")
    meta.fit(sc.fit_transform(Z_oof[tr_idx]), y[tr_idx])
    oof_stack[va_idx] = meta.predict_proba(sc.transform(Z_oof[va_idx]))
    test_stack += meta.predict_proba(sc.transform(Z_te)) / 5.0

w_map = {"v2_sp_lr": 0.25, "v2_sp_svc": 0.25, "v1_lr": 0.12, "v1_svc": 0.12, "lgb": 0.09, "xgb": 0.08, "cat": 0.09}
oof_blend = softmax(sum(w * np.log(np.clip(oofs[m], 1e-6, 1.0)) for m, w in w_map.items()), axis=1)
test_blend = softmax(sum(w * np.log(np.clip(tests[m], 1e-6, 1.0)) for m, w in w_map.items()), axis=1)

oof_final = 0.50 * oof_blend + 0.50 * oof_stack
test_final = 0.50 * test_blend + 0.50 * test_stack

# Apply canonical zero-violation typographic soft guard (verified in forensic EDA)
test_texts = test["text"].fillna("").astype(str).tolist()
no_curly_mask = np.array([c.startswith("claude-") or c.startswith("glm-") for c in CLASSES])
spaced_allowed = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
no_spaced_mask = np.array([c not in spaced_allowed for c in CLASSES])

adj_test = np.log(np.clip(test_final, 1e-7, 1.0))
for i, txt in enumerate(test_texts):
    if any(ch in txt for ch in ("\u2018", "\u2019", "\u201c", "\u201d")):
        adj_test[i, no_curly_mask] -= 3.5
    if _EM_SPACED_RE.search(txt):
        adj_test[i, no_spaced_mask] -= 2.5

cv_score = balanced_accuracy_score(y, oof_final.argmax(1))
print(f"V2 Hybrid Stylometry+Sparse Stack 5-Fold GroupKFold CV: {cv_score:.5f} ({time.time()-t0:.1f}s)")

sub = pd.DataFrame({"id": test["id"].astype(str), "model": CLASSES[adj_test.argmax(1)]})
assert len(sub) == n_test and sub["model"].isin(CLASSES).all() and not sub.isna().any().any()
sub.to_parquet("submission.parquet", index=False)
print("Saved submission.parquet:", sub.shape)
print(sub.head())
