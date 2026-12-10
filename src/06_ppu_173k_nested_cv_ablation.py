"""
Strict Zero-Leakage Nested 5-Fold StratifiedGroupKFold(prompt_id) Ensemble Ablation
for the 4 x 173k Native BF16 PPU Models (+ Teammate A 36k Qwen3-8B comparison).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(r"D:\kaggle_name_that_llm")
OOF_DIR = ROOT / "ppu_oofs"
RESULTS_CSV = ROOT / "results" / "ppu_173k_oof_ablation.csv"

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
L2I = {c: i for i, c in enumerate(LABELS)}
FAMILIES = {
    "Claude-5": [i for i, c in enumerate(LABELS) if c.startswith("claude-")],
    "Gemini-4": [i for i, c in enumerate(LABELS) if c.startswith("gemini-")],
    "GPT-5":    [i for i, c in enumerate(LABELS) if c.startswith("gpt-")],
    "GLM-2":    [i for i, c in enumerate(LABELS) if c.startswith("glm-")],
    "KimiQwen": [i for i, c in enumerate(LABELS) if c in ("kimi-k3", "qwen3.8-max")],
}


def apply_typo_masks(probs: np.ndarray, texts: list[str]) -> np.ndarray:
    P = probs.copy()
    spaced_forb = np.array([l not in ("claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash") for l in LABELS])
    no_curly = np.array([l.startswith("claude-") or l.startswith("glm-") for l in LABELS])
    no_gemini = np.array([l.startswith("gemini-") for l in LABELS])
    no_sq = np.array([l == "gpt-5.6-sol" for l in LABELS])
    no_sdq = np.array([l in ("gpt-5.6-luna", "gpt-5.6-terra", "gpt-6-astra", "gemini-3.7-flash", "qwen3.8-max") for l in LABELS])
    no_cdq = np.array([l in ("gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash") for l in LABELS])
    for i, t in enumerate(texts):
        m = P[i].copy()
        if " \u2014 " in t:
            m[spaced_forb] = 0.0
        if any(c in t for c in ("\u2019", "\u2018", "\u201c", "\u201d")):
            m[no_curly] = 0.0
        if "\u2014" in t:
            m[no_gemini] = 0.0
        if ("'" in t) or ('"' in t):
            m[no_sq] = 0.0
        if '"' in t:
            m[no_sdq] = 0.0
        if ("\u201c" in t) or ("\u201d" in t):
            m[no_cdq] = 0.0
        if m.sum() > 0:
            P[i] = m / m.sum()
    return P


def fit_blend_params(logits_list: list[np.ndarray], y: np.ndarray, min_weights=None):
    """Optimize positive weights (sum=1) & per-model temperature scales minimizing multi-class log-loss."""
    m = len(logits_list)
    lps = [log_softmax(z.astype(np.float64), axis=1) for z in logits_list]
    if m == 1:
        def obj1(x):
            s = np.exp(x[0])
            lp = log_softmax(lps[0] * s, axis=1)
            return float(-lp[np.arange(len(y)), y].mean()) + 1e-4 * float(x[0] ** 2)
        res = minimize(obj1, [0.0], method="BFGS")
        return np.array([1.0]), np.array([float(np.exp(res.x[0]))])

    def unpack(x):
        rw = x[:m]
        rw = rw - rw.max()
        w = np.exp(rw)
        w = w / w.sum()
        if min_weights is not None:
            mw = np.asarray(min_weights, dtype=np.float64)
            rem = max(0.0, 1.0 - mw.sum())
            w = mw + rem * w
        s = np.exp(np.clip(x[m:], -2.0, 2.0))
        return w, s

    def obj(x):
        w, s = unpack(x)
        comb = np.zeros_like(lps[0])
        for i in range(m):
            comb += w[i] * log_softmax(lps[i] * s[i], axis=1)
        lp = log_softmax(comb, axis=1)
        nll = float(-lp[np.arange(len(y)), y].mean())
        reg = 5e-4 * float(np.sum(x[m:] ** 2)) + 1e-4 * float(np.sum((w - 1.0 / m) ** 2))
        return nll + reg

    x0 = np.zeros(2 * m, dtype=np.float64)
    res = minimize(obj, x0, method="L-BFGS-B", options={"maxiter": 400})
    return unpack(res.x)


def eval_nested(name: str, model_keys: list[str], models: dict, y: np.ndarray, groups: np.ndarray, texts: list[str], min_weights=None):
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_lp = np.zeros((len(y), len(LABELS)), dtype=np.float64)
    w_folds, s_folds = [], []
    arrs = [models[k] for k in model_keys]
    for tr, va in sgkf.split(np.zeros((len(y), 1)), y, groups):
        w, s = fit_blend_params([a[tr] for a in arrs], y[tr], min_weights=min_weights)
        w_folds.append(w)
        s_folds.append(s)
        comb = np.zeros((len(va), len(LABELS)), dtype=np.float64)
        for i, a in enumerate(arrs):
            comb += w[i] * log_softmax(log_softmax(a[va], axis=1) * s[i], axis=1)
        oof_lp[va] = log_softmax(comb, axis=1)

    probs = np.exp(oof_lp)
    ba = float(balanced_accuracy_score(y, probs.argmax(1)))
    ll = float(log_loss(y, np.clip(probs, 1e-7, 1.0), labels=list(range(len(LABELS)))))

    probs_typo = apply_typo_masks(probs, texts)
    ba_typo = float(balanced_accuracy_score(y, probs_typo.argmax(1)))

    gw, gs = fit_blend_params(arrs, y, min_weights=min_weights)
    w_mean = np.mean(w_folds, axis=0)
    s_mean = np.mean(s_folds, axis=0)

    fam_rec = {}
    preds = probs.argmax(1)
    for fn, idxs in FAMILIES.items():
        fam_rec[fn] = float(np.mean([(preds[y == c] == c).mean() for c in idxs]))
    fable5 = float((preds[y == L2I["claude-fable-5"]] == L2I["claude-fable-5"]).mean())
    gem3738 = float(np.mean([(preds[y == L2I[c]] == L2I[c]).mean() for c in ("gemini-3.7-flash", "gemini-3.8-flash")]))

    return {
        "combo": name,
        "models": "+".join(model_keys),
        "oof_ba": round(ba, 5),
        "oof_ba_typo": round(ba_typo, 5),
        "oof_ll": round(ll, 5),
        "fable5": round(fable5, 4),
        "gem3738": round(gem3738, 4),
        "claude5": round(fam_rec["Claude-5"], 4),
        "gpt5": round(fam_rec["GPT-5"], 4),
        "gemini4": round(fam_rec["Gemini-4"], 4),
        "glm2": round(fam_rec["GLM-2"], 4),
        "weights": [round(float(x), 4) for x in w_mean],
        "scales": [round(float(x), 4) for x in s_mean],
        "global_weights": [round(float(x), 4) for x in gw],
        "global_scales": [round(float(x), 4) for x in gs],
    }, oof_lp


def main():
    tr = pd.read_csv(ROOT / "data" / "train.csv")
    y = tr["model"].map(L2I).to_numpy(dtype=np.int64)
    groups = tr["prompt_id"].to_numpy()
    texts = tr["text"].fillna("").astype(str).tolist()

    models = {
        "8B_Plain":   np.load(OOF_DIR / "qwen3_emb_8b_v20" / "oof_logits.npy").astype(np.float64),
        "8B_Blend":   np.load(OOF_DIR / "qwen3_emb_8b_v20" / "oof_blended_logp.npy").astype(np.float64),
        "4B_Plain":   np.load(OOF_DIR / "qwen3_emb_4b_v20_kd" / "oof_logits.npy").astype(np.float64),
        "4B_Blend":   np.load(OOF_DIR / "qwen3_emb_4b_v20_kd" / "oof_blended_logp.npy").astype(np.float64),
        "DeB173k":    np.load(OOF_DIR / "deberta_v3_large_173k_v20" / "oof_logits.npy").astype(np.float64),
        "RoB173k":    np.load(OOF_DIR / "roberta_large_173k_v20" / "oof_logits.npy").astype(np.float64),
        "TeamA_Q3_8B": np.load(ROOT / "team_training" / "teammate_A_qwen3_8b_2stage_lora" / "oof_logits.npy").astype(np.float64),
        "TeamB_DeB36k": np.load(ROOT / "team_training" / "teammate_B_deberta_modernbert_2stage" / "oof_logits_1.npy").astype(np.float64),
        "TeamB_RoB36k": np.load(ROOT / "team_training" / "teammate_B_deberta_modernbert_2stage" / "oof_logits_2.npy").astype(np.float64),
    }

    for k, v in models.items():
        assert v.shape == (len(tr), 18) and np.isfinite(v).all(), (k, v.shape)

    experiments = [
        ("Prev_V9c_36k_A+B1+B2",        ["TeamA_Q3_8B", "TeamB_DeB36k", "TeamB_RoB36k"], None),
        ("Single_8B_Plain",             ["8B_Plain"], None),
        ("Single_4B_Plain",             ["4B_Plain"], None),
        ("Single_DeB173k",              ["DeB173k"], None),
        ("Single_RoB173k",              ["RoB173k"], None),
        ("Plain_8B+4B",                 ["8B_Plain", "4B_Plain"], None),
        ("Plain_8B+DeB173k",            ["8B_Plain", "DeB173k"], None),
        ("Plain_4B+DeB173k",            ["4B_Plain", "DeB173k"], None),
        ("Plain_4B+DeB+RoB (Fast!)",    ["4B_Plain", "DeB173k", "RoB173k"], None),
        ("Plain_8B+4B+DeB173k",         ["8B_Plain", "4B_Plain", "DeB173k"], None),
        ("Plain_ALL4_PPU (Free)",       ["8B_Plain", "4B_Plain", "DeB173k", "RoB173k"], None),
        ("Plain_ALL4_PPU (8B>=0.35)",   ["8B_Plain", "4B_Plain", "DeB173k", "RoB173k"], [0.35, 0.0, 0.0, 0.0]),
        ("Plain_ALL4+TeamA36k",         ["8B_Plain", "4B_Plain", "DeB173k", "RoB173k", "TeamA_Q3_8B"], None),
        ("Cent_8B_Blend",               ["8B_Blend"], None),
        ("Cent_4B_Blend",               ["4B_Blend"], None),
        ("Cent_4B+DeB+RoB (Fast!)",     ["4B_Blend", "DeB173k", "RoB173k"], None),
        ("Cent_8B+4B+DeB173k",          ["8B_Blend", "4B_Blend", "DeB173k"], None),
        ("Cent_ALL4_PPU (Free)",        ["8B_Blend", "4B_Blend", "DeB173k", "RoB173k"], None),
        ("Cent_ALL4_PPU (8B>=0.35)",    ["8B_Blend", "4B_Blend", "DeB173k", "RoB173k"], [0.35, 0.0, 0.0, 0.0]),
        ("Cent_ALL4+TeamA36k",          ["8B_Blend", "4B_Blend", "DeB173k", "RoB173k", "TeamA_Q3_8B"], None),
    ]

    rows = []
    for name, keys, mw in experiments:
        res, _ = eval_nested(name, keys, models, y, groups, texts, min_weights=mw)
        rows.append(res)

    df_out = pd.DataFrame(rows)
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(RESULTS_CSV, index=False)
    print(f"Saved full ablation table -> {RESULTS_CSV}")


if __name__ == "__main__":
    main()
