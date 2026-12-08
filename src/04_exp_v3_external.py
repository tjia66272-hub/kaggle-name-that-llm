import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.sparse import hstack, vstack, csr_matrix
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, confusion_matrix
from sklearn.pipeline import FeatureUnion
import lightgbm as lgb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300

sys.path.insert(0, r"D:\kaggle_name_that_llm\src")
from importlib import import_module
fe_mod = import_module("02_fe_stylometry")
extract_stylometry_df = fe_mod.extract_stylometry_df

DATA_DIR = r"D:\kaggle_name_that_llm\data"
FIG_DIR = r"D:\kaggle_name_that_llm\outputs\figures"
OOF_DIR = r"D:\kaggle_name_that_llm\outputs\oof"

FAMILY_MAP = {
    "gpt-5.5": "OpenAI", "gpt-5.6-luna": "OpenAI", "gpt-5.6-sol": "OpenAI",
    "gpt-5.6-terra": "OpenAI", "gpt-6-astra": "OpenAI",
    "claude-fable-5": "Anthropic", "claude-opus-4-6": "Anthropic",
    "claude-opus-4-8": "Anthropic", "claude-opus-5": "Anthropic", "claude-sonnet-5": "Anthropic",
    "gemini-3.1-pro-preview": "Google", "gemini-3.6-flash": "Google",
    "gemini-3.7-flash": "Google", "gemini-3.8-flash": "Google",
    "glm-5.3": "Zhipu (GLM)", "glm-5.3-flash": "Zhipu (GLM)",
    "qwen3.8-max": "Qwen", "kimi-k3": "Moonshot",
}
MODEL_ORDER = list(FAMILY_MAP.keys())
CLASSES = np.array(MODEL_ORDER)
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def evaluate(y_true, probs, name):
    preds = probs.argmax(1)
    bal = float(balanced_accuracy_score(y_true, preds))
    f1 = float(f1_score(y_true, preds, average="macro"))
    ll = float(log_loss(y_true, np.clip(probs, 1e-7, 1 - 1e-7)))
    fam_t = [FAMILY_MAP[CLASSES[i]] for i in y_true]
    fam_p = [FAMILY_MAP[CLASSES[i]] for i in preds]
    fam_bal = float(balanced_accuracy_score(fam_t, fam_p))
    claude_idx = [CLS_TO_IDX[c] for c in CLASSES if c.startswith("claude-")]
    gpt_idx = [CLS_TO_IDX[c] for c in CLASSES if c.startswith("gpt-")]
    gem_idx = [CLS_TO_IDX[c] for c in CLASSES if c.startswith("gemini-")]
    cm = confusion_matrix(y_true, preds, normalize="true")
    rec = np.diag(cm)
    print(
        f"  [{name:34s}] BalAcc={bal:.4f} | LogLoss={ll:.4f} | FamBal={fam_bal:.4f} | "
        f"Claude={rec[claude_idx].mean():.3f} | GPT={rec[gpt_idx].mean():.3f} | Gemini={rec[gem_idx].mean():.3f}",
        flush=True,
    )
    return {
        "name": name,
        "balanced_accuracy": round(bal, 5),
        "macro_f1": round(f1, 5),
        "log_loss": round(ll, 5),
        "family_balanced_accuracy": round(fam_bal, 5),
        "claude_mean_recall": round(float(rec[claude_idx].mean()), 4),
        "gpt_mean_recall": round(float(rec[gpt_idx].mean()), 4),
        "gemini_mean_recall": round(float(rec[gem_idx].mean()), 4),
        "per_class_recall": {CLASSES[i]: round(float(rec[i]), 4) for i in range(len(CLASSES))},
    }


def make_fast_vec():
    return FeatureUnion([
        ("word_raw", TfidfVectorizer(
            ngram_range=(1, 2), lowercase=False, sublinear_tf=True, min_df=5,
            max_features=45000,
            token_pattern=r"(?u)\b\w+\b|[\u2014\u2013\-;:,.'\"\u201c\u201d\u2018\u2019()!?\u2026]",
        )),
        ("char_wb", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 4), lowercase=False, sublinear_tf=True,
            min_df=8, max_features=55000,
        )),
    ])


def compute_exact_balanced_weights(y_comp, y_ext, ext_mass_ratio=0.5, n_classes=18):
    """
    Guarantee EVERY class has exact equal total training mass (= 1.0 before global scaling),
    with external samples contributing `ext_mass_ratio` share for classes present in ext.
    Normalized so mean(sample_weight) == 1.0 (keeping L2 C regularization properly calibrated).
    """
    n_c, n_e = len(y_comp), len(y_ext)
    w_c = np.zeros(n_c, dtype=np.float64)
    w_e = np.zeros(n_e, dtype=np.float64)
    for cls in range(n_classes):
        mc = (y_comp == cls)
        me = (y_ext == cls)
        nc, ne = int(mc.sum()), int(me.sum())
        if nc == 0 and ne == 0:
            continue
        if ne == 0:
            w_c[mc] = 1.0 / nc
        elif nc == 0:
            w_e[me] = 1.0 / ne
        else:
            w_c[mc] = (1.0 - ext_mass_ratio) / nc
            w_e[me] = ext_mass_ratio / ne
    w = np.concatenate([w_c, w_e])
    w *= (len(w) / np.maximum(w.sum(), 1e-12))
    return w


def main():
    t0 = time.time()
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    folds = np.load(os.path.join(OOF_DIR, "folds_sgkf5.npy"))
    y = train["model"].map(CLS_TO_IDX).values
    n = len(train)
    n_classes = len(CLASSES)

    oof_v2_final = np.load(os.path.join(OOF_DIR, "oof_V2_Final.npy"))
    X_style_train = pd.read_parquet(os.path.join(OOF_DIR, "train_stylometry.parquet")).values
    train_text_set = set(train["text"].fillna("").str.strip())

    # Strict zero-leakage filtering: drop train_prompt_replay & exact overlaps
    ext_claude = pd.read_parquet(os.path.join(DATA_DIR, "ext_claude", "claude_generations.parquet"))
    ext_claude = ext_claude[ext_claude["prompt_type"] == "new_prompt"].copy()
    ext_claude = ext_claude[ext_claude["model"].isin(CLS_TO_IDX)].copy()
    ext_claude["text"] = ext_claude["text"].fillna("").astype(str).str.strip()
    ext_claude = ext_claude[(ext_claude["text"].str.len() >= 100) & (~ext_claude["text"].isin(train_text_set))].drop_duplicates(subset=["text"])

    ext_all18 = pd.read_csv(os.path.join(DATA_DIR, "ext_all18", "train_competition_format.csv"))
    ext_all18 = ext_all18[ext_all18["model"].isin(CLS_TO_IDX)].copy()
    ext_all18["text"] = ext_all18["text"].fillna("").astype(str).str.strip()
    ext_all18 = ext_all18[(ext_all18["text"].str.len() >= 100) & (~ext_all18["text"].isin(train_text_set))].drop_duplicates(subset=["text"])

    # Subsample massive Claude excess cleanly to max 2,000/class for fast balanced CPU training
    rng = np.random.default_rng(42)
    ext_claude_bal = ext_claude.groupby("model", group_keys=False).apply(
        lambda g: g.sample(min(len(g), 2000), random_state=42)
    ).reset_index(drop=True)

    ext_both = pd.concat([
        ext_all18[["text", "model"]],
        ext_claude_bal[["text", "model"]],
    ], ignore_index=True).drop_duplicates(subset=["text"]).reset_index(drop=True)

    print(f"Clean leakage-free external corpora ({time.time()-t0:.1f}s):", flush=True)
    print(f"  ext_claude (new_prompt, <=2k/cls): {len(ext_claude_bal):,} (raw clean: {len(ext_claude):,})", flush=True)
    print(f"  ext_all18 (deduped):               {len(ext_all18):,}", flush=True)
    print(f"  ext_both (merged balanced):        {len(ext_both):,}", flush=True)

    results = []
    results.append(evaluate(y, oof_v2_final, "V2_Baseline_CompOnly_Ensemble"))

    # Pre-vectorize train + ext_both once (fast)
    tv = time.time()
    vec = make_fast_vec()
    X_all = vec.fit_transform(train["text"].fillna("").tolist() + ext_both["text"].tolist())
    print(f"Vectorized {X_all.shape} (nnz={X_all.nnz:,}) in {time.time()-tv:.1f}s", flush=True)
    X_comp_sp = X_all[:n]
    X_ext_both_sp = X_all[n:]
    y_ext_both = ext_both["model"].map(CLS_TO_IDX).values

    n_all18 = len(ext_all18)
    # Track masks inside ext_both (all18 came first before dedup)
    is_claude_mask = ext_both["model"].str.startswith("claude-").values
    ext_all18_idx = np.arange(min(n_all18, len(ext_both)))

    # =========================================================================
    # V3a / V3b / V3c: Fast Converged SGD(log_loss) + Exact Class-Mass Balancing
    # =========================================================================
    configs = [
        ("V3a_Comp+ExtAll18_r0.50_SGD", ext_all18_idx, 0.50),
        ("V3b_Comp+ExtBoth_r0.40_SGD", np.arange(len(ext_both)), 0.40),
        ("V3c_Comp+ExtBoth_r0.60_SGD", np.arange(len(ext_both)), 0.60),
        ("V3d_Comp+ExtBoth_r0.75_SGD", np.arange(len(ext_both)), 0.75),
    ]
    oof_map = {}
    for cfg_name, idx_e, ratio in configs:
        oof = np.zeros((n, n_classes), dtype=np.float32)
        Xe = X_ext_both_sp[idx_e]
        ye = y_ext_both[idx_e]
        for fold in range(5):
            tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]
            X_tr = vstack([X_comp_sp[tr_idx], Xe]).tocsr()
            y_tr = np.concatenate([y[tr_idx], ye])
            sw = compute_exact_balanced_weights(y[tr_idx], ye, ext_mass_ratio=ratio, n_classes=n_classes)
            clf = SGDClassifier(
                loss="log_loss", penalty="l2", alpha=1.5e-5, max_iter=40, tol=1e-3,
                average=True, random_state=42 + fold, n_jobs=-1,
            )
            clf.fit(X_tr, y_tr, sample_weight=sw)
            oof[va_idx] = clf.predict_proba(X_comp_sp[va_idx])
        results.append(evaluate(y, oof, cfg_name))
        oof_map[cfg_name] = oof

    # =========================================================================
    # V3e: Stylometry 143 + ExtBoth LightGBM (Exact Balanced Domain Weights)
    # =========================================================================
    ext_style_path = os.path.join(OOF_DIR, "ext_both_bal_stylometry.parquet")
    if os.path.exists(ext_style_path):
        X_style_ext = pd.read_parquet(ext_style_path).values
    else:
        print(f"Extracting 143 stylometry features for {len(ext_both):,} external texts...", flush=True)
        t1 = time.time()
        ext_style_df = extract_stylometry_df(ext_both["text"])
        ext_style_df.to_parquet(ext_style_path, index=False)
        X_style_ext = ext_style_df.values
        print(f"Done in {time.time()-t1:.1f}s", flush=True)

    oof_v3_lgb = np.zeros((n, n_classes), dtype=np.float32)
    oof_v3_comb = np.zeros((n, n_classes), dtype=np.float32)
    for fold in range(5):
        tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]
        sw = compute_exact_balanced_weights(y[tr_idx], y_ext_both, ext_mass_ratio=0.60, n_classes=n_classes)
        X_s_tr = np.vstack([X_style_train[tr_idx], X_style_ext])
        y_tr = np.concatenate([y[tr_idx], y_ext_both])

        m_lgb = lgb.LGBMClassifier(
            objective="multiclass", num_class=n_classes,
            n_estimators=1000, learning_rate=0.035, num_leaves=31,
            min_child_samples=30, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=3.0, random_state=42 + fold, n_jobs=-1, verbose=-1,
        )
        m_lgb.fit(
            X_s_tr, y_tr, sample_weight=sw,
            eval_set=[(X_style_train[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof_v3_lgb[va_idx] = m_lgb.predict_proba(X_style_train[va_idx])

        # Combined Sparse + 143 Stylometry SGD(log_loss)
        sc = StandardScaler()
        Xs_tr_s = sc.fit_transform(X_s_tr) * 0.10
        Xs_va_s = sc.transform(X_style_train[va_idx]) * 0.10
        X_tr_c = hstack([vstack([X_comp_sp[tr_idx], X_ext_both_sp]), csr_matrix(Xs_tr_s)]).tocsr()
        X_va_c = hstack([X_comp_sp[va_idx], csr_matrix(Xs_va_s)]).tocsr()
        clf_c = SGDClassifier(
            loss="log_loss", penalty="l2", alpha=1.5e-5, max_iter=40, tol=1e-3,
            average=True, random_state=142 + fold, n_jobs=-1,
        )
        clf_c.fit(X_tr_c, y_tr, sample_weight=sw)
        oof_v3_comb[va_idx] = clf_c.predict_proba(X_va_c)

    results.append(evaluate(y, oof_v3_lgb, "V3e_Style143+ExtBoth_LightGBM"))
    results.append(evaluate(y, oof_v3_comb, "V3f_Sparse+Style143+ExtBoth_SGD"))

    # =========================================================================
    # V3g: Intra-Family Sibling Specialist Benchmark (Train-Only vs +Ext)
    # =========================================================================
    print("\n=== V3g: Dedicated Intra-Family Sibling Specialist Benchmark ===", flush=True)
    sibling_gains = {}
    for fam_name, prefix in [("Claude-5", "claude-"), ("GPT-5", "gpt-"), ("Gemini-4", "gemini-")]:
        fam_classes = [c for c in CLASSES if c.startswith(prefix)]
        fam_mask_tr = train["model"].isin(fam_classes).values
        fam_mask_ext = ext_both["model"].isin(fam_classes).values
        sub_idx_tr = np.where(fam_mask_tr)[0]
        sub_idx_ext = np.where(fam_mask_ext)[0]
        sub_folds = folds[sub_idx_tr]
        sub_le = {c: i for i, c in enumerate(fam_classes)}
        sub_y = train["model"].iloc[sub_idx_tr].map(sub_le).values
        sub_y_ext = ext_both["model"].iloc[sub_idx_ext].map(sub_le).values

        oof_c0 = np.zeros((len(sub_idx_tr), len(fam_classes)))
        oof_c1 = np.zeros((len(sub_idx_tr), len(fam_classes)))
        for f in range(5):
            ti, vi = np.where(sub_folds != f)[0], np.where(sub_folds == f)[0]
            clf0 = SGDClassifier(loss="log_loss", alpha=2e-5, max_iter=40, tol=1e-3, average=True, class_weight="balanced", random_state=42+f, n_jobs=-1)
            clf0.fit(X_comp_sp[sub_idx_tr[ti]], sub_y[ti])
            oof_c0[vi] = clf0.predict_proba(X_comp_sp[sub_idx_tr[vi]])

            sw_s = compute_exact_balanced_weights(sub_y[ti], sub_y_ext, ext_mass_ratio=0.60, n_classes=len(fam_classes))
            clf1 = SGDClassifier(loss="log_loss", alpha=1.5e-5, max_iter=40, tol=1e-3, average=True, random_state=42+f, n_jobs=-1)
            clf1.fit(vstack([X_comp_sp[sub_idx_tr[ti]], X_ext_both_sp[sub_idx_ext]]), np.concatenate([sub_y[ti], sub_y_ext]), sample_weight=sw_s)
            oof_c1[vi] = clf1.predict_proba(X_comp_sp[sub_idx_tr[vi]])

        b0 = balanced_accuracy_score(sub_y, oof_c0.argmax(1))
        b1 = balanced_accuracy_score(sub_y, oof_c1.argmax(1))
        sibling_gains[fam_name] = {"train_only": round(float(b0), 4), "with_ext": round(float(b1), 4), "gain": round(float(b1 - b0), 4), "ext_rows": int(len(sub_idx_ext))}
        print(f"  [{fam_name:8s} Sibling Head] Train-Only={b0:.4f} -> +Ext({len(sub_idx_ext):,})={b1:.4f} (Gain={b1-b0:+.4f})", flush=True)

    # =========================================================================
    # V3 Final Blend: V2 (Comp-Only) + V3 (External-Augmented)
    # =========================================================================
    def log_blend(mats, weights):
        return softmax(sum(w * np.log(np.clip(m, 1e-6, 1.0)) for m, w in zip(mats, weights)), axis=1)

    best_sgd_name = max(oof_map.keys(), key=lambda k: balanced_accuracy_score(y, oof_map[k].argmax(1)))
    oof_v3_final = log_blend(
        [oof_v2_final, oof_v3_comb, oof_map[best_sgd_name], oof_v3_lgb],
        [0.40, 0.30, 0.15, 0.15],
    )
    res_v3 = evaluate(y, oof_v3_final, "V3_Final_Comp+Ext_DomainEnsemble")
    results.append(res_v3)

    np.save(os.path.join(OOF_DIR, "oof_V3_LGB.npy"), oof_v3_lgb)
    np.save(os.path.join(OOF_DIR, "oof_V3_CombSGD.npy"), oof_v3_comb)
    np.save(os.path.join(OOF_DIR, "oof_V3_Final.npy"), oof_v3_final)

    res_table = [{k: v for k, v in r.items() if k != "per_class_recall"} for r in results]
    pd.DataFrame(res_table).to_csv(os.path.join(OOF_DIR, "ablation_v3_external.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OOF_DIR, "v3_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"results": results, "sibling_gains": sibling_gains}, f, ensure_ascii=False, indent=2)

    # --- Figure 10: V2 vs V3 Per-Class Recall Gain Chart ---
    rec_v2 = results[0]["per_class_recall"]
    rec_v3 = res_v3["per_class_recall"]
    comp_df = pd.DataFrame({
        "model": MODEL_ORDER,
        "V2": [rec_v2[m] for m in MODEL_ORDER],
        "V3": [rec_v3[m] for m in MODEL_ORDER],
    })
    comp_df["gain"] = comp_df["V3"] - comp_df["V2"]
    comp_df = comp_df.sort_values("gain", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 6.8))
    y_pos = np.arange(len(comp_df))
    h = 0.38
    ax.barh(y_pos - h/2, comp_df["V2"], height=h, color="#94a3b8", label="V2 (仅竞赛数据 2,699条)")
    ax.barh(y_pos + h/2, comp_df["V3"], height=h, color="#2563eb", label=f"V3 (+外部公开 {len(ext_both):,} 条平衡语料)")
    for i, (_, row) in enumerate(comp_df.iterrows()):
        g = row["gain"]
        clr = "#059669" if g >= 0 else "#dc2626"
        ax.text(max(row["V2"], row["V3"]) + 0.015, i, f"{g:+.2f}", va="center", fontsize=8.5, fontweight="bold", color=clr)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(comp_df["model"], fontsize=9)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("5-Fold StratifiedGroupKFold Per-Class Recall")
    ax.set_title(
        f"外部公开语料领域加权增强效果：V2 ({results[0]['balanced_accuracy']:.4f}) → V3 ({res_v3['balanced_accuracy']:.4f}) 单类召回率对比",
        fontsize=12, fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig10_v2_vs_v3_external_gain.png"), bbox_inches="tight")
    plt.close()

    print(f"\nALL V3 EXTERNAL EXPERIMENTS COMPLETED in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
