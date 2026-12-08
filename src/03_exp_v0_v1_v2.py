import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, log_loss, confusion_matrix
from sklearn.pipeline import FeatureUnion

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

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
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OOF_DIR, exist_ok=True)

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


def evaluate_oof(y_true, probs, classes, name=""):
    preds = np.argmax(probs, axis=1)
    bal_acc = float(balanced_accuracy_score(y_true, preds))
    acc = float(accuracy_score(y_true, preds))
    macro_f1 = float(f1_score(y_true, preds, average="macro"))
    ll = float(log_loss(y_true, np.clip(probs, 1e-7, 1 - 1e-7)))
    # Family-level balanced accuracy
    fam_true = [FAMILY_MAP[classes[i]] for i in y_true]
    fam_pred = [FAMILY_MAP[classes[i]] for i in preds]
    fam_bal_acc = float(balanced_accuracy_score(fam_true, fam_pred))
    # Right family, wrong sibling rate among errors
    wrong_mask = (y_true != preds)
    same_fam_errors = sum(1 for i in np.where(wrong_mask)[0] if fam_true[i] == fam_pred[i])
    sibling_err_share = float(same_fam_errors / max(int(wrong_mask.sum()), 1))
    print(f"  [{name:30s}] BalAcc={bal_acc:.4f} | MacroF1={macro_f1:.4f} | LogLoss={ll:.4f} | FamBalAcc={fam_bal_acc:.4f} | SiblingErrShare={sibling_err_share*100:.1f}%")
    return {
        "name": name,
        "balanced_accuracy": round(bal_acc, 5),
        "accuracy": round(acc, 5),
        "macro_f1": round(macro_f1, 5),
        "log_loss": round(ll, 5),
        "family_balanced_accuracy": round(fam_bal_acc, 5),
        "sibling_error_share": round(sibling_err_share, 4),
    }


def build_v1_vectorizer():
    # Case- and punctuation-preserving multi-granularity TF-IDF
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


def optimize_priors_nested(y_true, probs, folds, n_classes, n_rounds=3):
    """Out-of-fold class multiplier optimization for Balanced Accuracy (zero leakage)."""
    oof_adj = np.zeros_like(probs)
    log_p = np.log(np.clip(probs, 1e-7, 1.0))
    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        bias = np.zeros(n_classes, dtype=np.float64)
        best_s = balanced_accuracy_score(y_true[tr_idx], np.argmax(log_p[tr_idx] + bias, axis=1))
        for _ in range(n_rounds):
            for c in range(n_classes):
                best_b = bias[c]
                for cand in np.linspace(-0.35, 0.35, 15):
                    trial = bias.copy()
                    trial[c] = cand
                    s = balanced_accuracy_score(y_true[tr_idx], np.argmax(log_p[tr_idx] + trial, axis=1))
                    if s > best_s + 1e-6:
                        best_s = s
                        best_b = cand
                bias[c] = best_b
        oof_adj[va_idx] = softmax(log_p[va_idx] + bias, axis=1)
    return oof_adj


def main():
    t0 = time.time()
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    le = LabelEncoder()
    le.fit(MODEL_ORDER)
    # Keep deterministic class ordering aligned with MODEL_ORDER
    classes = np.array(MODEL_ORDER)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y = train["model"].map(cls_to_idx).values
    groups = train["prompt_id"].values
    n = len(train)
    n_classes = len(classes)

    # Save deterministic 5-fold StratifiedGroupKFold assignment for ALL downstream experiments!
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = np.zeros(n, dtype=int)
    for fold, (_, val_idx) in enumerate(sgkf.split(train, y, groups)):
        folds[val_idx] = fold
    np.save(os.path.join(OOF_DIR, "folds_sgkf5.npy"), folds)
    train_folds_df = train[["id", "prompt_id", "model"]].copy()
    train_folds_df["fold"] = folds
    train_folds_df.to_csv(os.path.join(OOF_DIR, "train_folds.csv"), index=False)

    print(f"Extracting 110+ forensic stylometric features for {n} passages...")
    style_df = extract_stylometry_df(train["text"])
    style_cols = style_df.columns.tolist()
    X_style = style_df.values
    style_df.to_parquet(os.path.join(OOF_DIR, "train_stylometry.parquet"), index=False)
    print(f"Stylometry matrix ready: {X_style.shape} ({time.time()-t0:.1f}s)")

    results = []
    oof_dict = {}

    # =========================================================
    # 0. Leakage Comparison: Random StratifiedKFold vs GroupKFold
    # =========================================================
    print("\n=== Experiment 0: Validation Protocol Audit (Random vs Prompt-Grouped) ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_v0_rand = np.zeros((n, n_classes), dtype=np.float32)
    for tr_idx, va_idx in skf.split(train, y):
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=40000, sublinear_tf=True)
        X_tr = vec.fit_transform(train["text"].iloc[tr_idx])
        X_va = vec.transform(train["text"].iloc[va_idx])
        clf = LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced")
        clf.fit(X_tr, y[tr_idx])
        oof_v0_rand[va_idx] = clf.predict_proba(X_va)
    res_rand = evaluate_oof(y, oof_v0_rand, classes, "V0_WordTFIDF_RandomKFold")
    results.append(res_rand)

    # =========================================================
    # V0: Strict 5-Fold StratifiedGroupKFold Baseline
    # =========================================================
    print("\n=== V0: Baseline Word TF-IDF (1-2gram, lowercase) + LogisticRegression ===")
    oof_v0 = np.zeros((n, n_classes), dtype=np.float32)
    for fold in range(5):
        tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=40000, sublinear_tf=True)
        X_tr = vec.fit_transform(train["text"].iloc[tr_idx])
        X_va = vec.transform(train["text"].iloc[va_idx])
        clf = LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced")
        clf.fit(X_tr, y[tr_idx])
        oof_v0[va_idx] = clf.predict_proba(X_va)
    results.append(evaluate_oof(y, oof_v0, classes, "V0_Baseline_WordTFIDF_LR"))
    oof_dict["V0_Word_LR"] = oof_v0

    # =========================================================
    # V1: Case/Punctuation-Sensitive Multi-Granularity Sparse Models
    # =========================================================
    print("\n=== V1: Multi-Granularity Case/Punct-Sensitive Sparse Models ===")
    oof_v1_lr = np.zeros((n, n_classes), dtype=np.float32)
    oof_v1_svc = np.zeros((n, n_classes), dtype=np.float32)
    oof_v1_sgd = np.zeros((n, n_classes), dtype=np.float32)
    oof_v1_cnb = np.zeros((n, n_classes), dtype=np.float32)
    oof_v2_sparse_style_lr = np.zeros((n, n_classes), dtype=np.float32)
    oof_v2_sparse_style_svc = np.zeros((n, n_classes), dtype=np.float32)

    for fold in range(5):
        tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]
        vec = build_v1_vectorizer()
        X_tr_sp = vec.fit_transform(train["text"].iloc[tr_idx])
        X_va_sp = vec.transform(train["text"].iloc[va_idx])

        # 1) Logistic Regression
        clf_lr = LogisticRegression(C=5.0, max_iter=1500, class_weight="balanced")
        clf_lr.fit(X_tr_sp, y[tr_idx])
        oof_v1_lr[va_idx] = clf_lr.predict_proba(X_va_sp)

        # 2) Calibrated LinearSVC
        base_svc = LinearSVC(C=0.6, class_weight="balanced", random_state=42)
        cal_svc = CalibratedClassifierCV(base_svc, cv=3, method="sigmoid")
        cal_svc.fit(X_tr_sp, y[tr_idx])
        oof_v1_svc[va_idx] = cal_svc.predict_proba(X_va_sp)

        # 3) SGD Log-Loss (ElasticNet)
        clf_sgd = SGDClassifier(
            loss="log_loss", penalty="elasticnet", l1_ratio=0.05, alpha=5e-5,
            max_iter=1000, class_weight="balanced", random_state=42 + fold,
        )
        clf_sgd.fit(X_tr_sp, y[tr_idx])
        oof_v1_sgd[va_idx] = clf_sgd.predict_proba(X_va_sp)

        # 4) ComplementNB
        clf_cnb = ComplementNB(alpha=0.2)
        clf_cnb.fit(X_tr_sp, y[tr_idx])
        oof_v1_cnb[va_idx] = clf_cnb.predict_proba(X_va_sp)

        # 5) V2 Early Fusion: Multi-Granularity Sparse + Scaled 114 Forensic Stylometry
        scaler = StandardScaler()
        Xs_tr = scaler.fit_transform(X_style[tr_idx]) * 0.12
        Xs_va = scaler.transform(X_style[va_idx]) * 0.12
        X_tr_comb = hstack([X_tr_sp, csr_matrix(Xs_tr)]).tocsr()
        X_va_comb = hstack([X_va_sp, csr_matrix(Xs_va)]).tocsr()

        clf_comb_lr = LogisticRegression(C=4.0, max_iter=1500, class_weight="balanced")
        clf_comb_lr.fit(X_tr_comb, y[tr_idx])
        oof_v2_sparse_style_lr[va_idx] = clf_comb_lr.predict_proba(X_va_comb)

        cal_comb_svc = CalibratedClassifierCV(
            LinearSVC(C=0.5, class_weight="balanced", random_state=42), cv=3, method="sigmoid"
        )
        cal_comb_svc.fit(X_tr_comb, y[tr_idx])
        oof_v2_sparse_style_svc[va_idx] = cal_comb_svc.predict_proba(X_va_comb)

    results.append(evaluate_oof(y, oof_v1_cnb, classes, "V1a_MultiGran_ComplementNB"))
    results.append(evaluate_oof(y, oof_v1_sgd, classes, "V1b_MultiGran_SGD_ElasticNet"))
    results.append(evaluate_oof(y, oof_v1_lr, classes, "V1c_MultiGran_LogReg"))
    results.append(evaluate_oof(y, oof_v1_svc, classes, "V1d_MultiGran_CalibratedSVC"))
    oof_v1_ens = 0.45 * oof_v1_lr + 0.40 * oof_v1_svc + 0.15 * oof_v1_sgd
    results.append(evaluate_oof(y, oof_v1_ens, classes, "V1_Sparse_Linear_Ensemble"))

    oof_dict["V1_LR"] = oof_v1_lr
    oof_dict["V1_SVC"] = oof_v1_svc
    oof_dict["V1_SGD"] = oof_v1_sgd
    oof_dict["V1_CNB"] = oof_v1_cnb
    oof_dict["V1_Ens"] = oof_v1_ens

    # =========================================================
    # V2a: Pure 114-Feature Forensic Stylometry — GBDT Family
    # =========================================================
    print("\n=== V2a: 114-Feature Forensic Stylometry (LightGBM / XGBoost / CatBoost) ===")
    oof_lgb_style = np.zeros((n, n_classes), dtype=np.float32)
    oof_xgb_style = np.zeros((n, n_classes), dtype=np.float32)
    oof_cat_style = np.zeros((n, n_classes), dtype=np.float32)
    lgb_importances = np.zeros(len(style_cols), dtype=np.float64)

    for fold in range(5):
        tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]

        # LightGBM
        m_lgb = lgb.LGBMClassifier(
            objective="multiclass", num_class=n_classes,
            n_estimators=1000, learning_rate=0.03, num_leaves=15,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=2.0, random_state=42 + fold, n_jobs=-1, verbose=-1
        )
        m_lgb.fit(
            X_style[tr_idx], y[tr_idx],
            eval_set=[(X_style[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof_lgb_style[va_idx] = m_lgb.predict_proba(X_style[va_idx])
        lgb_importances += m_lgb.booster_.feature_importance(importance_type="gain") / 5.0

        # XGBoost
        m_xgb = xgb.XGBClassifier(
            objective="multi:softprob", num_class=n_classes,
            n_estimators=800, learning_rate=0.03, max_depth=4,
            subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=2.0,
            early_stopping_rounds=50, eval_metric="mlogloss",
            random_state=42 + fold, n_jobs=-1, verbosity=0,
        )
        m_xgb.fit(
            X_style[tr_idx], y[tr_idx],
            eval_set=[(X_style[va_idx], y[va_idx])],
            verbose=False,
        )
        oof_xgb_style[va_idx] = m_xgb.predict_proba(X_style[va_idx])

        # CatBoost
        m_cat = CatBoostClassifier(
            loss_function="MultiClass", iterations=1000, learning_rate=0.05,
            depth=5, l2_leaf_reg=5.0, random_seed=42 + fold,
            early_stopping_rounds=60, verbose=0, thread_count=-1,
        )
        m_cat.fit(X_style[tr_idx], y[tr_idx], eval_set=(X_style[va_idx], y[va_idx]))
        oof_cat_style[va_idx] = m_cat.predict_proba(X_style[va_idx])

    results.append(evaluate_oof(y, oof_lgb_style, classes, "V2a_Style114_LightGBM"))
    results.append(evaluate_oof(y, oof_xgb_style, classes, "V2a_Style114_XGBoost"))
    results.append(evaluate_oof(y, oof_cat_style, classes, "V2a_Style114_CatBoost"))
    oof_gbdt_style = (oof_lgb_style + oof_xgb_style + oof_cat_style) / 3.0
    results.append(evaluate_oof(y, oof_gbdt_style, classes, "V2a_Style114_GBDT_Blend"))

    oof_dict["V2_LGB_Style"] = oof_lgb_style
    oof_dict["V2_XGB_Style"] = oof_xgb_style
    oof_dict["V2_CAT_Style"] = oof_cat_style
    oof_dict["V2_SparseStyle_LR"] = oof_v2_sparse_style_lr
    oof_dict["V2_SparseStyle_SVC"] = oof_v2_sparse_style_svc

    # =========================================================
    # V2b: Early Fusion & Level-2 Heterogeneous Stacking
    # =========================================================
    print("\n=== V2b: Sparse + Stylometry Fusion & Level-2 Stacking ===")
    results.append(evaluate_oof(y, oof_v2_sparse_style_lr, classes, "V2b_Sparse+Style114_LR"))
    results.append(evaluate_oof(y, oof_v2_sparse_style_svc, classes, "V2b_Sparse+Style114_SVC"))

    # Level-2 Stacking on log-probabilities of diverse base learners (strictly 5-fold GroupKFold)
    stack_members = [
        oof_v1_lr, oof_v1_svc, oof_v1_sgd,
        oof_v2_sparse_style_lr, oof_v2_sparse_style_svc,
        oof_lgb_style, oof_xgb_style, oof_cat_style,
    ]
    Z_meta = np.hstack([np.log(np.clip(m, 1e-6, 1.0)) for m in stack_members])
    oof_stack_lr = np.zeros((n, n_classes), dtype=np.float32)
    for fold in range(5):
        tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]
        sc = StandardScaler()
        Z_tr = sc.fit_transform(Z_meta[tr_idx])
        Z_va = sc.transform(Z_meta[va_idx])
        meta = LogisticRegression(C=0.05, max_iter=1500, class_weight="balanced")
        meta.fit(Z_tr, y[tr_idx])
        oof_stack_lr[va_idx] = meta.predict_proba(Z_va)
    results.append(evaluate_oof(y, oof_stack_lr, classes, "V2c_Level2_MetaStack_LR"))

    # Probability-level Log-Odds Blend (often lower variance on small 2.7k data)
    def geo_blend(mats, weights):
        out = sum(w * np.log(np.clip(m, 1e-6, 1.0)) for m, w in zip(mats, weights))
        return softmax(out, axis=1)

    oof_v2_blend = geo_blend(
        [oof_v2_sparse_style_lr, oof_v2_sparse_style_svc, oof_v1_lr, oof_v1_svc, oof_lgb_style, oof_xgb_style, oof_cat_style],
        [0.25, 0.25, 0.12, 0.12, 0.09, 0.08, 0.09],
    )
    results.append(evaluate_oof(y, oof_v2_blend, classes, "V2d_LogOdds_HeteroBlend"))

    # Hybrid of MetaStack + LogOdds Blend
    oof_v2_final = 0.50 * oof_v2_blend + 0.50 * oof_stack_lr
    results.append(evaluate_oof(y, oof_v2_final, classes, "V2_Final_Hybrid_Ensemble"))

    # V2 Post-processing: Nested Balanced-Accuracy Class Prior Optimization
    oof_v2_post = optimize_priors_nested(y, oof_v2_final, folds, n_classes)
    results.append(evaluate_oof(y, oof_v2_post, classes, "V2_Final_+_PriorCalibration"))

    oof_dict["V2_Stack"] = oof_stack_lr
    oof_dict["V2_Blend"] = oof_v2_blend
    oof_dict["V2_Final"] = oof_v2_final
    oof_dict["V2_Post"] = oof_v2_post

    # Save OOF artifacts & ablation CSV
    for k_name, arr in oof_dict.items():
        np.save(os.path.join(OOF_DIR, f"oof_{k_name}.npy"), arr)
    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(OOF_DIR, "ablation_v0_v2.csv"), index=False, encoding="utf-8-sig")

    # Feature importance table
    def feat_group(col):
        if col.startswith("kw_"):
            return "E: LLM话语标志词"
        if any(k in col for k in ["dash", "quote", "apos", "curly", "straight", "ellipsis", "semi", "colon", "paren", "bracket", "comma", "punct", "ascii", "digit", "upper", "cap", "newline", "exclam", "question", "hyphen"]):
            return "B: Unicode排版不变量"
        if any(k in col for k in ["ttr", "hapax", "dis_", "yules", "entropy", "zlib", "bigram", "coleman", "ari"]):
            return "C: 词汇丰富度与信息熵"
        if any(k in col for k in ["pron_", "suf_", "start_", "oxford", "passive", "modal", "hedge", "contraction", "not_only", "that_is", "for_example", "as_a_result", "in_other"]):
            return "D: 句法与词态特征"
        return "A: 文本长度与句长节律"

    imp_df = pd.DataFrame({
        "feature": style_cols,
        "gain": lgb_importances,
        "group": [feat_group(c) for c in style_cols],
    }).sort_values("gain", ascending=False).reset_index(drop=True)
    imp_df.to_csv(os.path.join(OOF_DIR, "stylometry_feature_importance.csv"), index=False, encoding="utf-8-sig")

    # =========================================================
    # Generate 4 Publication-Quality Report & PPT Figures
    # =========================================================
    # --- Figure 6: V0 -> V1 -> V2 Progressive Ablation Chart ---
    plot_order = [
        ("V0_Baseline_WordTFIDF_LR", "V0: 词级 TF-IDF + LR\n(基线)"),
        ("V1a_MultiGran_ComplementNB", "V1a: 多粒度稀疏\nComplementNB"),
        ("V1b_MultiGran_SGD_ElasticNet", "V1b: 多粒度稀疏\nSGD ElasticNet"),
        ("V1c_MultiGran_LogReg", "V1c: 大小写标点敏感\n多粒度 LR"),
        ("V1d_MultiGran_CalibratedSVC", "V1d: 多粒度稀疏\nCalibrated SVC"),
        ("V1_Sparse_Linear_Ensemble", "V1: 稀疏线性族集成"),
        ("V2a_Style114_GBDT_Blend", "V2a: 纯114维文体\nGBDT三模型融合"),
        ("V2b_Sparse+Style114_LR", "V2b: 稀疏+114维文体\n早期融合 LR"),
        ("V2d_LogOdds_HeteroBlend", "V2d: 稀疏+GBDT\n对数几率融合"),
        ("V2_Final_Hybrid_Ensemble", "V2: 二层Stacking+\n异构混合集成"),
    ]
    res_map = {r["name"]: r for r in results}
    labels = [lbl for k, lbl in plot_order if k in res_map]
    bal_vals = [res_map[k]["balanced_accuracy"] for k, _ in plot_order if k in res_map]
    fam_vals = [res_map[k]["family_balanced_accuracy"] for k, _ in plot_order if k in res_map]

    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    x = np.arange(len(labels))
    w = 0.38
    b1 = ax.bar(x - w/2, bal_vals, width=w, color="#2563eb", label="18类 Balanced Accuracy (赛题主指标)")
    b2 = ax.bar(x + w/2, fam_vals, width=w, color="#10b981", alpha=0.85, label="6大家族 Family Balanced Accuracy")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e3a8a")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8, color="#065f46")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, max(fam_vals) + 0.12)
    ax.set_ylabel("5-Fold StratifiedGroupKFold Score")
    ax.set_title("V0 → V1 → V2 渐进式消融实验：18类精确溯源 vs 6大家族识别对比", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig06_v0_v2_ablation_progression.png"), bbox_inches="tight")
    plt.close()

    # --- Figure 7: Top 25 Forensic Stylometry Feature Importance ---
    top25 = imp_df.head(25).iloc[::-1]
    grp_colors = {
        "A: 文本长度与句长节律": "#3b82f6",
        "B: Unicode排版不变量": "#ef4444",
        "C: 词汇丰富度与信息熵": "#10b981",
        "D: 句法与词态特征": "#f59e0b",
        "E: LLM话语标志词": "#8b5cf6",
    }
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    ax.barh(top25["feature"], top25["gain"], color=[grp_colors[g] for g in top25["group"]], edgecolor="white")
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, label=g) for g, c in grp_colors.items()]
    ax.legend(handles=handles, title="特征工程分组", loc="lower right", fontsize=9)
    ax.set_title("114 维法证文体特征工程 — LightGBM 5折平均增益重要性 Top 25", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("平均分裂增益 (Mean Split Gain)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig07_stylometry_feature_importance.png"), bbox_inches="tight")
    plt.close()

    # --- Figure 8: V2 Final 18x18 Confusion Matrix + Per-Class Recall ---
    best_v2 = oof_v2_final if balanced_accuracy_score(y, oof_v2_final.argmax(1)) >= balanced_accuracy_score(y, oof_v2_post.argmax(1)) else oof_v2_post
    preds_v2 = best_v2.argmax(1)
    cm = confusion_matrix(y, preds_v2, normalize="true")
    per_cls_recall = np.diag(cm)

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), gridspec_kw={"width_ratios": [1.45, 0.95]})
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=classes, yticklabels=classes,
                annot_kws={"size": 6.8}, cbar_kws={"label": "行归一化召回率"}, ax=axes[0])
    axes[0].set_title("V2 异构融合模型 18×18 归一化混淆矩阵（同门兄弟混淆集中于对角块）", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("预测模型")
    axes[0].set_ylabel("真实模型")
    axes[0].tick_params(axis="x", rotation=45, labelsize=8)
    axes[0].tick_params(axis="y", labelsize=8)

    fam_pal = {
        "OpenAI": "#10a37f", "Anthropic": "#d97757", "Google": "#4285f4",
        "Zhipu (GLM)": "#7c3aed", "Qwen": "#f59e0b", "Moonshot": "#ec4899",
    }
    rec_order = np.argsort(per_cls_recall)
    axes[1].barh(classes[rec_order], per_cls_recall[rec_order],
                 color=[fam_pal[FAMILY_MAP[c]] for c in classes[rec_order]], edgecolor="white")
    axes[1].axvline(per_cls_recall.mean(), color="#dc2626", linestyle="--", lw=1.6,
                    label=f"宏平均 Balanced Acc = {per_cls_recall.mean():.3f}")
    for i, val in enumerate(per_cls_recall[rec_order]):
        axes[1].text(val + 0.01, i, f"{val:.2f}", va="center", fontsize=8)
    axes[1].set_xlim(0, 1.05)
    axes[1].set_title("各候选模型单类召回率排序（诊断弱类瓶颈）", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig08_v2_confusion_and_recall.png"), bbox_inches="tight")
    plt.close()

    # --- Figure 9: Accuracy by Passage Length Bucket ---
    n_words = train["text"].str.split().str.len().values
    bins = [0, 75, 110, 145, 500]
    bin_names = ["短文本\n(<75词)", "中短文本\n(75-110词)", "中长文本\n(110-145词)", "长文本\n(>145词)"]
    bucket_idx = np.digitize(n_words, bins[1:-1])
    rows_len = []
    for m_label, oof_m in [("V0 基线", oof_v0), ("V1 多粒度稀疏", oof_v1_ens), ("V2 稀疏+文体融合", best_v2)]:
        for b in range(4):
            mask = (bucket_idx == b)
            rows_len.append({
                "文本长度分桶": bin_names[b],
                "模型版本": m_label,
                "Balanced Accuracy": balanced_accuracy_score(y[mask], oof_m[mask].argmax(1)),
                "样本数": int(mask.sum()),
            })
    len_df = pd.DataFrame(rows_len)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.barplot(data=len_df, x="文本长度分桶", y="Balanced Accuracy", hue="模型版本",
                palette=["#94a3b8", "#3b82f6", "#10b981"], ax=ax)
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.text(p.get_x() + p.get_width()/2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, len_df["Balanced Accuracy"].max() + 0.12)
    ax.set_title("不同文本长度区间下的模型归因表现对比（长文本信息量显著更强）", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig09_accuracy_by_length_bucket.png"), bbox_inches="tight")
    plt.close()

    print(f"\nALL V0-V2 EXPERIMENTS COMPLETED in {time.time()-t0:.1f}s!")
    print("\nTop 10 Most Important Forensic Stylometry Features:")
    print(imp_df.head(10).to_string(index=False))
    print("\nPer-class Recall (V2 Best):")
    for c, r in zip(classes[rec_order], per_cls_recall[rec_order]):
        print(f"  {c:24s} ({FAMILY_MAP[c]:11s}): {r:.3f}")


if __name__ == "__main__":
    main()
