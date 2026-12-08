#!/usr/bin/env python3
"""
Team OOF Fusion & V9 Stage-1 Logit Injection Utility
----------------------------------------------------
1. Offline OOF Verification (local D: drive):
   Run `python optimize_and_fuse_v9.py --oof-a <path> --oof-b1 <path> --oof-b2 <path>`
   to compute exact 5-Fold StratifiedGroupKFold(prompt_id) Balanced Accuracy,
   LogLoss, optimal temperature & blend weights across all team models!

2. Kaggle Offline V9 Inference Drop-In (runs in ~4-6 min between Stage 1 and Stage 2):
   Loads Teammate A (Qwen3-8B QLoRA 5-fold) + Teammate B (DeBERTa-v3-large / RoBERTa-large 5-fold),
   computes temperature-calibrated log-probabilities on test.csv, and blends them cleanly into
   `/kaggle/working/final-logits.npz` BEFORE Stage-2 (`--pack` + Curly-Free GLM Queue) runs!
"""
import argparse
import json
import os
import re
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.metrics import balanced_accuracy_score, log_loss, confusion_matrix

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
LABEL2ID = {c: i for i, c in enumerate(LABELS)}

TYPO_SPECIAL_TOKENS = [
    "[EM_SPACED]", "[EM_TIGHT]", "[EM_OTHER]", "[EN_DASH]",
    "[CURLY_DQ_L]", "[CURLY_DQ_R]", "[CURLY_SQ_L]", "[CURLY_SQ_R]", "[ELLIPSIS]",
]


def preserve_forensic_typography(text: str, inject: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    t = re.sub(r"^\*\*(.*)\*\*$", r"\1", text.strip(), flags=re.DOTALL).strip()
    if not inject:
        return t
    t = re.sub(r"\s\u2014\s", " [EM_SPACED] ", t)
    t = re.sub(r"(\S)\u2014(\S)", r"\1 [EM_TIGHT] \2", t)
    t = t.replace("\u2014", " [EM_OTHER] ").replace("\u2013", " [EN_DASH] ")
    t = t.replace("\u201c", " [CURLY_DQ_L] ").replace("\u201d", " [CURLY_DQ_R] ")
    t = t.replace("\u2018", " [CURLY_SQ_L] ").replace("\u2019", " [CURLY_SQ_R] ")
    t = t.replace("\u2026", " [ELLIPSIS] ")
    return t


def calibrate_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    res = minimize(
        lambda t: log_loss(y, np.clip(softmax(logits / max(t[0], 0.05), axis=1), 1e-7, 1.0)),
        x0=[1.0],
        bounds=[(0.2, 5.0)],
        method="L-BFGS-B",
    )
    return float(res.x[0])


def run_oof_blend_analysis(train_csv: str, oof_paths: dict):
    tr = pd.read_csv(train_csv)
    y = tr["model"].map(LABEL2ID).values
    cal_logps = {}
    temps = {}
    print("=== Individual Team Model 5-Fold GroupKFold OOF ===")
    for name, path in oof_paths.items():
        z = np.load(path).astype(np.float64)
        t = calibrate_temperature(z, y)
        lp = log_softmax(z / t, axis=1)
        bal = balanced_accuracy_score(y, lp.argmax(1))
        ll = log_loss(y, np.clip(np.exp(lp), 1e-7, 1.0))
        temps[name] = round(t, 4)
        cal_logps[name] = lp
        print(f"  [{name:26s}] BalAcc={bal:.5f} | CalLogLoss={ll:.5f} | Temp={t:.3f}")

    names = list(cal_logps.keys())
    if len(names) < 2:
        return

    mats = [cal_logps[n] for n in names]

    def loss_fn(raw_w):
        w = softmax(raw_w)
        z = sum(wi * mi for wi, mi in zip(w, mats))
        return log_loss(y, np.clip(softmax(z, axis=1), 1e-7, 1.0))

    res = minimize(loss_fn, np.zeros(len(names)), method="Nelder-Mead")
    w_opt = softmax(res.x)
    z_blend = sum(wi * mi for wi, mi in zip(w_opt, mats))
    p_blend = softmax(z_blend, axis=1)
    bal_b = balanced_accuracy_score(y, p_blend.argmax(1))
    ll_b = log_loss(y, np.clip(p_blend, 1e-7, 1.0))

    print("\n=== Optimal Team Ensemble (Temperature-Calibrated Log-Pool) ===")
    for n, wi in zip(names, w_opt):
        print(f"  Weight {n:26s}: {wi:.4f} (T={temps[n]})")
    print(f"  >>> ENSEMBLE 5-Fold BalAcc = {bal_b:.5f} | LogLoss = {ll_b:.5f}")

    rec = np.diag(confusion_matrix(y, p_blend.argmax(1), normalize="true"))
    print("\n  Per-class Recall (weakest first):")
    for idx in np.argsort(rec):
        print(f"    {LABELS[idx]:24s}: {rec[idx]:.3f}")


def infer_teammateB_offline(asset_dir: str, texts: list, batch_size: int = 32) -> np.ndarray:
    """Offline 5-fold inference for Teammate B (DeBERTa-v3-large / RoBERTa-large) — ~45s on T4!"""
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    meta = json.load(open(os.path.join(asset_dir, "oof_metrics.json"), encoding="utf-8"))
    inject = bool(meta.get("inject_typo_tokens", False))
    proc_texts = [preserve_forensic_typography(t, inject) for t in texts]

    tok = AutoTokenizer.from_pretrained(os.path.join(asset_dir, "tokenizer"), use_fast=True)
    cfg = AutoConfig.from_pretrained(os.path.join(asset_dir, "hf_config"), output_hidden_states=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    class ForensicEncoderClassifier(nn.Module):
        def __init__(self, enc, h_dim, n_cls):
            super().__init__()
            self.encoder = enc
            self.layer_weights = nn.Parameter(torch.zeros(4))
            self.attn_pool = nn.Sequential(nn.Linear(h_dim, h_dim // 4), nn.Tanh(), nn.Linear(h_dim // 4, 1))
            self.norm = nn.LayerNorm(h_dim * 3)
            self.dropouts = nn.ModuleList([nn.Dropout(p) for p in [0.1, 0.2, 0.3, 0.4, 0.5]])
            self.fc = nn.Linear(h_dim * 3, n_cls)

        def forward(self, input_ids, attention_mask):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            hs = out.hidden_states[-4:]
            w = torch.softmax(self.layer_weights, dim=0)
            h = sum(w[i] * hs[i] for i in range(4))
            mask = attention_mask.unsqueeze(-1).float()
            cls_p = h[:, 0, :]
            mean_p = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            att = self.attn_pool(h).squeeze(-1).masked_fill(attention_mask == 0, -1e4)
            attn_p = (h * torch.softmax(att, dim=-1).unsqueeze(-1)).sum(dim=1)
            return self.fc(self.norm(torch.cat([cls_p, mean_p, attn_p], dim=-1)))

    enc = AutoModel.from_config(cfg)
    if inject:
        enc.resize_token_embeddings(len(tok))
    model = ForensicEncoderClassifier(enc, cfg.hidden_size, len(LABELS)).to(device)

    all_fold_logits = np.zeros((len(texts), len(LABELS)), dtype=np.float64)
    n_found = 0
    for f in range(5):
        ckpt = os.path.join(asset_dir, f"fold{f}", "model_fp16.pt")
        if not os.path.isfile(ckpt):
            continue
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict({k: v.float() for k, v in state.items()})
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(proc_texts), batch_size):
                enc_b = tok(proc_texts[i:i + batch_size], truncation=True, max_length=448, padding=True, return_tensors="pt")
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    logits = model(enc_b["input_ids"].to(device), enc_b["attention_mask"].to(device))
                preds.append(logits.float().cpu().numpy())
        all_fold_logits += log_softmax(np.vstack(preds), axis=1)
        n_found += 1
    assert n_found > 0, f"No fold checkpoints found in {asset_dir}"
    return all_fold_logits / n_found


def blend_into_final_logits(final_logits_path: str, extra_logps: list, extra_weights: list):
    """Inject team models cleanly into Stage-1 FINAL_LOGITS before Stage-2 GLM Likelihood!"""
    with np.load(final_logits_path, allow_pickle=False) as d:
        ids = d["ids"]
        labels = d["labels"].astype(str).tolist()
        base_z = log_softmax(d["logits"].astype(np.float64), axis=1)

    perm = [LABELS.index(c) for c in labels]
    total_extra_w = float(sum(extra_weights))
    assert 0.0 < total_extra_w < 0.8
    blended = (1.0 - total_extra_w) * base_z
    for lp, w in zip(extra_logps, extra_weights):
        blended += w * log_softmax(lp[:, perm], axis=1)
    blended = log_softmax(blended, axis=1)
    np.savez(final_logits_path, ids=ids, labels=np.asarray(labels), logits=blended.astype(np.float32))
    print(f"[V9 Fusion] Blended {len(extra_logps)} team models (total_w={total_extra_w:.2f}) into {final_logits_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default=r"D:\kaggle_name_that_llm\data\train.csv")
    ap.add_argument("--oof", action="append", default=[], help="name=path.npy pairs")
    args = ap.parse_args()
    if args.oof:
        mapping = dict(item.split("=", 1) for item in args.oof)
        run_oof_blend_analysis(args.train_csv, mapping)
    else:
        print("Ready! Example usage: python optimize_and_fuse_v9.py --oof qwen3_8b=oof_a.npy --oof deberta=oof_b.npy")
