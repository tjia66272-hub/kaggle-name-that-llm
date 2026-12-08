#!/usr/bin/env python3
"""
=============================================================================
Teammate B — Name That LLM | Two-Stage 5-Fold Bidirectional Encoder Trainer
=============================================================================
Architectural Diversity Partner to Teammate A's Causal Qwen3-8B QLoRA!
Trains TWO genuinely orthogonal bidirectional encoder families on TODAY'S
385k route-checked corpora (2026-12-08 OpenPool v20 + 24k CC0 Claude + 13k All-18),
followed by Stage-2 5-Fold StratifiedGroupKFold(prompt_id) on train.csv.

Key Domain Innovation (Typography-Preserving Tokenization):
  DeBERTa-v3's SentencePiece tokenizer can collapse/normalize curly quotes and
  spaced vs tight em-dashes — destroying our Chapter-1 forensic invariants!
  We explicitly inject dedicated forensic special tokens ([EM_SPACED], [EM_TIGHT],
  [EN_DASH], [CURLY_DQ_L], [CURLY_DQ_R], [CURLY_SQ_L], [CURLY_SQ_R], [ELLIPSIS])
  so bidirectional self-attention sees every Unicode fingerprint losslessly!

Toggle `MODEL_CHOICE` below to run BOTH models sequentially (or in 2 runs):
  - Run 1 (Priority): MODEL_CHOICE = "deberta-v3-large"  (~2.2h total on Dual-T4)
  - Run 2 (Bonus):    MODEL_CHOICE = "roberta-large"     (~1.8h total on Dual-T4, native byte-BPE!)

Kaggle Notebook Settings:
  - Accelerator: GPU T4 x2 (Dual Tesla T4)
  - Internet: ON (downloads ungated HuggingFace DeBERTa-v3-large / RoBERTa-large)
  - Attached Inputs:
      1. Competition: name-that-llm
      2. Dataset:     crtproduction/name-that-llm-open-pool
      3. Dataset:     kaanefekeles/ntl-claude-api-generations
      4. Dataset:     alisheryusufov/name-that-llm-13k-api-responses-with-provenance
"""
import gc
import glob
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# ======================== SWITCH MODEL HERE ========================
MODEL_CHOICE = "deberta-v3-large"  # Options: "deberta-v3-large" or "roberta-large"

MODEL_REGISTRY = {
    "deberta-v3-large": {
        "hf_name": "microsoft/deberta-v3-large",
        "out_dir": "/kaggle/working/teamB_deberta_v3_large_v20",
        "stage1_lr": 1.5e-5,
        "stage2_lr": 8.0e-6,
        "bs": 8,
        "grad_accum": 4,
        "inject_typo_tokens": True,   # Critical for SentencePiece!
    },
    "roberta-large": {
        "hf_name": "FacebookAI/roberta-large",
        "out_dir": "/kaggle/working/teamB_roberta_large_v20",
        "stage1_lr": 1.5e-5,
        "stage2_lr": 8.0e-6,
        "bs": 8,
        "grad_accum": 4,
        "inject_typo_tokens": False,  # RoBERTa byte-level BPE preserves Unicode natively
    },
}

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
LABEL2ID = {c: i for i, c in enumerate(LABELS)}
NUM_CLASSES = len(LABELS)

CFG = dict(
    max_len=448,
    stage1_max_per_class=2000,   # Up to 36,000 balanced passages
    stage1_epochs=2,
    stage2_epochs=5,
    llrd=0.92,                   # Layer-wise learning rate decay
    label_smoothing=0.05,
    weight_decay=0.01,
    seed=108,
)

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
    # Replace high-signal Unicode typography with lossless special tokens for SentencePiece
    t = re.sub(r"\s\u2014\s", " [EM_SPACED] ", t)
    t = re.sub(r"(\S)\u2014(\S)", r"\1 [EM_TIGHT] \2", t)
    t = t.replace("\u2014", " [EM_OTHER] ")
    t = t.replace("\u2013", " [EN_DASH] ")
    t = t.replace("\u201c", " [CURLY_DQ_L] ").replace("\u201d", " [CURLY_DQ_R] ")
    t = t.replace("\u2018", " [CURLY_SQ_L] ").replace("\u2019", " [CURLY_SQ_R] ")
    t = t.replace("\u2026", " [ELLIPSIS] ")
    return t


def find_file(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[0]
    return None


def prepare_datasets(work_dir: str, inject_typo: bool):
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold

    os.makedirs(work_dir, exist_ok=True)
    tr_path = find_file([
        "/kaggle/input/competitions/name-that-llm/train.csv",
        "/kaggle/input/name-that-llm/train.csv",
    ])
    assert tr_path is not None, "Attach competition dataset 'name-that-llm'!"
    train = pd.read_csv(tr_path)
    train["raw_text"] = train["text"].fillna("").astype(str)
    train["text"] = train["raw_text"].map(lambda x: preserve_forensic_typography(x, inject_typo))
    train["label"] = train["model"].map(LABEL2ID).astype(int)

    # Exact deterministic 5-Fold StratifiedGroupKFold(prompt_id) identical to Teammate A & Team Leader!
    sgkf = StratifiedGroupKFold(n_splits=5)
    train["fold"] = -1
    for fold, (_, va_idx) in enumerate(sgkf.split(train, train["label"].values, train["prompt_id"].values)):
        train.loc[va_idx, "fold"] = fold
    train.to_parquet(os.path.join(work_dir, "train_folds.parquet"), index=False)

    train_raw_set = set(train["raw_text"].str.strip())
    ext_parts = []

    op_path = find_file(["/kaggle/input/**/ntl_open_pool.parquet"])
    if op_path:
        d = pd.read_parquet(op_path, columns=["model", "text"])
        ext_parts.append(d[d["model"].isin(LABEL2ID)].copy())
        print(f"[Data] OpenPool v20: {len(ext_parts[-1]):,}", flush=True)

    cl_path = find_file(["/kaggle/input/**/claude_generations.parquet"])
    if cl_path:
        d = pd.read_parquet(cl_path, columns=["model", "text", "prompt_type"])
        d = d[(d["prompt_type"] == "new_prompt") & (d["model"].isin(LABEL2ID))][["model", "text"]].copy()
        ext_parts.append(d)
        print(f"[Data] Claude-24k (new_prompt): {len(d):,}", flush=True)

    a18_path = find_file(["/kaggle/input/**/train_competition_format.csv"])
    if a18_path:
        d = pd.read_csv(a18_path, usecols=["model", "text"])
        ext_parts.append(d[d["model"].isin(LABEL2ID)].copy())
        print(f"[Data] All18-13k: {len(ext_parts[-1]):,}", flush=True)

    assert ext_parts, "Attach external datasets (open-pool / claude24k / all18)!"
    ext = pd.concat(ext_parts, ignore_index=True)
    ext["raw_text"] = ext["text"].fillna("").astype(str).str.strip()
    wc = ext["raw_text"].str.split().str.len()
    ext = ext[wc.between(30, 300) & (~ext["raw_text"].isin(train_raw_set))].drop_duplicates(subset=["raw_text"]).copy()

    cap = CFG["stage1_max_per_class"]
    ext_bal = (
        ext.groupby("model", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), cap), random_state=CFG["seed"]))
        .sample(frac=1.0, random_state=CFG["seed"])
        .reset_index(drop=True)
    )
    ext_bal["text"] = ext_bal["raw_text"].map(lambda x: preserve_forensic_typography(x, inject_typo))
    ext_bal["label"] = ext_bal["model"].map(LABEL2ID).astype(int)
    ext_bal[["text", "model", "label"]].to_parquet(os.path.join(work_dir, "stage1_ext_balanced.parquet"), index=False)
    print(f"[Data] Balanced Stage-1 corpus ready: {len(ext_bal):,} rows", flush=True)


def build_encoder_model(hf_name, inject_typo, ckpt_path=None, device="cuda:0"):
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_name, use_fast=True)
    if inject_typo:
        tok.add_special_tokens({"additional_special_tokens": TYPO_SPECIAL_TOKENS})

    cfg = AutoConfig.from_pretrained(hf_name, output_hidden_states=True)
    cfg.hidden_dropout_prob = 0.1
    cfg.attention_probs_dropout_prob = 0.1
    encoder = AutoModel.from_pretrained(hf_name, config=cfg)
    if inject_typo:
        encoder.resize_token_embeddings(len(tok))
    encoder.gradient_checkpointing_enable()

    class ForensicEncoderClassifier(nn.Module):
        def __init__(self, enc, h_dim, n_cls):
            super().__init__()
            self.encoder = enc
            self.layer_weights = nn.Parameter(torch.zeros(4))
            self.attn_pool = nn.Sequential(
                nn.Linear(h_dim, h_dim // 4),
                nn.Tanh(),
                nn.Linear(h_dim // 4, 1),
            )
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

            feat = self.norm(torch.cat([cls_p, mean_p, attn_p], dim=-1))
            return sum(self.fc(dp(feat)) for dp in self.dropouts) / len(self.dropouts)

    model = ForensicEncoderClassifier(encoder, cfg.hidden_size, NUM_CLASSES).to(device)
    if ckpt_path and os.path.isfile(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return model, tok


def get_llrd_param_groups(model, base_lr, head_lr, wd, llrd):
    """Layer-wise Learning Rate Decay for DeBERTa-v3 / RoBERTa stability."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "norm.weight", "norm.bias")
    groups = []
    # Head parameters at 3x base_lr
    head_params = [(n, p) for n, p in model.named_parameters() if not n.startswith("encoder.")]
    groups.append({"params": [p for n, p in head_params if not any(nd in n for nd in no_decay)], "lr": head_lr, "weight_decay": wd})
    groups.append({"params": [p for n, p in head_params if any(nd in n for nd in no_decay)], "lr": head_lr, "weight_decay": 0.0})

    # Encoder layers with exponential decay
    n_layers = getattr(model.encoder.config, "num_hidden_layers", 24)
    for name, param in model.encoder.named_parameters():
        if not param.requires_grad:
            continue
        m = re.search(r"layer\.(\d+)\.", name)
        if m:
            layer_idx = int(m.group(1))
            lr = base_lr * (llrd ** (n_layers - 1 - layer_idx))
        elif "embeddings" in name:
            lr = base_lr * (llrd ** n_layers)
        else:
            lr = base_lr
        cur_wd = 0.0 if any(nd in name for nd in no_decay) else wd
        groups.append({"params": [param], "lr": lr, "weight_decay": cur_wd})
    return groups


def make_loader(texts, labels, tok, max_len, bs, shuffle=False):
    import torch
    from torch.utils.data import Dataset, DataLoader

    class DS(Dataset):
        def __init__(self, txts, lbls):
            self.txts = list(txts)
            self.lbls = None if lbls is None else list(lbls)

        def __len__(self):
            return len(self.txts)

        def __getitem__(self, idx):
            return self.txts[idx], (-1 if self.lbls is None else int(self.lbls[idx]))

    def collate(batch):
        enc = tok([b[0] for b in batch], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], torch.tensor([b[1] for b in batch], dtype=torch.long)

    return DataLoader(DS(texts, labels), batch_size=bs, shuffle=shuffle, num_workers=2, pin_memory=True, collate_fn=collate)


def run_stage1(spec, work_dir):
    import pandas as pd
    import torch
    import torch.nn as nn
    from transformers import get_cosine_schedule_with_warmup

    s1_ckpt = os.path.join(work_dir, "stage1_weights.pt")
    if os.path.isfile(s1_ckpt):
        print("[Stage 1] Reusing existing checkpoint:", s1_ckpt, flush=True)
        return s1_ckpt

    df_ext = pd.read_parquet(os.path.join(work_dir, "stage1_ext_balanced.parquet"))
    device = "cuda:0"
    torch.manual_seed(CFG["seed"])
    model, tok = build_encoder_model(spec["hf_name"], spec["inject_typo_tokens"], device=device)
    tok.save_pretrained(os.path.join(work_dir, "tokenizer"))

    # Use DataParallel if 2 GPUs available for ~1.8x faster Stage 1!
    use_dp = torch.cuda.device_count() >= 2
    bs = spec["bs"] * (2 if use_dp else 1)
    grad_accum = max(1, spec["grad_accum"] // (2 if use_dp else 1))
    loader = make_loader(df_ext["text"], df_ext["label"], tok, CFG["max_len"], bs, shuffle=True)

    param_groups = get_llrd_param_groups(model, spec["stage1_lr"], spec["stage1_lr"] * 3.0, CFG["weight_decay"], CFG["llrd"])
    opt = torch.optim.AdamW(param_groups)
    total_steps = math.ceil(len(loader) / grad_accum) * CFG["stage1_epochs"]
    sched = get_cosine_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)
    crit = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    scaler = torch.cuda.amp.GradScaler()

    train_model = nn.DataParallel(model) if use_dp else model
    print(f"[Stage 1] {spec['hf_name']} on {len(df_ext):,} balanced texts (DP={use_dp}, steps={total_steps})...", flush=True)
    t0 = time.time()
    train_model.train()
    opt.zero_grad()
    step = 0
    for ep in range(1, CFG["stage1_epochs"] + 1):
        ep_loss = 0.0
        for bi, (ids, mask, y) in enumerate(loader, 1):
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                logits = train_model(ids, mask)
                loss = crit(logits, y) / grad_accum
            scaler.scale(loss).backward()
            ep_loss += loss.item() * grad_accum
            if bi % grad_accum == 0 or bi == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
                step += 1
                if step % 150 == 0 or step == total_steps:
                    print(f"  [S1 ep={ep} step={step}/{total_steps}] loss={ep_loss/bi:.4f} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    torch.save(model.state_dict(), s1_ckpt)
    del train_model, model, opt, sched, scaler
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Stage 1] Completed in {(time.time()-t0)/60:.1f}m -> {s1_ckpt}", flush=True)
    return s1_ckpt


def train_single_fold(fold: int, gpu_id: int, spec: dict, s1_ckpt: str, work_dir: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from scipy.special import softmax
    from sklearn.metrics import balanced_accuracy_score, log_loss
    from transformers import get_cosine_schedule_with_warmup

    fold_dir = os.path.join(work_dir, f"fold{fold}")
    os.makedirs(fold_dir, exist_ok=True)
    train = pd.read_parquet(os.path.join(work_dir, "train_folds.parquet"))
    tr_df = train[train["fold"] != fold].reset_index(drop=True)
    va_df = train[train["fold"] == fold].reset_index(drop=True)

    device = "cuda:0"
    torch.manual_seed(CFG["seed"] + fold)
    model, tok = build_encoder_model(spec["hf_name"], spec["inject_typo_tokens"], ckpt_path=s1_ckpt, device=device)

    tr_loader = make_loader(tr_df["text"], tr_df["label"], tok, CFG["max_len"], spec["bs"], shuffle=True)
    va_loader = make_loader(va_df["text"], va_df["label"], tok, CFG["max_len"], spec["bs"] * 2, shuffle=False)

    param_groups = get_llrd_param_groups(model, spec["stage2_lr"], spec["stage2_lr"] * 3.0, CFG["weight_decay"], CFG["llrd"])
    opt = torch.optim.AdamW(param_groups)
    grad_accum = 2
    total_steps = math.ceil(len(tr_loader) / grad_accum) * CFG["stage2_epochs"]
    sched = get_cosine_schedule_with_warmup(opt, int(0.10 * total_steps), total_steps)
    crit = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    scaler = torch.cuda.amp.GradScaler()

    best_bal = -1.0
    best_logits = None
    t0 = time.time()

    for ep in range(1, CFG["stage2_epochs"] + 1):
        model.train()
        opt.zero_grad()
        tr_loss = 0.0
        for bi, (ids, mask, y) in enumerate(tr_loader, 1):
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                logits = model(ids, mask)
                loss = crit(logits, y) / grad_accum
            scaler.scale(loss).backward()
            tr_loss += loss.item() * grad_accum
            if bi % grad_accum == 0 or bi == len(tr_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for ids, mask, _ in va_loader:
                ids, mask = ids.to(device), mask.to(device)
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    val_preds.append(model(ids, mask).float().cpu().numpy())
        val_logits = np.vstack(val_preds)
        y_va = va_df["label"].values
        bal = balanced_accuracy_score(y_va, val_logits.argmax(1))
        ll = log_loss(y_va, np.clip(softmax(val_logits, axis=1), 1e-7, 1.0))
        print(f"  [GPU{gpu_id} Fold {fold} Ep {ep}/{CFG['stage2_epochs']}] loss={tr_loss/len(tr_loader):.4f} | BalAcc={bal:.4f} | LogLoss={ll:.4f} ({(time.time()-t0)/60:.1f}m)", flush=True)

        if bal > best_bal:
            best_bal = bal
            best_logits = val_logits
            # Save fp16 state_dict to cut dataset size in half (~850 MB/fold)
            fp16_state = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
            torch.save(fp16_state, os.path.join(fold_dir, "model_fp16.pt"))

    np.save(os.path.join(fold_dir, "val_logits.npy"), best_logits)
    del model, opt, sched, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return fold, float(best_bal)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["all", "prep", "stage1", "fold", "assemble"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    args, _ = ap.parse_known_args()

    spec = MODEL_REGISTRY[MODEL_CHOICE]
    out_dir = spec["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    if args.mode == "prep":
        prepare_datasets(out_dir, spec["inject_typo_tokens"])
        return
    if args.mode == "stage1":
        run_stage1(spec, out_dir)
        return
    if args.mode == "fold":
        s1_ckpt = os.path.join(out_dir, "stage1_weights.pt")
        fold, score = train_single_fold(args.fold, args.gpu, spec, s1_ckpt, out_dir)
        Path(os.path.join(out_dir, f"fold{fold}", "score.txt")).write_text(f"{score:.6f}")
        return
    if args.mode == "assemble":
        import numpy as np
        import pandas as pd
        from scipy.special import softmax
        from sklearn.metrics import balanced_accuracy_score, log_loss
        from transformers import AutoConfig

        AutoConfig.from_pretrained(spec["hf_name"]).save_pretrained(os.path.join(out_dir, "hf_config"))
        s1_ckpt = os.path.join(out_dir, "stage1_weights.pt")
        if os.path.isfile(s1_ckpt):
            os.remove(s1_ckpt)

        train = pd.read_parquet(os.path.join(out_dir, "train_folds.parquet"))
        oof_logits = np.zeros((len(train), NUM_CLASSES), dtype=np.float32)
        fold_scores = {}
        for f in range(5):
            va_idx = np.where(train["fold"].values == f)[0]
            oof_logits[va_idx] = np.load(os.path.join(out_dir, f"fold{f}", "val_logits.npy"))
            sf = os.path.join(out_dir, f"fold{f}", "score.txt")
            fold_scores[f"fold{f}"] = round(float(Path(sf).read_text().strip()), 5) if os.path.isfile(sf) else 0.0

        y_all = train["label"].values
        oof_probs = softmax(oof_logits, axis=1)
        full_bal = float(balanced_accuracy_score(y_all, oof_probs.argmax(1)))
        full_ll = float(log_loss(y_all, np.clip(oof_probs, 1e-7, 1.0)))
        np.save(os.path.join(out_dir, "oof_logits.npy"), oof_logits)

        metrics = {
            "model_family": f"teammateB_{MODEL_CHOICE}_2stage_v20",
            "hf_name": spec["hf_name"],
            "inject_typo_tokens": spec["inject_typo_tokens"],
            "labels": LABELS,
            "fold_balanced_acc": fold_scores,
            "oof_balanced_accuracy": round(full_bal, 5),
            "oof_log_loss": round(full_ll, 5),
        }
        with open(os.path.join(out_dir, "oof_metrics.json"), "w", encoding="utf-8") as fp:
            json.dump(metrics, fp, indent=2)
        print("\n" + "=" * 70)
        print(f"TEAMMATE B ({MODEL_CHOICE}) DONE! 5-Fold GroupKFold OOF BalAcc = {full_bal:.5f} | LogLoss = {full_ll:.5f}")
        print(f"Artifacts ready in: {out_dir} (Publish this folder as a Kaggle Dataset!)")
        print("=" * 70)
        return

    # mode == "all": Clean subprocess orchestration (zero CUDA fork bugs, full VRAM reset between stages!)
    import torch
    t_start = time.time()
    n_gpus = torch.cuda.device_count()
    script_path = os.path.abspath(__file__)
    print(f"=== Teammate B: {MODEL_CHOICE} Two-Stage 5-Fold | GPUs={n_gpus} | TypoTokens={spec['inject_typo_tokens']} ===", flush=True)

    subprocess.check_call([sys.executable, script_path, "--mode", "prep"])
    subprocess.check_call([sys.executable, script_path, "--mode", "stage1"])

    if n_gpus >= 2:
        for pair in [(0, 1), (2, 3), (4,)]:
            procs = [
                subprocess.Popen([sys.executable, script_path, "--mode", "fold", "--fold", str(f), "--gpu", str(i)])
                for i, f in enumerate(pair)
            ]
            codes = [p.wait() for p in procs]
            assert all(c == 0 for c in codes), f"Fold pair {pair} failed with exit codes {codes}"
    else:
        for f in range(5):
            subprocess.check_call([sys.executable, script_path, "--mode", "fold", "--fold", str(f), "--gpu", "0"])

    subprocess.check_call([sys.executable, script_path, "--mode", "assemble"])
    print(f"Total wall-clock elapsed: {(time.time() - t_start)/60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
