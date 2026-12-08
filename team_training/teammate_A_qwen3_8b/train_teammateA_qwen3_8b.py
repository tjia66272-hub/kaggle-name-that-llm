#!/usr/bin/env python3
"""
=============================================================================
Teammate A — Name That LLM | Two-Stage 5-Fold Qwen3-8B QLoRA Trainer (Dual-T4)
=============================================================================
Target: Break 0.74+ (Top 1%) by training a fresh 5-Fold Decoder-Only QLoRA
backbone on TODAY'S 385k route-checked corpora (2026-12-08 OpenPool v20 +
24k CC0 Claude + 13k All-18), followed by Stage-2 5-Fold StratifiedGroupKFold
fine-tuning on official train.csv (100% aligned with team folds).

Kaggle Notebook Settings:
  - Accelerator: GPU T4 x2 (Dual Tesla T4)
  - Internet: ON (for pip peft/bitsandbytes if needed; base Qwen3-8B mounted locally!)
  - Attached Inputs (add in Kaggle right sidebar):
      1. Competition: name-that-llm
      2. Model:       qwen-lm/qwen-3/Transformers/8b-base/1  (or 8b/1)
      3. Dataset:     crtproduction/name-that-llm-open-pool
      4. Dataset:     kaanefekeles/ntl-claude-api-generations
      5. Dataset:     alisheryusufov/name-that-llm-13k-api-responses-with-provenance

Estimated Runtime on Kaggle GPU T4 x2: ~3.5 - 4.5 hours (all 5 folds!)
Output Folder to publish as Kaggle Dataset: /kaggle/working/teamA_qwen3_8b_v20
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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Auto-install peft / bitsandbytes / accelerate if missing (training notebook has Internet ON)
def ensure_packages():
    for pkg, spec in [("peft", "peft>=0.13.0"), ("bitsandbytes", "bitsandbytes>=0.43.0"), ("accelerate", "accelerate>=0.34.0")]:
        try:
            __import__(pkg)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", spec])


LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
LABEL2ID = {c: i for i, c in enumerate(LABELS)}
NUM_CLASSES = len(LABELS)

# ======================== HYPERPARAMETERS ========================
CFG = dict(
    out_dir="/kaggle/working/teamA_qwen3_8b_v20",
    max_len=384,
    # Stage 1: Balanced clean external corpus pre-finetuning
    stage1_max_per_class=2000,   # 18 * 2000 = up to 36,000 balanced passages (~1.8h on T4)
    stage1_epochs=1,
    stage1_lr=2.0e-4,
    stage1_bs=4,
    stage1_grad_accum=8,         # effective batch = 32
    # Stage 2: Official train.csv 5-fold StratifiedGroupKFold(prompt_id)
    stage2_epochs=4,
    stage2_lr=8.0e-5,
    stage2_bs=4,
    stage2_grad_accum=4,         # effective batch = 16
    lora_r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    label_smoothing=0.05,
    weight_decay=0.01,
    seed=42,
)


def find_file(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[0]
    return None


def find_qwen_model_dir():
    cands = [
        "/kaggle/input/models/qwen-lm/qwen-3/transformers/8b-base/1",
        "/kaggle/input/qwen-3/transformers/8b-base/1",
        "/kaggle/input/models/qwen-lm/qwen-3/transformers/8b/1",
        "/kaggle/input/qwen-3/transformers/8b/1",
    ]
    for p in cands:
        if os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
            return p
    hits = sorted(glob.glob("/kaggle/input/**/qwen-3/**/config.json", recursive=True))
    if hits:
        return os.path.dirname(hits[0])
    # Fallback to HuggingFace Hub (ungated!)
    return "Qwen/Qwen3-8B-Base"


def clean_text(t: str) -> str:
    if not isinstance(t, str):
        return ""
    t = t.strip()
    t = re.sub(r"^\*\*(.*)\*\*$", r"\1", t, flags=re.DOTALL).strip()
    return t


def prepare_datasets(work_dir: str):
    """Build exact deterministic 5-fold train.csv + clean leakage-free Stage-1 external corpus."""
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold

    os.makedirs(work_dir, exist_ok=True)
    tr_path = find_file([
        "/kaggle/input/competitions/name-that-llm/train.csv",
        "/kaggle/input/name-that-llm/train.csv",
    ])
    assert tr_path is not None, "Attach competition dataset 'name-that-llm'!"
    train = pd.read_csv(tr_path)
    train["text"] = train["text"].fillna("").astype(str)
    train["label"] = train["model"].map(LABEL2ID).astype(int)

    # Exact deterministic 5-Fold StratifiedGroupKFold(prompt_id) aligned across ALL team members
    sgkf = StratifiedGroupKFold(n_splits=5)
    train["fold"] = -1
    for fold, (_, va_idx) in enumerate(sgkf.split(train, train["label"].values, train["prompt_id"].values)):
        train.loc[va_idx, "fold"] = fold
    assert (train["fold"] >= 0).all()
    train.to_parquet(os.path.join(work_dir, "train_folds.parquet"), index=False)

    train_texts = set(train["text"].str.strip())
    ext_parts = []

    # 1) 2026-12-08 OpenPool v20 (348k route-checked texts)
    op_path = find_file(["/kaggle/input/**/ntl_open_pool.parquet"])
    if op_path:
        df_op = pd.read_parquet(op_path, columns=["model", "text"])
        df_op = df_op[df_op["model"].isin(LABEL2ID)].copy()
        df_op["src"] = "openpool_v20"
        ext_parts.append(df_op)
        print(f"[Data] OpenPool v20 loaded: {len(df_op):,} rows", flush=True)

    # 2) 2026-12-06 CC0 24k Claude API generations (strictly drop train_prompt_replay!)
    cl_path = find_file(["/kaggle/input/**/claude_generations.parquet"])
    if cl_path:
        df_cl = pd.read_parquet(cl_path, columns=["model", "text", "prompt_type"])
        df_cl = df_cl[(df_cl["prompt_type"] == "new_prompt") & (df_cl["model"].isin(LABEL2ID))].copy()
        df_cl["src"] = "claude24k"
        ext_parts.append(df_cl[["model", "text", "src"]])
        print(f"[Data] Claude-24k (new_prompt only) loaded: {len(df_cl):,} rows", flush=True)

    # 3) 2026-12-07 CC BY 4.0 13k All-18 API responses
    a18_path = find_file(["/kaggle/input/**/train_competition_format.csv"])
    if a18_path:
        df_a18 = pd.read_csv(a18_path, usecols=["model", "text"])
        df_a18 = df_a18[df_a18["model"].isin(LABEL2ID)].copy()
        df_a18["src"] = "all18_13k"
        ext_parts.append(df_a18)
        print(f"[Data] All18-13k loaded: {len(df_a18):,} rows", flush=True)

    assert ext_parts, "Attach at least one external dataset (open-pool / claude24k / all18)!"
    ext = pd.concat(ext_parts, ignore_index=True)
    ext["text"] = ext["text"].fillna("").astype(str).map(clean_text)
    wc = ext["text"].str.split().str.len()
    ext = ext[wc.between(30, 300) & (~ext["text"].isin(train_texts))].drop_duplicates(subset=["text"]).copy()

    # Balanced cap per class so all 18 classes contribute equally to Stage 1
    cap = CFG["stage1_max_per_class"]
    ext_bal = (
        ext.groupby("model", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), cap), random_state=CFG["seed"]))
        .sample(frac=1.0, random_state=CFG["seed"])
        .reset_index(drop=True)
    )
    ext_bal["label"] = ext_bal["model"].map(LABEL2ID).astype(int)
    ext_bal.to_parquet(os.path.join(work_dir, "stage1_ext_balanced.parquet"), index=False)
    print(f"[Data] Stage-1 balanced clean corpus ready: {len(ext_bal):,} rows across {ext_bal['model'].nunique()} classes", flush=True)
    print(ext_bal["model"].value_counts().sort_index().to_string(), flush=True)


# ===================== CUSTOM MULTI-LAYER ATTENTION HEAD =====================
def build_model_and_tokenizer(model_path, lora_adapter_path=None, head_path=None, device="cuda:0"):
    import torch
    import torch.nn as nn
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModel.from_pretrained(
        model_path,
        quantization_config=bnb_cfg,
        device_map={"": device},
        trust_remote_code=True,
        output_hidden_states=True,
    )
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)

    if lora_adapter_path and os.path.isdir(lora_adapter_path):
        backbone = PeftModel.from_pretrained(base, lora_adapter_path, is_trainable=True)
    else:
        lcfg = LoraConfig(
            r=CFG["lora_r"],
            lora_alpha=CFG["lora_alpha"],
            lora_dropout=CFG["lora_dropout"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        backbone = get_peft_model(base, lcfg)

    hidden_size = base.config.hidden_size

    class Last4AttnClassifier(nn.Module):
        def __init__(self, backbone_model, h_dim, n_cls):
            super().__init__()
            self.backbone = backbone_model
            self.layer_weights = nn.Parameter(torch.zeros(4))
            self.attn_pool = nn.Sequential(
                nn.Linear(h_dim, h_dim // 4),
                nn.Tanh(),
                nn.Linear(h_dim // 4, 1),
            )
            self.norm = nn.LayerNorm(h_dim * 2)
            self.dropouts = nn.ModuleList([nn.Dropout(p) for p in [0.1, 0.2, 0.3, 0.4, 0.5]])
            self.fc = nn.Linear(h_dim * 2, n_cls)

        def forward(self, input_ids, attention_mask):
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            hs = out.hidden_states[-4:]
            w = torch.softmax(self.layer_weights, dim=0)
            h = sum(w[i] * hs[i].float() for i in range(4))  # (B, T, H)

            mask = attention_mask.unsqueeze(-1).float()
            # Masked mean pooling
            mean_p = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            # Masked attention pooling
            att = self.attn_pool(h).squeeze(-1)
            att = att.masked_fill(attention_mask == 0, -1e4)
            att_w = torch.softmax(att, dim=-1).unsqueeze(-1)
            attn_p = (h * att_w).sum(dim=1)

            feat = self.norm(torch.cat([mean_p, attn_p], dim=-1))
            logits = sum(self.fc(dp(feat)) for dp in self.dropouts) / len(self.dropouts)
            return logits

        def save_head(self, path):
            state = {
                "layer_weights": self.layer_weights.detach().cpu(),
                "attn_pool": self.attn_pool.state_dict(),
                "norm": self.norm.state_dict(),
                "fc": self.fc.state_dict(),
            }
            torch.save(state, path)

        def load_head(self, path, map_location="cpu"):
            state = torch.load(path, map_location=map_location, weights_only=True)
            self.layer_weights.data.copy_(state["layer_weights"])
            self.attn_pool.load_state_dict(state["attn_pool"])
            self.norm.load_state_dict(state["norm"])
            self.fc.load_state_dict(state["fc"])

    model = Last4AttnClassifier(backbone, hidden_size, NUM_CLASSES)
    model.layer_weights.data = model.layer_weights.data.to(device)
    model.attn_pool.to(device)
    model.norm.to(device)
    model.fc.to(device)
    if head_path and os.path.isfile(head_path):
        model.load_head(head_path, map_location=device)
    return model, tok


def make_loader(texts, labels, tok, max_len, bs, shuffle=False):
    import torch
    from torch.utils.data import Dataset, DataLoader

    class TextDS(Dataset):
        def __init__(self, txts, lbls):
            self.txts = list(txts)
            self.lbls = None if lbls is None else list(lbls)

        def __len__(self):
            return len(self.txts)

        def __getitem__(self, idx):
            return self.txts[idx], (-1 if self.lbls is None else int(self.lbls[idx]))

    def collate(batch):
        txts = [b[0] for b in batch]
        lbls = torch.tensor([b[1] for b in batch], dtype=torch.long)
        enc = tok(txts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], lbls

    return DataLoader(TextDS(texts, labels), batch_size=bs, shuffle=shuffle, num_workers=2, pin_memory=True, collate_fn=collate)


def run_stage1(model_path, work_dir):
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from transformers import get_cosine_schedule_with_warmup

    s1_dir = os.path.join(work_dir, "stage1_ckpt")
    if os.path.isfile(os.path.join(s1_dir, "DONE.flag")):
        print("[Stage 1] Already completed, reusing checkpoint.", flush=True)
        return s1_dir

    os.makedirs(s1_dir, exist_ok=True)
    df_ext = pd.read_parquet(os.path.join(work_dir, "stage1_ext_balanced.parquet"))
    device = "cuda:0"
    torch.manual_seed(CFG["seed"])
    model, tok = build_model_and_tokenizer(model_path, device=device)

    loader = make_loader(df_ext["text"], df_ext["label"], tok, CFG["max_len"], CFG["stage1_bs"], shuffle=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CFG["stage1_lr"], weight_decay=CFG["weight_decay"])
    total_steps = math.ceil(len(loader) / CFG["stage1_grad_accum"]) * CFG["stage1_epochs"]
    sched = get_cosine_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)
    crit = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    scaler = torch.cuda.amp.GradScaler()

    print(f"[Stage 1] Starting pre-finetuning on {len(df_ext):,} balanced external texts ({total_steps} steps)...", flush=True)
    t0 = time.time()
    model.train()
    opt.zero_grad()
    running_loss, step = 0.0, 0
    for ep in range(CFG["stage1_epochs"]):
        for bi, (ids, mask, y) in enumerate(loader, 1):
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                logits = model(ids, mask)
                loss = crit(logits, y) / CFG["stage1_grad_accum"]
            scaler.scale(loss).backward()
            running_loss += loss.item() * CFG["stage1_grad_accum"]
            if bi % CFG["stage1_grad_accum"] == 0 or bi == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
                step += 1
                if step % 100 == 0 or step == total_steps:
                    print(f"  [S1 ep={ep+1} step={step}/{total_steps}] loss={running_loss/bi:.4f} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    model.backbone.save_pretrained(s1_dir)
    model.save_head(os.path.join(s1_dir, "head.pt"))
    tok.save_pretrained(s1_dir)
    Path(os.path.join(s1_dir, "DONE.flag")).write_text("ok")
    del model, opt, sched, scaler
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Stage 1] Finished in {(time.time()-t0)/60:.1f}m -> {s1_dir}", flush=True)
    return s1_dir


def train_single_fold(fold: int, gpu_id: int, model_path: str, s1_dir: str, work_dir: str):
    """Train one Stage-2 fold on assigned GPU (enables parallel Dual-T4 fold execution!)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from sklearn.metrics import balanced_accuracy_score, log_loss
    from scipy.special import softmax
    from transformers import get_cosine_schedule_with_warmup

    fold_dir = os.path.join(work_dir, f"fold{fold}")
    os.makedirs(fold_dir, exist_ok=True)
    train = pd.read_parquet(os.path.join(work_dir, "train_folds.parquet"))
    tr_df = train[train["fold"] != fold].reset_index(drop=True)
    va_df = train[train["fold"] == fold].reset_index(drop=True)

    device = "cuda:0"
    torch.manual_seed(CFG["seed"] + fold)
    model, tok = build_model_and_tokenizer(
        model_path,
        lora_adapter_path=s1_dir,
        head_path=os.path.join(s1_dir, "head.pt"),
        device=device,
    )

    tr_loader = make_loader(tr_df["text"], tr_df["label"], tok, CFG["max_len"], CFG["stage2_bs"], shuffle=True)
    va_loader = make_loader(va_df["text"], va_df["label"], tok, CFG["max_len"], CFG["stage2_bs"] * 2, shuffle=False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CFG["stage2_lr"], weight_decay=CFG["weight_decay"])
    total_steps = math.ceil(len(tr_loader) / CFG["stage2_grad_accum"]) * CFG["stage2_epochs"]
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
                loss = crit(logits, y) / CFG["stage2_grad_accum"]
            scaler.scale(loss).backward()
            tr_loss += loss.item() * CFG["stage2_grad_accum"]
            if bi % CFG["stage2_grad_accum"] == 0 or bi == len(tr_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()

        # Validation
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
        print(f"  [GPU{gpu_id} Fold {fold} Ep {ep}/{CFG['stage2_epochs']}] tr_loss={tr_loss/len(tr_loader):.4f} | val_BalAcc={bal:.4f} | val_LogLoss={ll:.4f} ({(time.time()-t0)/60:.1f}m)", flush=True)

        if bal > best_bal:
            best_bal = bal
            best_logits = val_logits
            model.backbone.save_pretrained(fold_dir)
            model.save_head(os.path.join(fold_dir, "head.pt"))

    np.save(os.path.join(fold_dir, "val_logits.npy"), best_logits)
    tok.save_pretrained(fold_dir)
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

    ensure_packages()
    out_dir = CFG["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    model_path = find_qwen_model_dir()

    if args.mode == "prep":
        prepare_datasets(out_dir)
        return
    if args.mode == "stage1":
        run_stage1(model_path, out_dir)
        return
    if args.mode == "fold":
        s1_dir = os.path.join(out_dir, "stage1_ckpt")
        fold, score = train_single_fold(args.fold, args.gpu, model_path, s1_dir, out_dir)
        Path(os.path.join(out_dir, f"fold{fold}", "score.txt")).write_text(f"{score:.6f}")
        return
    if args.mode == "assemble":
        import numpy as np
        import pandas as pd
        from scipy.special import softmax
        from sklearn.metrics import balanced_accuracy_score, log_loss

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
            "model_family": "teammateA_qwen3_8b_2stage_qlora_v20",
            "backbone": model_path,
            "labels": LABELS,
            "fold_balanced_acc": fold_scores,
            "oof_balanced_accuracy": round(full_bal, 5),
            "oof_log_loss": round(full_ll, 5),
        }
        with open(os.path.join(out_dir, "oof_metrics.json"), "w", encoding="utf-8") as fp:
            json.dump(metrics, fp, indent=2)
        print("\n" + "=" * 70)
        print(f"TEAMMATE A DONE! 5-Fold GroupKFold OOF BalAcc = {full_bal:.5f} | LogLoss = {full_ll:.5f}")
        print(f"Artifacts ready in: {out_dir} (Publish this folder as a Kaggle Dataset!)")
        print("=" * 70)
        return

    # mode == "all": Clean subprocess orchestration (100% immune to CUDA fork errors & VRAM fragmentation!)
    import torch
    t_start = time.time()
    n_gpus = torch.cuda.device_count()
    script_path = os.path.abspath(__file__)
    print(f"=== Teammate A: Qwen3-8B Two-Stage 5-Fold QLoRA | GPUs={n_gpus} | Backbone={model_path} ===", flush=True)

    subprocess.check_call([sys.executable, script_path, "--mode", "prep"])
    subprocess.check_call([sys.executable, script_path, "--mode", "stage1"])

    if n_gpus >= 2:
        print("[Stage 2] Launching 5 folds across Dual-T4 GPUs via isolated subprocesses...", flush=True)
        # Queue pairs: (0,1), (2,3), then (4)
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
