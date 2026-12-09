#!/usr/bin/env python3
"""
03_train_encoders_173k_96g.py — 173k Full-Corpus Native BF16 Forensic Encoder Trainer
=====================================================================================
100% binary drop-in compatible with `team_fusion_v9c.py` / `optimize_and_fuse_v9.py`!
Upgrades Teammate B's DeBERTa-v3-Large & RoBERTa-Large from 36k -> 173k balanced rows
(5x Stage-1 data) + Native BF16 + optional Stage-2 OOF KD from 8B Qwen3-Embedding teacher.

Outputs saved persistently to --out_dir:
  - oof_metrics.json       (exact schema expected by team_fusion_v9c.py)
  - oof_logits.npy         (2699, 18) float32 aligned to canonical train.csv order
  - tokenizer/             (HuggingFace tokenizer with forensic special tokens if DeBERTa)
  - hf_config/             (Original AutoConfig for strict=True offline loading)
  - fold0..fold4/model_fp16.pt + val_logits.npy + score.txt
"""

import argparse
import gc
import json
import math
import os
import random
import re
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import log_softmax, softmax
from sklearn.metrics import balanced_accuracy_score, log_loss
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
NUM_CLASSES = len(LABELS)

TYPO_SPECIAL_TOKENS = [
    "[EM_SPACED]", "[EM_TIGHT]", "[EM_OTHER]", "[EN_DASH]",
    "[CURLY_DQ_L]", "[CURLY_DQ_R]", "[CURLY_SQ_L]", "[CURLY_SQ_R]", "[ELLIPSIS]",
]

MODEL_SPECS = {
    "deberta-v3-large": {
        "hf_name": "microsoft/deberta-v3-large",
        "inject_typo_tokens": True,
        "stage1_lr": 2.0e-5,
        "stage2_lr": 8.0e-6,
        "s1_bs": 32,
        "s1_accum": 2,
        "s2_bs": 16,
        "s2_accum": 1,
    },
    "roberta-large": {
        "hf_name": "FacebookAI/roberta-large",
        "inject_typo_tokens": False,
        "stage1_lr": 2.0e-5,
        "stage2_lr": 8.0e-6,
        "s1_bs": 32,
        "s1_accum": 2,
        "s2_bs": 16,
        "s2_accum": 1,
    },
}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def preserve_forensic_typography(text: str, inject: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    t = re.sub(r"^\*\*(.*)\*\*$", r"\1", text.strip(), flags=re.DOTALL).strip()
    if not inject:
        return t
    t = re.sub(r"\s\u2014\s", " [EM_SPACED] ", t)
    t = re.sub(r"(\S)\u2014(\S)", r"\1 [EM_TIGHT] \2", t)
    t = t.replace("\u2014", " [EM_OTHER] ")
    t = t.replace("\u2013", " [EN_DASH] ")
    t = t.replace("\u201c", " [CURLY_DQ_L] ").replace("\u201d", " [CURLY_DQ_R] ")
    t = t.replace("\u2018", " [CURLY_SQ_L] ").replace("\u2019", " [CURLY_SQ_R] ")
    t = t.replace("\u2026", " [ELLIPSIS] ")
    return t


class ForensicEncoderClassifier(nn.Module):
    """Exact architecture & parameter names matching team_fusion_v9c.py (strict=True)."""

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
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            hs = out.hidden_states[-4:]

        # Keep pooling + LayerNorm + head strictly in FP32 for PPU numerical stability
        with torch.amp.autocast("cuda", enabled=False):
            w = torch.softmax(self.layer_weights.float(), dim=0)
            h = sum(w[i] * hs[i].float() for i in range(4))
            mask = attention_mask.unsqueeze(-1).float()
            cls_p = h[:, 0, :]
            mean_p = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            att = self.attn_pool(h).squeeze(-1).masked_fill(attention_mask == 0, -1e4)
            attn_p = (h * torch.softmax(att, dim=-1).unsqueeze(-1)).sum(dim=1)
            feat = self.norm(torch.cat([cls_p, mean_p, attn_p], dim=-1))
            if self.training:
                return sum(self.fc(dp(feat)) for dp in self.dropouts) / len(self.dropouts)
            return self.fc(feat)


def build_encoder(hf_name: str, inject_typo: bool, ckpt_path: Path = None, device="cuda:0", grad_ckpt: bool = False):
    tok = AutoTokenizer.from_pretrained(hf_name, use_fast=True)
    if inject_typo:
        tok.add_special_tokens({"additional_special_tokens": TYPO_SPECIAL_TOKENS})

    cfg = AutoConfig.from_pretrained(hf_name, output_hidden_states=True)
    cfg.hidden_dropout_prob = 0.1
    cfg.attention_probs_dropout_prob = 0.1
    encoder = AutoModel.from_pretrained(hf_name, config=cfg)
    if inject_typo:
        encoder.resize_token_embeddings(len(tok))
    if grad_ckpt:
        encoder.gradient_checkpointing_enable()

    model = ForensicEncoderClassifier(encoder, cfg.hidden_size, NUM_CLASSES).to(device)
    if ckpt_path is not None and ckpt_path.is_file():
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}, strict=True)
    return model, tok


def get_llrd_param_groups(model, base_lr, head_lr, wd, llrd):
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "norm.weight", "norm.bias")
    groups = []
    head_params = [(n, p) for n, p in model.named_parameters() if not n.startswith("encoder.")]
    groups.append({"params": [p for n, p in head_params if not any(nd in n for nd in no_decay)], "lr": head_lr, "weight_decay": wd})
    groups.append({"params": [p for n, p in head_params if any(nd in n for nd in no_decay)], "lr": head_lr, "weight_decay": 0.0})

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


class TextDataset(Dataset):
    def __init__(self, texts, labels=None, teacher=None):
        self.texts = list(texts)
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)
        self.teacher = teacher

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        y = -1 if self.labels is None else int(self.labels[idx])
        t = None if self.teacher is None else self.teacher[idx]
        return idx, self.texts[idx], y, t


def make_collate(tok, max_len: int):
    def collate(batch):
        idxs, txts, ys, ts = zip(*batch)
        enc = tok(list(txts), truncation=True, max_length=max_len, padding=True, pad_to_multiple_of=8, return_tensors="pt")
        out = {
            "idx": torch.tensor(idxs, dtype=torch.long),
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": torch.tensor(ys, dtype=torch.long),
        }
        if ts[0] is not None:
            out["teacher"] = torch.tensor(np.stack(ts), dtype=torch.float32)
        return out
    return collate


def build_length_bucket_batches(lengths: np.ndarray, batch_size: int, seed: int, mega_mult: int = 64):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(lengths))
    mega = batch_size * mega_mult
    batches = []
    for start in range(0, len(perm), mega):
        chunk = perm[start:start + mega]
        chunk = chunk[np.argsort(lengths[chunk])]
        for b in range(0, len(chunk), batch_size):
            batches.append(chunk[b:b + batch_size].tolist())
    rng.shuffle(batches)
    return batches


def compute_loss(logits, labels, label_smoothing: float, teacher_logits=None, kd_alpha: float = 0.0, kd_temp: float = 2.0):
    ce = F.cross_entropy(logits.float(), labels, label_smoothing=label_smoothing)
    if teacher_logits is None or kd_alpha <= 0.0:
        return ce
    log_p = F.log_softmax(logits.float() / kd_temp, dim=-1)
    q = F.softmax(teacher_logits.float() / kd_temp, dim=-1)
    kl = F.kl_div(log_p, q, reduction="batchmean") * (kd_temp ** 2)
    return (1.0 - kd_alpha) * ce + kd_alpha * kl


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    all_logits, all_idxs = [], []
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        logits = model(ids, mask)
        all_logits.append(logits.float().cpu().numpy())
        all_idxs.append(batch["idx"].numpy())
    order = np.concatenate(all_idxs)
    return np.concatenate(all_logits, axis=0)[np.argsort(order)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_choice", required=True, choices=list(MODEL_SPECS.keys()))
    ap.add_argument("--data_dir", default="/tmp/ntl_data")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tmp_s1_dir", default="/tmp/ntl_enc_s1")
    ap.add_argument("--max_len", type=int, default=448)
    ap.add_argument("--stage1_epochs", type=int, default=2)
    ap.add_argument("--stage2_epochs", type=int, default=5)
    ap.add_argument("--llrd", type=float, default=0.92)
    ap.add_argument("--label_smoothing", type=float, default=0.03)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--teacher_oof", default="/work/ntl/outputs/qwen3_emb_8b_v20/oof_logits.npy")
    ap.add_argument("--kd_alpha", type=float, default=0.25)
    ap.add_argument("--kd_temp", type=float, default=2.0)
    ap.add_argument("--grad_ckpt", type=int, default=0)
    ap.add_argument("--seed", type=int, default=108)
    args = ap.parse_args()

    spec = MODEL_SPECS[args.model_choice]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_s1_dir = Path(args.tmp_s1_dir)
    tmp_s1_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    inject = spec["inject_typo_tokens"]
    hf_name = spec["hf_name"]
    t_total = time.time()

    # Load exact canonical 173k Stage-1 & 5-Fold train_folds prepared by 01_prepare_data_2x96g.py
    s1_df = pd.read_parquet(Path(args.data_dir) / "stage1_ext_balanced.parquet")
    train_df = pd.read_parquet(Path(args.data_dir) / "train_folds.parquet")
    s1_texts = [preserve_forensic_typography(t, inject) for t in s1_df["text"].tolist()]
    tr_all_texts = [preserve_forensic_typography(t, inject) for t in train_df["text"].tolist()]
    s1_lens = np.array([len(t) for t in s1_texts], dtype=np.int32)

    print(f"=== 173k BF16 Encoder: {args.model_choice} ({hf_name}) | inject_typo={inject} | S1={len(s1_df):,} ===", flush=True)

    # Save exact original hf_config & tokenizer for Kaggle team_fusion_v9c.py
    AutoConfig.from_pretrained(hf_name).save_pretrained(out_dir / "hf_config")

    # ======================== STAGE 1 (173k BALANCED CORPUS) ========================
    s1_ckpt = tmp_s1_dir / f"{args.model_choice}_stage1.pt"
    if not s1_ckpt.is_file():
        seed_everything(args.seed)
        model, tok = build_encoder(hf_name, inject, device=device, grad_ckpt=bool(args.grad_ckpt))
        tok.save_pretrained(out_dir / "tokenizer")
        collate = make_collate(tok, args.max_len)
        s1_ds = TextDataset(s1_texts, s1_df["label"].to_numpy())

        param_groups = get_llrd_param_groups(model, spec["stage1_lr"], spec["stage1_lr"] * 3.0, args.weight_decay, args.llrd)
        opt = torch.optim.AdamW(param_groups)
        batches_ep = math.ceil(len(s1_df) / spec["s1_bs"])
        steps_ep = math.ceil(batches_ep / spec["s1_accum"])
        total_steps = steps_ep * args.stage1_epochs
        sched = get_cosine_schedule_with_warmup(opt, int(0.04 * total_steps), total_steps)

        print(f"[Stage 1] {len(s1_df):,} rows x {args.stage1_epochs} ep | bs={spec['s1_bs']}x{spec['s1_accum']} | steps={total_steps}", flush=True)
        t0 = time.time()
        global_step = 0
        for ep in range(1, args.stage1_epochs + 1):
            model.train()
            batches = build_length_bucket_batches(s1_lens, spec["s1_bs"], seed=args.seed + ep * 19)
            loader = DataLoader(s1_ds, batch_sampler=batches, num_workers=4, pin_memory=True, collate_fn=collate)
            opt.zero_grad(set_to_none=True)
            run_loss, run_n = 0.0, 0
            for bi, batch in enumerate(loader, 1):
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                y = batch["labels"].to(device, non_blocking=True)
                logits = model(ids, mask)
                loss = compute_loss(logits, y, args.label_smoothing)
                (loss / spec["s1_accum"]).backward()
                run_loss += float(loss.item())
                run_n += 1
                if bi % spec["s1_accum"] == 0 or bi == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    global_step += 1
                    if global_step % 200 == 0 or global_step == total_steps:
                        el = time.time() - t0
                        eta = el / max(global_step, 1) * (total_steps - global_step)
                        mem = torch.cuda.max_memory_allocated(device) / 1e9
                        print(
                            f"  [S1 ep={ep}/{args.stage1_epochs} step={global_step:4d}/{total_steps}] "
                            f"loss={run_loss/max(run_n,1):.4f} lr={sched.get_last_lr()[0]:.2e} "
                            f"mem={mem:.1f}GB elapsed={el/60:.1f}m eta={eta/60:.1f}m",
                            flush=True,
                        )
                        run_loss, run_n = 0.0, 0

        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, s1_ckpt)
        print(f"[Stage 1] Done in {(time.time()-t0)/60:.1f}m -> {s1_ckpt}", flush=True)
        del model, opt, sched
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"[Stage 1] Reusing {s1_ckpt}", flush=True)
        _, tok = build_encoder(hf_name, inject, device="cpu")
        tok.save_pretrained(out_dir / "tokenizer")
        del _

    # ======================== STAGE 2 (5-FOLD GROUPKFOLD + OPTIONAL 8B OOF KD) ========================
    teacher_oof = None
    if args.teacher_oof and Path(args.teacher_oof).is_file() and args.kd_alpha > 0.0:
        teacher_oof = np.load(args.teacher_oof).astype(np.float32)
        assert len(teacher_oof) == len(train_df), f"Teacher OOF len {len(teacher_oof)} != {len(train_df)}"
        t_ba = balanced_accuracy_score(train_df["label"].to_numpy(), teacher_oof.argmax(1))
        print(f"[Stage 2] 8B OOF KD ENABLED from {args.teacher_oof} (teacher BA={t_ba:.4f}, alpha={args.kd_alpha}, T={args.kd_temp})", flush=True)
    else:
        print(f"[Stage 2] Pure CE mode (teacher_oof not found at {args.teacher_oof})", flush=True)

    oof_logits = np.zeros((len(train_df), NUM_CLASSES), dtype=np.float32)
    fold_scores = {}

    for fold in range(5):
        t_f = time.time()
        seed_everything(args.seed + fold * 101)
        fold_dir = out_dir / f"fold{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        tr_idx = np.flatnonzero(train_df["fold"].to_numpy() != fold)
        va_idx = np.flatnonzero(train_df["fold"].to_numpy() == fold)
        tr_txts = [tr_all_texts[i] for i in tr_idx]
        va_txts = [tr_all_texts[i] for i in va_idx]
        y_tr = train_df["label"].to_numpy()[tr_idx]
        y_va = train_df["label"].to_numpy()[va_idx]
        t_tr = None if teacher_oof is None else teacher_oof[tr_idx]

        model, tok = build_encoder(hf_name, inject, ckpt_path=s1_ckpt, device=device, grad_ckpt=False)
        collate = make_collate(tok, args.max_len)
        tr_ds = TextDataset(tr_txts, y_tr, t_tr)
        va_ds = TextDataset(va_txts, y_va)
        va_loader = DataLoader(va_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate)

        param_groups = get_llrd_param_groups(model, spec["stage2_lr"], spec["stage2_lr"] * 3.0, args.weight_decay, args.llrd)
        opt = torch.optim.AdamW(param_groups)
        steps_ep = math.ceil(math.ceil(len(tr_idx) / spec["s2_bs"]) / spec["s2_accum"])
        total_steps = steps_ep * args.stage2_epochs
        sched = get_cosine_schedule_with_warmup(opt, int(0.08 * total_steps), total_steps)

        # Ep 0 zero-shot transfer check
        z0 = predict_all(model, va_loader, device)
        ba0 = balanced_accuracy_score(y_va, z0.argmax(1))
        ll0 = log_loss(y_va, np.exp(log_softmax(z0, axis=1)), labels=list(range(NUM_CLASSES)))
        print(f"[Fold {fold}] Stage-1 Transfer (ep 0): val_BA={ba0:.4f} | val_LL={ll0:.4f}", flush=True)

        best_comp = ba0 - 1e-4 * ll0
        best_bal = ba0
        best_logits = z0
        fp16_state = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
        torch.save(fp16_state, fold_dir / "model_fp16.pt")

        for ep in range(1, args.stage2_epochs + 1):
            model.train()
            tr_loader = DataLoader(tr_ds, batch_size=spec["s2_bs"], shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate)
            opt.zero_grad(set_to_none=True)
            ep_loss = 0.0
            for bi, batch in enumerate(tr_loader, 1):
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                y = batch["labels"].to(device, non_blocking=True)
                t_log = batch["teacher"].to(device, non_blocking=True) if "teacher" in batch else None
                logits = model(ids, mask)
                loss = compute_loss(logits, y, args.label_smoothing, t_log, args.kd_alpha, args.kd_temp)
                (loss / spec["s2_accum"]).backward()
                ep_loss += float(loss.item())
                if bi % spec["s2_accum"] == 0 or bi == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

            z_va = predict_all(model, va_loader, device)
            ba = balanced_accuracy_score(y_va, z_va.argmax(1))
            ll = log_loss(y_va, np.exp(log_softmax(z_va, axis=1)), labels=list(range(NUM_CLASSES)))
            comp = ba - 1e-4 * ll
            imp = comp > best_comp
            if imp:
                best_comp = comp
                best_bal = ba
                best_logits = z_va
                fp16_state = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
                torch.save(fp16_state, fold_dir / "model_fp16.pt")
            print(
                f"  [Fold {fold} ep={ep}/{args.stage2_epochs}] tr_loss={ep_loss/len(tr_loader):.4f} "
                f"val_BA={ba:.4f} val_LL={ll:.4f} {'*BEST*' if imp else ''} ({(time.time()-t_f)/60:.1f}m)",
                flush=True,
            )

        np.save(fold_dir / "val_logits.npy", best_logits.astype(np.float32))
        (fold_dir / "score.txt").write_text(f"{best_bal:.6f}", encoding="utf-8")
        oof_logits[va_idx] = best_logits.astype(np.float32)
        fold_scores[f"fold{fold}"] = round(float(best_bal), 5)

        del model, opt, sched
        gc.collect()
        torch.cuda.empty_cache()

    # Clean up temporary Stage-1 checkpoint
    if s1_ckpt.is_file():
        s1_ckpt.unlink()

    y_all = train_df["label"].to_numpy()
    oof_probs = softmax(oof_logits, axis=1)
    full_bal = float(balanced_accuracy_score(y_all, oof_probs.argmax(1)))
    full_ll = float(log_loss(y_all, np.clip(oof_probs, 1e-7, 1.0), labels=list(range(NUM_CLASSES))))
    np.save(out_dir / "oof_logits.npy", oof_logits.astype(np.float32))

    per_class = {
        name: round(float((oof_probs.argmax(1)[y_all == i] == i).mean()), 4)
        for i, name in enumerate(LABELS)
    }
    metrics = {
        "model_family": f"ppu173k_{args.model_choice}_2stage_v20",
        "hf_name": hf_name,
        "inject_typo_tokens": inject,
        "stage1_rows": int(len(s1_df)),
        "stage2_kd_enabled": teacher_oof is not None,
        "labels": LABELS,
        "fold_balanced_acc": fold_scores,
        "oof_balanced_accuracy": round(full_bal, 5),
        "oof_log_loss": round(full_ll, 5),
        "per_class_recall": per_class,
        "total_minutes": round((time.time() - t_total) / 60.0, 2),
    }
    (out_dir / "oof_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n" + "=" * 72, flush=True)
    print(f"173K ENCODER ({args.model_choice}) DONE in {metrics['total_minutes']:.1f} min!", flush=True)
    print(f"  5-Fold GroupKFold OOF BalAcc = {full_bal:.5f} | LogLoss = {full_ll:.5f}", flush=True)
    print(f"  Artifacts saved cleanly -> {out_dir}", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
