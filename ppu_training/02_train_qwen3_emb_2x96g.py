#!/usr/bin/env python3
"""
02_train_qwen3_emb_2x96g.py — Native BF16 Multi-Depth LoRA + Prompt-Centered Trainer
====================================================================================
Designed specifically for 2 x 96GB PPU-ZW810E (torch==2.6.0, transformers==4.52.4, peft==0.15.2)
and 100% plug-and-play Kaggle V10 Dual-T4 offline inference.

Supports:
  - Qwen3-Embedding-8B  (/work/models/qwen3-emb-8b)
  - Qwen3-Embedding-4B  (/work/models/qwen3-emb-4b)
  - Qwen3-8B            (/work/models/qwen3-8b)

Modes:
  1. --mode stage1         : 2-GPU DDP Stage-1 pre-finetuning on ~180k balanced external passages
                             (optional KD from --teacher_logits)
  2. --mode export_teacher : 2-GPU fast BF16 inference to cache Stage-1 teacher logits for 8B -> 4B KD
  3. --mode stage2         : Per-GPU independent fold training (run GPU0 folds 0,2,4 & GPU1 folds 1,3
                             in parallel -> 5 folds finish in ~8-10 min!) + Prompt-Centered Relative Head
  4. --mode finalize       : Aggregate 5-fold OOF logits, nested-CV calibrate Plain+Centered blend,
                             print per-class recall & write Kaggle-ready manifest.
"""

import argparse
import contextlib
import datetime
import gc
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
NUM_CLASSES = len(LABELS)
INSTRUCTION = "Instruct: Identify the language model that generated the text based on its writing style.\nQuery: "

# Safe universal PEFT keys accepted by peft 0.12 .. 0.15 on Kaggle offline containers
SAFE_PEFT_KEYS = {
    "auto_mapping", "base_model_name_or_path", "bias", "fan_in_fan_out",
    "inference_mode", "init_lora_weights", "layers_pattern", "layers_to_transform",
    "lora_alpha", "lora_dropout", "modules_to_save", "peft_type", "r",
    "revision", "target_modules", "task_type",
}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_depths(num_layers: int):
    fracs = (4 / 36, 8 / 36, 12 / 36, 16 / 36, 20 / 36, 24 / 36, 30 / 36, 1.0)
    depths = sorted(set(max(1, min(num_layers, int(round(num_layers * f)))) for f in fracs))
    return depths


def sanitize_peft_config(adapter_dir: Path):
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    clean = {k: v for k, v in cfg.items() if k in SAFE_PEFT_KEYS}
    # Always blank local server path so Kaggle offline loader never tries to resolve /work/models/...
    clean["base_model_name_or_path"] = None
    cfg_path.write_text(json.dumps(clean, indent=2), encoding="utf-8")


class MultiDepthStylometryModel(nn.Module):
    def __init__(self, backbone: nn.Module, hidden_size: int, depths: list, n_classes: int = NUM_CLASSES):
        super().__init__()
        self.backbone = backbone
        self.hidden_size = hidden_size
        self.depths = list(depths)
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in self.depths])
        self.layer_weights = nn.Parameter(torch.zeros(len(self.depths)))
        self.attn_pool = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.Tanh(),
            nn.Linear(hidden_size // 4, 1),
        )
        self.feat_norm = nn.LayerNorm(hidden_size * 3)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.fc = nn.Linear(hidden_size * 3, n_classes)

    def extract_features(self, input_ids, attention_mask):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            hs = out.hidden_states  # tuple of length num_layers + 1

        # Run lightweight Multi-Depth + Triple-Pooling head strictly in FP32 (PPU-safe)
        with torch.amp.autocast("cuda", enabled=False):
            w = torch.softmax(self.layer_weights.float(), dim=0)
            h = None
            for idx, d in enumerate(self.depths):
                hd = self.layer_norms[idx](hs[d].float())
                h = w[idx] * hd if h is None else h + w[idx] * hd  # (B, T, H)

            # 1. Exact Last-Token (appended EOS) pooling
            last_idx = attention_mask.sum(dim=1).clamp(min=1) - 1
            eos_p = h[torch.arange(h.size(0), device=h.device), last_idx]

            # 2. Masked Mean pooling
            mask_f = attention_mask.unsqueeze(-1).float()
            mean_p = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

            # 3. Learned Attention pooling
            att = self.attn_pool(h).squeeze(-1)
            att = att.masked_fill(attention_mask == 0, -1e4)
            att_w = torch.softmax(att, dim=-1).unsqueeze(-1)
            attn_p = (h * att_w).sum(dim=1)

            return self.feat_norm(torch.cat([eos_p, mean_p, attn_p], dim=-1))

    def forward(self, input_ids, attention_mask, return_features: bool = False):
        feat = self.extract_features(input_ids, attention_mask)
        with torch.amp.autocast("cuda", enabled=False):
            if self.training:
                logits = sum(self.fc(dp(feat)) for dp in self.dropouts) / len(self.dropouts)
            else:
                logits = self.fc(feat)
        if return_features:
            return logits, feat
        return logits

    def head_state_dict(self):
        return {
            "depths": self.depths,
            "hidden_size": self.hidden_size,
            "layer_norms": self.layer_norms.state_dict(),
            "layer_weights": self.layer_weights.detach().cpu(),
            "attn_pool": self.attn_pool.state_dict(),
            "feat_norm": self.feat_norm.state_dict(),
            "fc": self.fc.state_dict(),
        }

    def load_head_state_dict(self, state, device):
        assert list(state["depths"]) == self.depths, f"Depth mismatch: {state['depths']} vs {self.depths}"
        self.layer_norms.load_state_dict(state["layer_norms"])
        self.layer_weights.data.copy_(state["layer_weights"].to(device))
        self.attn_pool.load_state_dict(state["attn_pool"])
        self.feat_norm.load_state_dict(state["feat_norm"])
        self.fc.load_state_dict(state["fc"])


def load_base_and_tokenizer(model_path: str, device, lora_r: int, lora_alpha: int, lora_dropout: float,
                            adapter_dir: Path = None, head_path: Path = None,
                            grad_ckpt: bool = False, trainable: bool = True):
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    if tok.eos_token_id is None:
        tok.eos_token_id = tok.pad_token_id
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "right"

    load_kwargs = dict(
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    try:
        base = AutoModel.from_pretrained(model_path, attn_implementation="sdpa", **load_kwargs)
    except Exception as e:
        print(f"[Warn] SDPA unavailable ({e}), falling back to eager attention.", flush=True)
        base = AutoModel.from_pretrained(model_path, attn_implementation="eager", **load_kwargs)

    base.config.use_cache = False
    if grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if adapter_dir is not None and adapter_dir.is_dir():
        backbone = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=trainable)
    else:
        lcfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        backbone = get_peft_model(base, lcfg)

    depths = compute_depths(base.config.num_hidden_layers)
    model = MultiDepthStylometryModel(backbone, base.config.hidden_size, depths, NUM_CLASSES)
    model.to(device)
    # Keep head in FP32 for stable LayerNorm/Attention/Classification gradients
    model.layer_norms.float()
    model.layer_weights.data = model.layer_weights.data.float()
    model.attn_pool.float()
    model.feat_norm.float()
    model.fc.float()

    if head_path is not None and head_path.is_file():
        state = torch.load(head_path, map_location=device, weights_only=True)
        model.load_head_state_dict(state, device)

    return model, tok, depths


class IndexedTextDataset(Dataset):
    def __init__(self, texts, labels=None, teacher_logits=None):
        self.texts = list(texts)
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)
        self.teacher = teacher_logits  # np.ndarray (N, 18) or None

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        y = -1 if self.labels is None else int(self.labels[idx])
        t = None if self.teacher is None else self.teacher[idx]
        return idx, self.texts[idx], y, t


def make_collate_fn(tok, max_len: int, use_instruction: bool):
    prefix_ids = tok(INSTRUCTION, add_special_tokens=False)["input_ids"] if use_instruction else []
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id)
    body_limit = max_len - len(prefix_ids) - 1

    def collate(batch):
        idxs, texts, ys, ts = zip(*batch)
        enc = tok(list(texts), add_special_tokens=False, truncation=True, max_length=body_limit)["input_ids"]
        seqs = [prefix_ids + ids + [eos_id] for ids in enc]
        max_b = max(len(s) for s in seqs)
        # Round up to multiple of 8 for tensor-core efficiency
        max_b = min(max_len, ((max_b + 7) // 8) * 8)
        input_ids = torch.full((len(seqs), max_b), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(seqs), max_b), dtype=torch.long)
        for i, s in enumerate(seqs):
            l = min(len(s), max_b)
            input_ids[i, :l] = torch.tensor(s[:l], dtype=torch.long)
            attn_mask[i, :l] = 1
        out = {
            "idx": torch.tensor(idxs, dtype=torch.long),
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "labels": torch.tensor(ys, dtype=torch.long),
        }
        if ts[0] is not None:
            out["teacher"] = torch.tensor(np.stack(ts), dtype=torch.float32)
        return out

    return collate


def build_length_bucket_batches(lengths: np.ndarray, batch_size: int, seed: int, mega_mult: int = 64):
    """Shuffle -> group into mega-batches -> sort by length -> form batches -> shuffle batches."""
    rng = np.random.RandomState(seed)
    n = (len(lengths) // batch_size) * batch_size
    perm = rng.permutation(len(lengths))[:n]
    mega = batch_size * mega_mult
    batches = []
    for start in range(0, n, mega):
        chunk = perm[start:start + mega]
        chunk = chunk[np.argsort(lengths[chunk])]
        for b in range(0, len(chunk), batch_size):
            if b + batch_size <= len(chunk):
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


def save_checkpoint(model: MultiDepthStylometryModel, save_dir: Path, arch_meta: dict):
    save_dir.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(str(save_dir))
    sanitize_peft_config(save_dir)
    torch.save(model.head_state_dict(), save_dir / "head.pt")
    (save_dir / "arch_config.json").write_text(json.dumps(arch_meta, indent=2), encoding="utf-8")


@torch.no_grad()
def predict_dataset(model, loader, device, return_features: bool = False):
    model.eval()
    all_logits = []
    all_feats = []
    all_idxs = []
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if return_features:
                logits, feat = model(ids, mask, return_features=True)
                all_feats.append(feat.float().cpu().numpy())
            else:
                logits = model(ids, mask, return_features=False)
        all_logits.append(logits.float().cpu().numpy())
        all_idxs.append(batch["idx"].numpy())
    order = np.concatenate(all_idxs)
    logits = np.concatenate(all_logits, axis=0)
    inv = np.argsort(order)
    logits = logits[inv]
    if return_features:
        feats = np.concatenate(all_feats, axis=0)[inv]
        return logits, feats
    return logits


def prompt_center_features(feats: np.ndarray, prompt_ids: np.ndarray):
    """Subtract within-prompt mean feature vector (using only prompt grouping, ZERO labels)."""
    out = feats.copy().astype(np.float64)
    _, inv = np.unique(prompt_ids, return_inverse=True)
    counts = np.bincount(inv)
    sums = np.zeros((len(counts), feats.shape[1]), dtype=np.float64)
    np.add.at(sums, inv, out)
    means = sums / counts[:, None]
    eligible = counts[inv] >= 2
    out[eligible] = out[eligible] - means[inv[eligible]]
    return out, eligible


# ============================= MODE 1: STAGE 1 (2-GPU DDP) =============================
def run_stage1(args):
    is_ddp = "RANK" in os.environ
    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=60))
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
    else:
        rank, local_rank, world_size = 0, 0, 1

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    seed_everything(args.seed + rank)

    s1_path = Path(args.data_dir) / "stage1_ext_balanced.parquet"
    df = pd.read_parquet(s1_path)
    teacher = None
    if args.teacher_logits and Path(args.teacher_logits).is_file():
        teacher = np.load(args.teacher_logits).astype(np.float32)
        assert len(teacher) == len(df), f"Teacher logits len {len(teacher)} != Stage-1 len {len(df)}"
        if rank == 0:
            print(f"[Stage 1] KD ENABLED from {args.teacher_logits} (alpha={args.kd_alpha}, T={args.kd_temp})", flush=True)

    # Global exact-multiple truncation so every DDP rank runs identical step counts
    global_unit = world_size * args.stage1_bs
    n_usable = (len(df) // global_unit) * global_unit
    df = df.iloc[:n_usable].reset_index(drop=True)
    if teacher is not None:
        teacher = teacher[:n_usable]

    # Shard deterministically across ranks
    shard_idx = np.arange(rank, n_usable, world_size)
    df_r = df.iloc[shard_idx].reset_index(drop=True)
    teacher_r = None if teacher is None else teacher[shard_idx]

    model, tok, depths = load_base_and_tokenizer(
        args.model_path, device,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        grad_ckpt=bool(args.grad_ckpt), trainable=True,
    )
    if is_ddp:
        ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    else:
        ddp_model = model

    ds = IndexedTextDataset(df_r["text"].tolist(), df_r["label"].to_numpy(), teacher_r)
    collate = make_collate_fn(tok, args.max_len, bool(args.use_instruction))

    # Separate higher LR for fresh head vs LoRA backbone
    head_params = [p for n, p in ddp_model.named_parameters() if p.requires_grad and "backbone." not in n]
    lora_params = [p for n, p in ddp_model.named_parameters() if p.requires_grad and "backbone." in n]
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.stage1_lr, "weight_decay": args.weight_decay},
            {"params": head_params, "lr": args.stage1_lr * 2.5, "weight_decay": args.weight_decay},
        ]
    )

    batches_per_epoch = len(df_r) // args.stage1_bs
    steps_per_epoch = math.ceil(batches_per_epoch / args.stage1_grad_accum)
    total_steps = steps_per_epoch * args.stage1_epochs
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.03), total_steps)

    if rank == 0:
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"[Stage 1] model={args.model_path} | depths={depths} | trainable={n_tr/1e6:.2f}M | "
            f"rows={n_usable:,} | world={world_size} | bs={args.stage1_bs}x{args.stage1_grad_accum}x{world_size}="
            f"{args.stage1_bs*args.stage1_grad_accum*world_size} | steps={total_steps}",
            flush=True,
        )

    t0 = time.time()
    global_step = 0
    for ep in range(args.stage1_epochs):
        ddp_model.train()
        batches = build_length_bucket_batches(df_r["char_len"].to_numpy(), args.stage1_bs, seed=args.seed + ep * 17 + rank)
        loader = DataLoader(ds, batch_sampler=batches, num_workers=args.num_workers, pin_memory=True, collate_fn=collate)
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        run_n = 0

        for step_i, batch in enumerate(loader, 1):
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            t_log = batch["teacher"].to(device, non_blocking=True) if "teacher" in batch else None

            sync_now = (step_i % args.stage1_grad_accum == 0) or (step_i == len(loader))
            ctx = ddp_model.no_sync() if (is_ddp and not sync_now) else contextlib.nullcontext()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = ddp_model(ids, mask)
                loss = compute_loss(logits, labels, args.label_smoothing, t_log, args.kd_alpha, args.kd_temp)
                (loss / args.stage1_grad_accum).backward()

            run_loss += float(loss.item())
            run_n += 1

            if sync_now:
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                if rank == 0 and (global_step % 50 == 0 or global_step == total_steps):
                    el = time.time() - t0
                    eta = el / max(global_step, 1) * (total_steps - global_step)
                    mem = torch.cuda.max_memory_allocated(device) / 1e9
                    print(
                        f"  [S1 ep={ep+1} step={global_step:4d}/{total_steps}] "
                        f"loss={run_loss/max(run_n,1):.4f} lr={sched.get_last_lr()[0]:.2e} "
                        f"mem={mem:.1f}GB elapsed={el/60:.1f}m eta={eta/60:.1f}m",
                        flush=True,
                    )
                    run_loss, run_n = 0.0, 0

    if is_ddp:
        dist.barrier()

    if rank == 0:
        save_dir = Path(args.out_dir) / "stage1"
        arch_meta = dict(
            model_name=Path(args.model_path).name,
            depths=depths,
            hidden_size=model.hidden_size,
            use_instruction=bool(args.use_instruction),
            instruction=INSTRUCTION if args.use_instruction else "",
            max_len=args.max_len,
            eos_token_id=int(tok.eos_token_id),
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            labels=LABELS,
            stage1_rows=int(n_usable),
            stage1_minutes=round((time.time() - t0) / 60.0, 2),
        )
        save_checkpoint(model, save_dir, arch_meta)
        print(f"[Stage 1] SAVED cleanly -> {save_dir} ({arch_meta['stage1_minutes']:.1f} min)", flush=True)

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


# ============================= MODE 2: EXPORT TEACHER LOGITS =============================
def run_export_teacher(args):
    is_ddp = "RANK" in os.environ
    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=60))
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
    else:
        rank, local_rank, world_size = 0, 0, 1

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    s1_path = Path(args.data_dir) / "stage1_ext_balanced.parquet"
    df = pd.read_parquet(s1_path)
    ckpt_dir = Path(args.out_dir) / "stage1"
    model, tok, _ = load_base_and_tokenizer(
        args.model_path, device,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
        adapter_dir=ckpt_dir, head_path=ckpt_dir / "head.pt",
        grad_ckpt=False, trainable=False,
    )

    shard = np.arange(rank, len(df), world_size)
    # Sort shard by length for ultra-fast dynamic padding
    lens = df["char_len"].to_numpy()[shard]
    sort_ord = np.argsort(lens)
    shard_sorted = shard[sort_ord]
    ds = IndexedTextDataset(df["text"].iloc[shard_sorted].tolist())
    collate = make_collate_fn(tok, args.max_len, bool(args.use_instruction))
    loader = DataLoader(ds, batch_size=args.infer_bs, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=collate)

    t0 = time.time()
    logits_sorted = predict_dataset(model, loader, device, return_features=False)
    part_path = Path(args.data_dir) / f"_teacher_part_r{rank}.npz"
    np.savez(part_path, idx=shard_sorted, logits=logits_sorted.astype(np.float16))
    print(f"[Export Teacher rank={rank}] {len(shard):,} rows in {(time.time()-t0)/60:.1f}m", flush=True)

    if is_ddp:
        dist.barrier()
    if rank == 0:
        full = np.zeros((len(df), NUM_CLASSES), dtype=np.float16)
        for r in range(world_size):
            p = Path(args.data_dir) / f"_teacher_part_r{r}.npz"
            z = np.load(p)
            full[z["idx"]] = z["logits"]
            p.unlink()
        out_npy = Path(args.teacher_out)
        out_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_npy, full)
        acc = balanced_accuracy_score(df["label"].to_numpy(), full.argmax(1))
        print(f"[Export Teacher] Saved {out_npy} shape={full.shape} Stage-1 BA={acc:.4f}", flush=True)
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


# ============================= MODE 3: STAGE 2 (PER-GPU FOLDS) =============================
def run_stage2(args):
    device = torch.device("cuda:0")
    train_df = pd.read_parquet(Path(args.data_dir) / "train_folds.parquet")
    s1_dir = Path(args.out_dir) / "stage1"
    assert (s1_dir / "head.pt").is_file(), f"Run --mode stage1 first! Missing {s1_dir}/head.pt"

    teacher_oof = None
    if args.teacher_oof and Path(args.teacher_oof).is_file():
        teacher_oof = np.load(args.teacher_oof).astype(np.float32)
        assert len(teacher_oof) == len(train_df), f"teacher_oof shape {teacher_oof.shape} != {len(train_df)}"
        print(f"[Stage 2] OOF KD ENABLED from {args.teacher_oof} (alpha={args.kd_alpha}, T={args.kd_temp})", flush=True)

    folds = [int(x) for x in args.folds.split(",") if x.strip() != ""]
    for fold in folds:
        t_f = time.time()
        seed_everything(args.seed + fold * 101)
        tr_mask = (train_df["fold"].to_numpy() != fold)
        va_mask = ~tr_mask
        tr_idx = np.flatnonzero(tr_mask)
        va_idx = np.flatnonzero(va_mask)

        tr_sub = train_df.iloc[tr_idx].reset_index(drop=True)
        va_sub = train_df.iloc[va_idx].reset_index(drop=True)
        t_tr = None if teacher_oof is None else teacher_oof[tr_idx]

        model, tok, depths = load_base_and_tokenizer(
            args.model_path, device,
            lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            adapter_dir=s1_dir, head_path=s1_dir / "head.pt",
            grad_ckpt=bool(args.grad_ckpt), trainable=True,
        )
        collate = make_collate_fn(tok, args.max_len, bool(args.use_instruction))

        tr_ds = IndexedTextDataset(tr_sub["text"].tolist(), tr_sub["label"].to_numpy(), t_tr)
        va_ds = IndexedTextDataset(va_sub["text"].tolist(), va_sub["label"].to_numpy())
        tr_eval_loader = DataLoader(tr_ds, batch_size=args.infer_bs, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=collate)
        va_loader = DataLoader(va_ds, batch_size=args.infer_bs, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=collate)

        head_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone." not in n]
        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone." in n]
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": args.stage2_lr, "weight_decay": args.weight_decay},
                {"params": head_params, "lr": args.stage2_lr * 2.0, "weight_decay": args.weight_decay},
            ]
        )

        tr_lens = tr_sub["text"].str.len().to_numpy()
        steps_per_ep = math.ceil(math.ceil(len(tr_sub) / args.stage2_bs) / args.stage2_grad_accum)
        total_steps = steps_per_ep * args.stage2_epochs
        sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.08), total_steps)

        fold_dir = Path(args.out_dir) / f"fold_{fold}"
        arch_meta = dict(
            model_name=Path(args.model_path).name,
            fold=fold,
            depths=depths,
            hidden_size=model.hidden_size,
            use_instruction=bool(args.use_instruction),
            instruction=INSTRUCTION if args.use_instruction else "",
            max_len=args.max_len,
            eos_token_id=int(tok.eos_token_id),
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            labels=LABELS,
        )

        best_score = -1.0
        best_ll = 999.0
        y_va = va_sub["label"].to_numpy()

        # Baseline (Epoch 0 = Stage-1 zero-shot transfer on official train fold)
        z0 = predict_dataset(model, va_loader, device)
        ba0 = balanced_accuracy_score(y_va, z0.argmax(1))
        ll0 = log_loss(y_va, np.exp(log_softmax(z0, axis=1)), labels=list(range(NUM_CLASSES)))
        print(f"[Fold {fold}] Stage-1 Transfer (ep 0): val_BA={ba0:.4f} | val_LL={ll0:.4f}", flush=True)

        for ep in range(1, args.stage2_epochs + 1):
            model.train()
            # Shuffle full training fold cleanly (including final small batch!)
            perm = np.random.RandomState(args.seed + fold * 31 + ep).permutation(len(tr_sub))
            batches = [perm[i:i + args.stage2_bs].tolist() for i in range(0, len(perm), args.stage2_bs)]
            tr_loader = DataLoader(tr_ds, batch_sampler=batches, num_workers=args.num_workers, pin_memory=True, collate_fn=collate)

            opt.zero_grad(set_to_none=True)
            ep_loss = 0.0
            for step_i, batch in enumerate(tr_loader, 1):
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                t_log = batch["teacher"].to(device, non_blocking=True) if "teacher" in batch else None

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(ids, mask)
                loss = compute_loss(logits, labels, args.label_smoothing, t_log, args.kd_alpha, args.kd_temp)
                (loss / args.stage2_grad_accum).backward()
                ep_loss += float(loss.item())

                if step_i % args.stage2_grad_accum == 0 or step_i == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

            z_va = predict_dataset(model, va_loader, device)
            ba = balanced_accuracy_score(y_va, z_va.argmax(1))
            ll = log_loss(y_va, np.exp(log_softmax(z_va, axis=1)), labels=list(range(NUM_CLASSES)))
            # Tie-break equal BA by lower log-loss
            composite = ba - 1e-4 * ll
            improved = composite > best_score
            if improved:
                best_score = composite
                best_ll = ll
                arch_meta["best_epoch"] = ep
                arch_meta["val_plain_ba"] = round(float(ba), 5)
                arch_meta["val_plain_ll"] = round(float(ll), 5)
                save_checkpoint(model, fold_dir, arch_meta)
            print(
                f"  [Fold {fold} ep={ep}/{args.stage2_epochs}] tr_loss={ep_loss/len(tr_loader):.4f} "
                f"val_BA={ba:.4f} val_LL={ll:.4f} {'*BEST*' if improved else ''}",
                flush=True,
            )

        # Reload best checkpoint and fit strictly in-fold Prompt-Centered Relative Head!
        del model
        gc.collect()
        torch.cuda.empty_cache()
        best_model, _, _ = load_base_and_tokenizer(
            args.model_path, device,
            lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
            adapter_dir=fold_dir, head_path=fold_dir / "head.pt",
            grad_ckpt=False, trainable=False,
        )
        _, tr_feats = predict_dataset(best_model, tr_eval_loader, device, return_features=True)
        va_plain_logits, va_feats = predict_dataset(best_model, va_loader, device, return_features=True)

        tr_rel, _ = prompt_center_features(tr_feats, tr_sub["prompt_id"].to_numpy())
        va_rel, va_elig = prompt_center_features(va_feats, va_sub["prompt_id"].to_numpy())

        scaler = StandardScaler().fit(tr_rel)
        clf = LogisticRegression(C=0.05, max_iter=1000, random_state=42)
        clf.fit(scaler.transform(tr_rel), tr_sub["label"].to_numpy())
        assert list(clf.classes_) == list(range(NUM_CLASSES)), f"Missing classes: {clf.classes_}"
        va_cent_logits = clf.decision_function(scaler.transform(va_rel)).astype(np.float32)

        np.savez_compressed(
            fold_dir / "centered_head.npz",
            mean=scaler.mean_.astype(np.float32),
            scale=scaler.scale_.astype(np.float32),
            coef=clf.coef_.astype(np.float32),
            intercept=clf.intercept_.astype(np.float32),
            classes=clf.classes_.astype(np.int64),
        )
        ba_plain = balanced_accuracy_score(y_va, va_plain_logits.argmax(1))
        ba_cent = balanced_accuracy_score(y_va, va_cent_logits.argmax(1))
        blend_preview = 0.65 * log_softmax(va_plain_logits, axis=1) + 0.35 * log_softmax(va_cent_logits, axis=1)
        ba_blend = balanced_accuracy_score(y_va, blend_preview.argmax(1))
        print(
            f"[Fold {fold} DONE in {(time.time()-t_f)/60:.1f}m] "
            f"Plain BA={ba_plain:.4f} | Prompt-Centered BA={ba_cent:.4f} | 65/35 Blend BA={ba_blend:.4f}",
            flush=True,
        )

        np.savez_compressed(
            fold_dir / "val_preds.npz",
            val_idx=va_idx.astype(np.int64),
            ids=va_sub["id"].astype(str).to_numpy(),
            prompt_ids=va_sub["prompt_id"].to_numpy(),
            y_true=y_va.astype(np.int64),
            plain_logits=va_plain_logits.astype(np.float32),
            centered_logits=va_cent_logits.astype(np.float32),
            eligible=va_elig.astype(bool),
        )
        del best_model
        gc.collect()
        torch.cuda.empty_cache()


# ============================= MODE 4: FINALIZE & NESTED-CV CALIBRATION =============================
def run_finalize(args):
    out_dir = Path(args.out_dir)
    train_df = pd.read_parquet(Path(args.data_dir) / "train_folds.parquet")
    n = len(train_df)
    oof_plain = np.full((n, NUM_CLASSES), np.nan, dtype=np.float32)
    oof_cent = np.full((n, NUM_CLASSES), np.nan, dtype=np.float32)
    elig_all = np.zeros(n, dtype=bool)
    folds_arr = train_df["fold"].to_numpy()
    y_true = train_df["label"].to_numpy()

    for k in range(5):
        p = out_dir / f"fold_{k}" / "val_preds.npz"
        assert p.is_file(), f"Missing {p}"
        z = np.load(p)
        idx = z["val_idx"]
        oof_plain[idx] = z["plain_logits"]
        oof_cent[idx] = z["centered_logits"]
        elig_all[idx] = z["eligible"]

    assert np.isfinite(oof_plain).all() and np.isfinite(oof_cent).all(), "Missing OOF predictions!"

    # Nested 5-fold OOF calibration for (T_plain, T_cent, w_cent) so reported CV has ZERO optimistic bias
    oof_cal = np.zeros((n, NUM_CLASSES), dtype=np.float64)
    cal_folds = []
    for k in range(5):
        tr = folds_arr != k
        va = ~tr

        def obj(params):
            tp, tc, wc = params
            lp = log_softmax(oof_plain[tr] * tp, axis=1)
            lc = log_softmax(oof_cent[tr] * tc, axis=1)
            w = np.where(elig_all[tr], wc, 0.0)[:, None]
            mix = log_softmax((1.0 - w) * lp + w * lc, axis=1)
            return float(-mix[np.arange(tr.sum()), y_true[tr]].mean())

        res = minimize(obj, x0=[1.0, 1.0, 0.30], bounds=[(0.1, 5.0), (0.1, 5.0), (0.0, 0.50)], method="L-BFGS-B")
        tp, tc, wc = [float(x) for x in res.x]
        cal_folds.append({"fold": k, "plain_scale": tp, "centered_scale": tc, "centered_weight": wc})

        lp_v = log_softmax(oof_plain[va] * tp, axis=1)
        lc_v = log_softmax(oof_cent[va] * tc, axis=1)
        wv = np.where(elig_all[va], wc, 0.0)[:, None]
        oof_cal[va] = log_softmax((1.0 - wv) * lp_v + wv * lc_v, axis=1)

    # Global mean calibration parameters for test inference
    global_cal = {
        "plain_scale": float(np.mean([c["plain_scale"] for c in cal_folds])),
        "centered_scale": float(np.mean([c["centered_scale"] for c in cal_folds])),
        "centered_weight": float(np.mean([c["centered_weight"] for c in cal_folds])),
        "per_fold": cal_folds,
    }

    ba_plain = float(balanced_accuracy_score(y_true, oof_plain.argmax(1)))
    ll_plain = float(log_loss(y_true, np.exp(log_softmax(oof_plain, axis=1)), labels=list(range(NUM_CLASSES))))
    ba_cent = float(balanced_accuracy_score(y_true, oof_cent.argmax(1)))
    ba_blend = float(balanced_accuracy_score(y_true, oof_cal.argmax(1)))
    ll_blend = float(log_loss(y_true, np.exp(oof_cal), labels=list(range(NUM_CLASSES))))

    per_class = {}
    preds = oof_cal.argmax(1)
    for i, name in enumerate(LABELS):
        m = (y_true == i)
        per_class[name] = round(float((preds[m] == i).mean()), 4)

    np.save(out_dir / "oof_logits.npy", oof_plain.astype(np.float32))
    np.save(out_dir / "oof_centered_logits.npy", oof_cent.astype(np.float32))
    np.save(out_dir / "oof_blended_logp.npy", oof_cal.astype(np.float32))
    (out_dir / "cal_params.json").write_text(json.dumps(global_cal, indent=2), encoding="utf-8")

    summary = {
        "run_dir": str(out_dir),
        "model_path": args.model_path,
        "oof_plain_ba": round(ba_plain, 5),
        "oof_plain_ll": round(ll_plain, 5),
        "oof_centered_only_ba": round(ba_cent, 5),
        "oof_nested_cal_blend_ba": round(ba_blend, 5),
        "oof_nested_cal_blend_ll": round(ll_blend, 5),
        "global_cal": {k: round(v, 4) for k, v in global_cal.items() if k != "per_fold"},
        "per_class_recall": per_class,
    }
    (out_dir / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 72, flush=True)
    print(f"5-FOLD OOF FINAL REPORT ({out_dir.name})", flush=True)
    print(f"  Plain 5-Fold OOF BA           : {ba_plain:.5f}  (LogLoss {ll_plain:.5f})", flush=True)
    print(f"  Prompt-Centered Only OOF BA   : {ba_cent:.5f}", flush=True)
    print(f"  Nested-Cal Blended OOF BA     : {ba_blend:.5f}  (LogLoss {ll_blend:.5f})", flush=True)
    print(f"  Global Cal Params             : {summary['global_cal']}", flush=True)
    print("  Per-Class Recall:", flush=True)
    for k, v in per_class.items():
        print(f"    {k:24s}: {v:.4f}", flush=True)
    print("=" * 72, flush=True)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["stage1", "export_teacher", "stage2", "finalize"])
    ap.add_argument("--model_path", required=True, help="e.g. /work/models/qwen3-emb-8b")
    ap.add_argument("--data_dir", default="/tmp/ntl_data")
    ap.add_argument("--out_dir", required=True, help="Persistent OSS output dir, e.g. /work/ntl/outputs/qwen3_emb_8b_v20")
    ap.add_argument("--use_instruction", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--lora_alpha", type=int, default=128)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--grad_ckpt", type=int, default=0, help="0=off (fast on 96GB HBM), 1=on if OOM")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    # Stage 1
    ap.add_argument("--stage1_epochs", type=int, default=1)
    ap.add_argument("--stage1_bs", type=int, default=16)
    ap.add_argument("--stage1_grad_accum", type=int, default=2)
    ap.add_argument("--stage1_lr", type=float, default=1.5e-4)
    # Stage 2
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--stage2_epochs", type=int, default=4)
    ap.add_argument("--stage2_bs", type=int, default=16)
    ap.add_argument("--stage2_grad_accum", type=int, default=1)
    ap.add_argument("--stage2_lr", type=float, default=6.0e-5)
    ap.add_argument("--infer_bs", type=int, default=32)
    # Regularization & KD
    ap.add_argument("--label_smoothing", type=float, default=0.03)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--teacher_logits", default="", help="Stage-1 teacher logits .npy for KD")
    ap.add_argument("--teacher_oof", default="", help="Stage-2 OOF teacher logits .npy for KD")
    ap.add_argument("--teacher_out", default="/tmp/ntl_data/s1_teacher_8b.npy")
    ap.add_argument("--kd_alpha", type=float, default=0.0)
    ap.add_argument("--kd_temp", type=float, default=2.0)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "stage1":
        run_stage1(args)
    elif args.mode == "export_teacher":
        run_export_teacher(args)
    elif args.mode == "stage2":
        run_stage2(args)
    elif args.mode == "finalize":
        run_finalize(args)
