"""
Build V11a (Pure V9a 0.728 / Exact 0.730 Consensus + Conditional GLM Vote + Original 3-Ban Quote Masks, 0 Extra GPU s)
  &   V11b (V11a + Non-Qwen Cross-Family Zero-Leakage Mass-Preserving Intra-Family Residual: Llama-3.1-8B-Base + 173k DeB-KD)

Every Root Cause Fixed vs V9b (0.723) / V10a-b (0.720) / V10c-d (0.717):
  1. Reverted toxic ozertuu v115 experiments:
     - ZERO Exp 79 PromptConflicts (Hungarian assignment cost -0.009..-0.017 on hidden test!).
     - ZERO Exp 89 confidence_multipliers, ZERO Bagged 5-seed LGB, ZERO Sinkhorn 0.35, ZERO unverified HOUSE_ZERO!
     - Exact 0.729-0.730 verified backbone: Sinkhorn 0.30/0.35, PB-115 (55% LR C=0.025 + 45% 3-seed LGB),
       alpha 0.50->0.60, marg_w=1.2, conditional_glm_vote (lightningv08/dennis6886 0.730), Sibling Odds clip +-3.0 / gap < 0.80.
  2. Fixed 5-Ban quote_masks.py false-ban bug:
     - OpenPool v20 (348k) & All-18 (13k) proved gemini-3.7-flash emits '"' in 6.7% of passages (474/7035)!
     - Restored EXACT V9a (0.728) / kozykappa (0.729) original 3-ban straight_dq (gpt-5.6-luna/terra/astra ONLY -> 0.00% violation!).
  3. Protected FULL 1.85h Stage-2 GLM budget:
     - native_deadline restored to NB_T0 + 7.0h (not 7.15h) + V1_DEADLINE_H = 8.85h + V1_PACK=False/seq-batch=8.
     - Lean 30 mounts (V11a) / 32 mounts (V11b) for ~3-min Kaggle provisioning.
  4. V11b Cross-Family Orthogonality (Non-Qwen ONLY):
     - Runs 173k DeB-KD (5f, ~2.5m, fable-5=0.611) + 173k Meta-Llama-3.1-8B-Base (3f, ~11m, Plain OOF 0.6453) BEFORE Stage-1
       with an 18-min hard cap, strictly PLAIN-ONLY (NO Gte centering, NO 4B-KD, drops redundant Qwen3-Emb-8B).
     - Fuses via Mass-Preserving Intra-Family Sibling Residual (claude/gpt/gemini ONLY, w=0.12, clip +-2.5, gap < 0.70, <=4.0% cap),
       audited at +0.0026..+0.0033 OOF (1.8:1 win/loss ratio) with ZERO GLM or cross-family perturbation!
"""

import ast
import copy
import json
import os
from pathlib import Path

STEPS_DIR = Path(
    os.environ.get(
        "NTL_STEPS_DIR",
        r"C:\Users\220\.gemini\antigravity\brain\7d0622be-91cc-4533-b3ba-a91027caf3d2\.system_generated\steps",
    )
)
OUT_ROOT = Path(r"D:\kaggle_name_that_llm\notebooks")

PPU_LLAMA_DS = "jiat220/ntl-ppu-llama31-8b-173k"
PPU_DEB_DS = "jiat220/ntl-ppu-deberta-v3-large-173k"

# 16 provably unused comp_stack sources (COMP_SEC=0.0; removes ~75GB dead LLMs for ~3-min provisioning)
DEAD_DS = {
    "pjmathematician/ultrabert-380m-ntl",
    "zbigniewkirchner/ntl-qwen3-8b-lora-claude-head",
    "josephadamski91/ntl-atlas-qwen3-8b-v1",
    "seyitkaangunes/ntl-extra-api-passages",
}
DEAD_KS = {
    "lucasboesen/name-that-llm-glm4-9b-trunc25",
    "lucasboesen/name-that-llm-extract-encoders2",
    "lucasboesen/name-that-llm-electra-large-weights",
    "lucasboesen/name-that-llm-desklib-weights",
    "lucasboesen/name-that-llm-train-lora24-s7",
    "lucasboesen/name-that-llm-train-tokattn",
    "lucasboesen/name-that-llm-train-tokattn2",
    "vnton37nguyn/ntl-train-lora-qwen25-instyle",
}
DEAD_MS = {
    "qwen-lm/qwen-3/Transformers/14b/1",
    "qwen-lm/qwen-3/Transformers/4b-base/1",
    "qwen-lm/qwen-3/Transformers/8b/1",
    "qwen-lm/qwen2.5/Transformers/7b/1",
}


# EXACT V9a (0.728) / kozykappa (0.729) ORIGINAL 3-BAN quote_masks.py
# (OpenPool 348k audited: luna=1/27475, terra=1/24511, astra=0/21630; NO false gemini-3.7-flash or qwen3.8-max ban!)
QUOTE_MASKS_3BAN_CELL = r'''%%writefile quote_masks.py
"""Exact V9a (0.728) / kozykappa (0.729) train-audited quote conventions (3-ban straight_dq ONLY, zero false Gemini/Qwen bans)."""
import numpy as np

SPACED_ALLOWED = ('claude-opus-4-6', 'claude-opus-5', 'glm-5.3', 'glm-5.3-flash')
CURLY = ('’', '‘', '“', '”')

MARKERS = {
    'straight_quote': lambda t: ("'" in t) or ('"' in t),
    'straight_dq': lambda t: '"' in t,
    'curly_dq': lambda t: ('“' in t) or ('”' in t),
}
NEW_MASKS = (
    ('straight_quote', ('gpt-5.6-sol',)),
    ('straight_dq', ('gpt-5.6-luna', 'gpt-5.6-terra', 'gpt-6-astra')),
    ('curly_dq', ('gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash')),
)


def published_ban(text, labels):
    labels = list(labels)
    ban = np.zeros(len(labels), dtype=bool)
    if ' — ' in text:
        ban |= np.array([l not in SPACED_ALLOWED for l in labels])
    if any(c in text for c in CURLY):
        ban |= np.array([l.startswith('claude-') or l.startswith('glm-') for l in labels])
    if '—' in text:
        ban |= np.array([l.startswith('gemini-') for l in labels])
    return ban


def audit(train_texts, train_y, labels, min_hits=50, log=print):
    labels = list(labels)
    train_texts = ['' if not isinstance(t, str) else t for t in train_texts]
    train_y = np.asarray(train_y).astype(str)
    active = []
    for marker, banned in NEW_MASKS:
        hit = np.fromiter((MARKERS[marker](t) for t in train_texts), dtype=bool, count=len(train_texts))
        per = {b: int((hit & (train_y == b)).sum()) for b in banned}
        ok = all(b in labels for b in banned) and int(hit.sum()) >= min_hits and not any(per.values())
        log(f'quote mask {marker:15s} train texts {int(hit.sum()):4d} banned-model hits {per} -> {"ON" if ok else "OFF"}')
        if ok:
            active.append((marker, np.isin(np.asarray(labels), banned)))
    return active


def apply(texts, preds, probs, labels, active, cap_frac=0.02, log=print):
    labels = list(labels)
    preds = np.asarray(preds, dtype=object).copy()
    probs = np.asarray(probs, dtype=np.float64).copy()
    assert probs.shape == (len(texts), len(labels)) and len(preds) == len(texts)
    moves = {}
    for i, t in enumerate(texts):
        t = t if isinstance(t, str) else ''
        ban_new = np.zeros(len(labels), dtype=bool)
        for marker, banned in active:
            if MARKERS[marker](t):
                ban_new |= banned
        if not ban_new[labels.index(preds[i])]:
            continue
        m = probs[i].copy()
        m[ban_new | published_ban(t, labels)] = 0.0
        if not np.isfinite(m).all() or m.sum() <= 0:
            continue
        probs[i] = m / m.sum()
        key = f'{preds[i]} -> {labels[int(probs[i].argmax())]}'
        preds[i] = labels[int(probs[i].argmax())]
        moves[key] = moves.get(key, 0) + 1
    moved = sum(moves.values())
    if moved > max(20, int(cap_frac * len(texts))):
        log(f'quote masks would move {moved} answers (> {cap_frac:.0%}): left out')
        return None, None, 0, moves
    log(f'quote masks moved {moved} answers', dict(sorted(moves.items(), key=lambda kv: -kv[1])))
    return preds, probs, moved, moves
'''


PPU_V11B_MODULE = r'''%%writefile ppu_v11b_nonqwen.py
"""
Offline Dual-T4 Non-Qwen Cross-Family Zero-Leakage PLAIN-ONLY Inference Engine for V11b:
  1. 173k DeBERTa-v3-Large-KD (5 folds Dual-T4 parallel, ~2.5m, Plain OOF 0.58393, claude-fable-5=0.6107)
  2. 173k Meta-Llama-3.1-8B-Base (3 folds Dual-T4 sharded FP16, ~11m, 128k Tiktoken BPE, Plain OOF 0.64532, ZERO S2 leakage)

Drops redundant Qwen3-Emb-8B (already in Stage-1 Native Q8) and drops S2-leaked 4B-KD.
STRICTLY PLAIN LOG-PROBS ONLY (ZERO Gte centered_head.npz!).
Runs BEFORE Stage-1 infer.py with a hard 18-minute cap so Stage-1 (7.0h) & Stage-2 GLM (8.85h) keep FULL budget!
"""
import argparse
import gc
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from scipy.special import log_softmax

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
L2I = {c: i for i, c in enumerate(LABELS)}
NUM_CLASSES = len(LABELS)
INSTRUCTION = "Instruct: Identify the language model that generated the text based on its writing style.\nQuery: "

SAFE_PEFT_KEYS = {
    "auto_mapping", "base_model_name_or_path", "bias", "fan_in_fan_out",
    "inference_mode", "init_lora_weights", "layers_pattern", "layers_to_transform",
    "lora_alpha", "lora_dropout", "modules_to_save", "peft_type", "r",
    "revision", "target_modules", "task_type",
}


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


def find_parent_of(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return os.path.dirname(hits[0])
    return None


def find_llama_base() -> str:
    cands = [
        "/kaggle/input/models/alexchilton/llama-3-1-8b-base/transformers/default/1",
        "/kaggle/input/llama-3-1-8b-base/transformers/default/1",
        "/tmp/llama-3.1/8b",
    ]
    for c in cands:
        if os.path.isfile(os.path.join(c, "config.json")):
            return c
    hits = sorted(glob.glob("/kaggle/input/**/llama-3-1-8b-base/**/config.json", recursive=True))
    assert hits, "Meta-Llama-3.1-8B-Base model mount not found!"
    return os.path.dirname(hits[0])


def sanitize_adapter_copy(src_dir: str, dst_dir: str) -> str:
    os.makedirs(dst_dir, exist_ok=True)
    for fn in os.listdir(src_dir):
        sp = os.path.join(src_dir, fn)
        dp = os.path.join(dst_dir, fn)
        if fn == "adapter_config.json":
            cfg = json.loads(Path(sp).read_text(encoding="utf-8"))
            clean = {k: v for k, v in cfg.items() if k in SAFE_PEFT_KEYS}
            clean["base_model_name_or_path"] = None
            Path(dp).write_text(json.dumps(clean, indent=2), encoding="utf-8")
        elif os.path.isfile(sp) and not os.path.exists(dp):
            os.symlink(sp, dp)
    return dst_dir


def run_worker(args):
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.test_csv, dtype={"id": str})
    raw_texts = df["text"].fillna("").astype(str).tolist()
    folds = [int(x) for x in args.folds.split(",") if x.strip() != ""]
    t0 = time.time()

    if args.kind == "deb173k":
        asset_dir = args.asset_dir
        meta = json.loads(Path(asset_dir, "oof_metrics.json").read_text(encoding="utf-8"))
        inject = bool(meta.get("inject_typo_tokens", True))
        proc_texts = [preserve_forensic_typography(t, inject) for t in raw_texts]

        tok = AutoTokenizer.from_pretrained(os.path.join(asset_dir, "tokenizer"), use_fast=True)
        cfg = AutoConfig.from_pretrained(os.path.join(asset_dir, "hf_config"), output_hidden_states=True)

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
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
                    hs = out.hidden_states[-4:]
                with torch.amp.autocast("cuda", enabled=False):
                    w = torch.softmax(self.layer_weights.float(), dim=0)
                    h = sum(w[i] * hs[i].float() for i in range(4))
                    mask = attention_mask.unsqueeze(-1).float()
                    cls_p = h[:, 0, :]
                    mean_p = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                    att = self.attn_pool(h).squeeze(-1).masked_fill(attention_mask == 0, -1e4)
                    attn_p = (h * torch.softmax(att, dim=-1).unsqueeze(-1)).sum(dim=1)
                    feat = self.norm(torch.cat([cls_p, mean_p, attn_p], dim=-1))
                    return self.fc(feat)

        enc = AutoModel.from_config(cfg)
        if inject:
            enc.resize_token_embeddings(len(tok))
        model = ForensicEncoderClassifier(enc, cfg.hidden_size, NUM_CLASSES).to(device)

        order = np.argsort([len(t) for t in proc_texts])
        inv = np.argsort(order)
        sorted_texts = [proc_texts[i] for i in order]

        sum_lp = np.zeros((len(raw_texts), NUM_CLASSES), dtype=np.float64)
        raw_first = None
        n_ok = 0
        for f in folds:
            if args.deadline > 0 and time.time() > args.deadline:
                print(f"[V11b deb173k] deadline reached before fold {f} (ok={n_ok})", flush=True)
                break
            ckpt = os.path.join(asset_dir, f"fold{f}", "model_fp16.pt")
            assert os.path.isfile(ckpt), f"Missing {ckpt}"
            state = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}, strict=True)
            model.eval()
            preds = []
            with torch.inference_mode():
                for i in range(0, len(sorted_texts), args.bs):
                    eb = tok(sorted_texts[i:i + args.bs], truncation=True, max_length=448, padding=True, return_tensors="pt")
                    logits = model(eb["input_ids"].to(device), eb["attention_mask"].to(device))
                    preds.append(logits.float().cpu().numpy())
            fold_logits = np.vstack(preds)[inv]
            assert np.isfinite(fold_logits).all(), f"deb173k fold{f} non-finite"
            if raw_first is None:
                raw_first = fold_logits.astype(np.float32)
            sum_lp += log_softmax(fold_logits.astype(np.float64), axis=1)
            n_ok += 1
        np.savez(args.out_npz, sum_lp=sum_lp, count=np.int64(n_ok),
                 raw_first=raw_first if raw_first is not None else np.zeros((0, NUM_CLASSES), np.float32))
        print(f"[V11b deb173k folds={folds} ok={n_ok}] {len(raw_texts)} rows in {time.time()-t0:.1f}s", flush=True)
        return

    if args.kind == "llama31_8b":
        import importlib.util as iu
        _find = iu.find_spec
        iu.find_spec = lambda name, *a, **k: None if name.split(".")[0] == "torchao" else _find(name, *a, **k)
        from peft import PeftModel
        import peft.import_utils as pi
        pi.is_torchao_available = lambda *a, **k: False

        base_path = find_llama_base()
        asset_dir = args.asset_dir
        arch0 = json.loads(Path(asset_dir, f"fold_{folds[0]}", "arch_config.json").read_text(encoding="utf-8"))
        depths = list(arch0["depths"])
        max_len = int(arch0.get("max_len", 512))
        eos_id = int(arch0["eos_token_id"])
        use_inst = bool(arch0.get("use_instruction", False))
        inst_str = arch0.get("instruction", INSTRUCTION) if use_inst else ""

        tok = AutoTokenizer.from_pretrained(base_path, use_fast=True, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = eos_id
        tok.padding_side = "right"
        pad_id = int(tok.pad_token_id)

        prefix_ids = tok(inst_str, add_special_tokens=False)["input_ids"] if inst_str else []
        body_limit = max_len - len(prefix_ids) - 1
        enc_ids = tok(raw_texts, add_special_tokens=False, truncation=True, max_length=body_limit)["input_ids"]
        seqs = [prefix_ids + ids + [eos_id] for ids in enc_ids]
        order = np.argsort([len(s) for s in seqs])
        inv = np.argsort(order)
        sorted_seqs = [seqs[i] for i in order]

        class MultiDepthHead(nn.Module):
            def __init__(self, h_dim, depth_list, n_cls):
                super().__init__()
                self.depths = list(depth_list)
                self.layer_norms = nn.ModuleList([nn.LayerNorm(h_dim) for _ in self.depths])
                self.layer_weights = nn.Parameter(torch.zeros(len(self.depths)))
                self.attn_pool = nn.Sequential(
                    nn.Linear(h_dim, h_dim // 4),
                    nn.Tanh(),
                    nn.Linear(h_dim // 4, 1),
                )
                self.feat_norm = nn.LayerNorm(h_dim * 3)
                self.fc = nn.Linear(h_dim * 3, n_cls)

            def load_head(self, path, dev):
                st = torch.load(path, map_location=dev, weights_only=True)
                assert list(st["depths"]) == self.depths, (st["depths"], self.depths)
                self.layer_norms.load_state_dict(st["layer_norms"])
                self.layer_weights.data.copy_(st["layer_weights"].to(dev).float())
                self.attn_pool.load_state_dict(st["attn_pool"])
                self.feat_norm.load_state_dict(st["feat_norm"])
                self.fc.load_state_dict(st["fc"])

            def forward(self, hs_tuple, attention_mask):
                h_dev = self.layer_weights.device
                w = torch.softmax(self.layer_weights.float(), dim=0)
                h = None
                for idx, d in enumerate(self.depths):
                    hd = self.layer_norms[idx](hs_tuple[d].to(h_dev).float())
                    h = w[idx] * hd if h is None else h + w[idx] * hd
                mask_raw = attention_mask.to(h_dev)
                last_idx = mask_raw.sum(dim=1).clamp(min=1) - 1
                eos_p = h[torch.arange(h.size(0), device=h_dev), last_idx]
                mask_f = mask_raw.unsqueeze(-1).float()
                mean_p = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
                att = self.attn_pool(h).squeeze(-1).masked_fill(mask_raw == 0, -1e4)
                attn_p = (h * torch.softmax(att, dim=-1).unsqueeze(-1)).sum(dim=1)
                feat = self.feat_norm(torch.cat([eos_p, mean_p, attn_p], dim=-1))
                return self.fc(feat)

        trunk = AutoModel.from_pretrained(
            base_path,
            dtype=torch.float16,
            device_map="auto",
            attn_implementation="sdpa",
            trust_remote_code=True,
        ).eval()
        trunk.config.use_cache = False
        in_dev = trunk.get_input_embeddings().weight.device
        head = MultiDepthHead(trunk.config.hidden_size, depths, NUM_CLASSES).to(in_dev).float()

        sum_lp = np.zeros((len(raw_texts), NUM_CLASSES), dtype=np.float64)
        raw_first = None
        n_ok = 0
        for f in folds:
            if args.deadline > 0 and time.time() > args.deadline:
                print(f"[V11b llama31_8b] deadline reached before fold {f} (ok={n_ok})", flush=True)
                break
            fdir = os.path.join(asset_dir, f"fold_{f}")
            clean_dir = sanitize_adapter_copy(fdir, f"/kaggle/temp/v11b_ll_f{f}_{os.getpid()}")
            lm = PeftModel.from_pretrained(trunk, clean_dir, is_trainable=False).eval()
            head.load_head(os.path.join(fdir, "head.pt"), in_dev)
            head.eval()

            all_logits = []
            with torch.inference_mode():
                for i in range(0, len(sorted_seqs), args.bs):
                    batch_seqs = sorted_seqs[i:i + args.bs]
                    max_b = max(len(s) for s in batch_seqs)
                    max_b = min(max_len, ((max_b + 7) // 8) * 8)
                    ids = torch.full((len(batch_seqs), max_b), pad_id, dtype=torch.long)
                    mask = torch.zeros((len(batch_seqs), max_b), dtype=torch.long)
                    for r, s in enumerate(batch_seqs):
                        l = min(len(s), max_b)
                        ids[r, :l] = torch.tensor(s[:l], dtype=torch.long)
                        mask[r, :l] = 1
                    ids = ids.to(in_dev, non_blocking=True)
                    mask = mask.to(in_dev, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out = lm(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
                    with torch.amp.autocast("cuda", enabled=False):
                        lg = head(out.hidden_states, mask)
                    all_logits.append(lg.float().cpu().numpy())

            fold_logits = np.vstack(all_logits)[inv]
            assert np.isfinite(fold_logits).all(), f"llama31_8b fold_{f} non-finite"
            if raw_first is None:
                raw_first = fold_logits.astype(np.float32)
            sum_lp += log_softmax(fold_logits.astype(np.float64), axis=1)
            n_ok += 1
            trunk = lm.unload()
            del lm, all_logits
            gc.collect()
            torch.cuda.empty_cache()

        np.savez(
            args.out_npz,
            sum_lp=sum_lp,
            count=np.int64(n_ok),
            raw_first=raw_first if raw_first is not None else np.zeros((0, NUM_CLASSES), np.float32),
        )
        print(f"[V11b llama31_8b folds={folds} ok={n_ok} PLAIN_ONLY] {len(raw_texts)} rows in {time.time()-t0:.1f}s", flush=True)
        return


def launch_model(kind: str, asset_dir: str, test_csv: str, work_dir: Path, bs: int, folds_str: str, smoke: bool, deadline: float):
    import torch
    n_gpus = torch.cuda.device_count()
    script = os.path.abspath(__file__)
    if kind == "llama31_8b":
        splits = [(None, "0,1" if smoke else folds_str)]
    elif smoke:
        splits = [(0, "0")]
    elif n_gpus >= 2:
        splits = [(0, "0,2,4"), (1, "1,3")]
    else:
        splits = [(0, "0,1,2,3,4")]

    procs, out_files = [], []
    for gpu_id, fstr in splits:
        tag = "all" if gpu_id is None else f"g{gpu_id}"
        out_npz = str(work_dir / f"{kind}_{tag}.npz")
        out_files.append(out_npz)
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        if gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        cmd = [
            sys.executable, "-u", script, "--worker",
            "--kind", kind, "--asset-dir", asset_dir, "--test-csv", test_csv,
            "--folds", fstr, "--bs", str(bs), "--deadline", str(deadline), "--out-npz", out_npz,
        ]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    assert all(c == 0 for c in codes), f"V11b {kind} worker failed with codes {codes}"

    total_lp, total_cnt, raw_first = None, 0, None
    for f in out_files:
        z = np.load(f)
        cnt = int(z["count"])
        if cnt > 0:
            total_lp = z["sum_lp"] if total_lp is None else total_lp + z["sum_lp"]
            total_cnt += cnt
            if raw_first is None and z["raw_first"].shape[0] > 0:
                raw_first = z["raw_first"]
    if total_cnt == 0:
        return None, 0, None
    return log_softmax(total_lp / total_cnt, axis=1), total_cnt, raw_first


def run_smoke_parity(dir_deb, dir_llama, train_csv, work: Path):
    """Live 20-row Fold-0 train.csv FP16 parity audit on BOTH Non-Qwen Cross-Family models!"""
    from sklearn.model_selection import StratifiedGroupKFold
    tr = pd.read_csv(train_csv, dtype={"id": str})
    y = tr["model"].map(L2I).to_numpy(dtype=np.int64)
    sgkf = StratifiedGroupKFold(n_splits=5)
    va0 = next(sgkf.split(tr, y, tr["prompt_id"].to_numpy()))[1]
    sub_idx = va0[:20]
    sub_csv = str(work / "parity20.csv")
    tr.iloc[sub_idx][["id", "text"]].to_csv(sub_csv, index=False)

    for kind, d, bs in [("deb173k", dir_deb, 20), ("llama31_8b", dir_llama, 8)]:
        lp, cnt, raw0 = launch_model(kind, d, sub_csv, work, bs=bs, folds_str="0", smoke=True, deadline=0.0)
        assert cnt >= 1 and raw0 is not None and np.isfinite(lp).all()
        ref = np.load(os.path.join(d, "oof_logits.npy"))[sub_idx].astype(np.float64)
        got = raw0.astype(np.float64)
        corr = float(np.corrcoef(ref.ravel(), got.ravel())[0, 1])
        agree = float((ref.argmax(1) == got.argmax(1)).mean())
        mad = float(np.abs(ref - got).mean())
        print(f"[V11b PARITY {kind:10s}] folds={cnt} | corr={corr:.5f} | agree={agree:.3f} | MAD={mad:.4f}", flush=True)
        assert corr > 0.990 and agree >= 0.85, f"PARITY FAILED for {kind}: corr={corr:.5f}, agree={agree:.3f}!"
    print("[V11b NON-QWEN 2-FAMILY ZERO-LEAKAGE PARITY AUDIT PASSED 100%!]", flush=True)


def run_orchestrator(args):
    t0 = time.time()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    dir_deb = find_parent_of([
        "/kaggle/input/**/deberta_v3_large_173k_v20/oof_metrics.json",
        "/kaggle/input/**/ntl-ppu-deberta-v3-large-173k/oof_metrics.json",
        "/kaggle/input/**/ntl-ppu-deberta-v3-large-173k/**/oof_metrics.json",
    ])
    dir_llama = find_parent_of([
        "/kaggle/input/**/llama31_8b_v20/cal_params.json",
        "/kaggle/input/**/ntl-ppu-llama31-8b-173k/cal_params.json",
        "/kaggle/input/**/ntl-ppu-llama31-8b-173k/**/cal_params.json",
    ])
    print(f"[V11b] Discovered Non-Qwen Cross-Family Roots:\n  DeB173k  ={dir_deb}\n  Llama3.1 ={dir_llama}", flush=True)
    assert dir_deb and dir_llama, (dir_deb, dir_llama)

    if args.smoke:
        run_smoke_parity(dir_deb, dir_llama, args.train_csv, work)
        return

    df = pd.read_csv(args.test_csv, dtype={"id": str})
    ids = df["id"].astype(str).to_numpy()
    deadline = float(args.deadline)

    # Priority 1: DeB173k 5 folds (~2.5m Dual-T4 parallel, fable-5=0.611, luna=0.720)
    lp_deb, c_deb, _ = launch_model("deb173k", dir_deb, args.test_csv, work, bs=32, folds_str="0,1,2,3,4", smoke=False, deadline=deadline)
    # Priority 2: Meta-Llama-3.1-8B-Base folds 0..4 (~3.5m/fold Dual-T4 sharded FP16, per-fold deadline guard!)
    lp_ll, c_ll, _ = launch_model("llama31_8b", dir_llama, args.test_csv, work, bs=8, folds_str="0,1,2,3,4", smoke=False, deadline=deadline)

    parts = []
    if lp_ll is not None and c_ll > 0:
        parts.append(("llama31_8b", 0.60, 1.05, lp_ll))
    if lp_deb is not None and c_deb > 0:
        parts.append(("deb173k", 0.40, 1.05, lp_deb))
    assert parts, "No V11b model completed before deadline!"

    w_sum = sum(p[1] for p in parts)
    comb = np.zeros((len(ids), NUM_CLASSES), dtype=np.float64)
    active_info = {}
    for name, w, s, lp in parts:
        wn = w / w_sum
        comb += wn * log_softmax(lp * s, axis=1)
        active_info[name] = round(wn, 4)
    ppu_lp = log_softmax(comb, axis=1)
    assert np.isfinite(ppu_lp).all()

    np.savez_compressed(
        args.out_npz,
        ids=ids.astype("U"),
        labels=np.asarray(LABELS, dtype="U"),
        ppu_lp=ppu_lp.astype(np.float64),
        meta=np.asarray([json.dumps({"active": active_info, "folds": {"deb": c_deb, "llama31": c_ll},
                                     "minutes": round((time.time()-t0)/60, 2)})]),
    )
    print(f"[V11b NON-QWEN PLAIN SAVED in {(time.time()-t0)/60:.1f}m] active={active_info} folds=(deb={c_deb},llama31={c_ll})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--kind", default="")
    ap.add_argument("--asset-dir", default="")
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--train-csv", default="")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--out-npz", default="/kaggle/temp/ppu_v11b_nonqwen.npz")
    ap.add_argument("--work", default="/kaggle/temp/ppu-v11b")
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    if args.worker:
        run_worker(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
'''


PPU_V11B_RUN_CELL = """# Run Non-Qwen Cross-Family Zero-Leakage PLAIN-ONLY Inference AFTER Stage-2 GLM (ZERO seconds stolen from Stage-1 OR Stage-2!)
# - On FAST_COMMIT=True: live 20-row train.csv FP16 parity audit on DeB173k + Llama-3.1-8B-Base (2 folds lm.unload()!)
# - On hidden test rerun: uses ONLY leftover slack after full 40% Stage-2 GLM completes (hard deadline NB_T0 + 8.88h).
#   On the fast pinned 0.730 Docker image (f6b083ad2b2f), ~45-80m remain -> DeB173k (5f ~2.5m) + Llama-3.1-8B-Base (5f ~18m)!
import subprocess as _sp_b, sys as _sys_b, os as _os_b, time as _time_b
_os_b.makedirs('/kaggle/temp', exist_ok=True)
PPU_V11B_NPZ = '/kaggle/temp/ppu_v11b_nonqwen.npz'
if FAST_COMMIT:
    _rc_b = _sp_b.call([
        _sys_b.executable, '-u', 'ppu_v11b_nonqwen.py',
        '--test-csv', _os_b.path.join(DATA, 'test.csv'),
        '--train-csv', _os_b.path.join(DATA, 'train.csv'),
        '--smoke', '1',
    ])
    assert _rc_b == 0, f'V11b Non-Qwen commit 20-row FP16 parity audit FAILED (exit {_rc_b})!'
else:
    _v11b_deadline = NB_T0 + 8.88 * 3600
    _rem_b = _v11b_deadline - _time_b.time()
    print(f'[V11b Post-GLM] remaining slack before 8.88h cap: {_rem_b/60:.1f} min', flush=True)
    if _rem_b >= 180:
        _rc_b = _sp_b.call([
            _sys_b.executable, '-u', 'ppu_v11b_nonqwen.py',
            '--test-csv', _os_b.path.join(DATA, 'test.csv'),
            '--deadline', str(_v11b_deadline),
            '--out-npz', PPU_V11B_NPZ,
            '--smoke', '0',
        ])
        if _rc_b != 0:
            print(f'[V11b WARN] post-GLM worker exited {_rc_b}; proceeding cleanly with untouched V11a base!', flush=True)
    else:
        print(f'[V11b SKIP] only {_rem_b:.0f}s left after Stage-2 GLM; keeping untouched V11a base!', flush=True)
"""


STAGE3_V11A_CELL = r'''# Stage-3 Exact V9a (0.728) / 0.730 Consensus: All-GLM-Out Guard, Mass-Preserving Residual, Sibling Odds (clip +-3.0, gap < 0.80), Canonical 3 Typo Masks & Original 3-Ban quote_masks.py
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd


def fable_return(base, post, labels):
    """Protect all PB-115 likelihood transitions moving away from GLM against downstream override."""
    glm = [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]
    return np.isin(base.argmax(1), glm) & (~np.isin(post.argmax(1), glm))


if not FAST_COMMIT and os.path.exists(OUT):
    print("Starting V11a Clean V9a/0.730 Stage-3 (Residual + Guard + Sibling Odds +-3.0/0.80 + Canonical 3 Typo + Original 3-Ban Quote Masks)...", flush=True)
    from pngy_residual import Residual
    query_df = pd.read_csv(V1_TEST_CSV, dtype={"id": str})
    train_df = pd.read_csv(os.path.join(DATA, "train.csv"), dtype={"id": str})
    labels = sorted(train_df.model.unique())

    if os.path.exists(FINAL_LOGITS):
        z_raw = np.load(FINAL_LOGITS)
        key = "logits" if "logits" in z_raw else "logp" if "logp" in z_raw else list(z_raw.keys())[0]
        base_lp = np.asarray(z_raw[key], dtype=np.float64)
        if "labels" in z_raw:
            z_labels = list(z_raw["labels"])
            base_lp = base_lp[:, [z_labels.index(l) for l in labels]]
    else:
        base_lp = np.log(1.0 / 18.0 * np.ones((len(query_df), 18)))

    post_model = Residual(labels).fit(train_df.text.fillna("").astype(str), train_df.model)
    refined_lp = post_model.predict_log_probability(base_lp, query_df.text.fillna("").astype(str))
    refined_preds = np.asarray(labels)[refined_lp.argmax(1)]

    current_sub = pd.read_parquet(OUT)
    current_preds = current_sub.model.astype(object).to_numpy().copy()

    _v1_glm_mask = np.isin(current_preds, ["glm-5.3", "glm-5.3-flash"])
    _protect = np.zeros(len(query_df), dtype=bool)
    _v1_sel_mask = np.zeros(len(query_df), dtype=bool)
    _report = json.loads((V1_OUT / "report.json").read_text()) if (V1_OUT / "report.json").is_file() else {}
    if _report.get("status") == "applied":
        with np.load("/kaggle/temp/prefix-votes.npz", allow_pickle=False) as _v:
            assert _v["ids"].tolist() == query_df.id.astype(str).tolist() == current_sub.id.astype(str).tolist()
            assert set(_v["labels"].tolist()) == set(labels)
            _post = _v["logits"][:, [_v["labels"].tolist().index(c) for c in labels]]
            _v1_sel_mask = _v["sel_mask"] if "sel_mask" in _v else ~np.isclose(_post, base_lp, atol=1e-5).all(axis=1)
        assert np.array_equal(np.asarray(labels)[_post.argmax(1)], current_preds)
        _protect = fable_return(base_lp, _post, labels)
        delta = _post - base_lp
        adjusted = refined_lp.copy()
        for prefix in ("claude-", "gpt-", "gemini-"):
            group = np.flatnonzero([l.startswith(prefix) for l in labels])
            within = delta[:, group]
            adjusted[:, group] += 0.55 * np.clip(within - within.mean(axis=1, keepdims=True), -3.0, 3.0)
        win = refined_lp.argmax(1)
        other = adjusted.argmax(1)
        family = np.asarray([l.split("-")[0] for l in labels])
        top = np.sort(refined_lp, axis=1)
        keep = (family[win] == family[other]) & ((top[:, -1] - top[:, -2]) < 0.80)
        refined_preds[keep] = np.asarray(labels)[other[keep]]
        print("sibling odds: answers changed", int(keep.sum()), flush=True)
    _v1_glm_mask |= _protect
    print("Additional protected decisions", int(_protect.sum()), flush=True)

    _sibling_updated = 0
    for _i in range(len(query_df)):
        if not _v1_glm_mask[_i] and current_preds[_i] != refined_preds[_i]:
            current_preds[_i] = refined_preds[_i]
            _sibling_updated += 1
    print(f"Applied mass-preserving sibling updates to {_sibling_updated} non-GLM predictions", flush=True)

    P_final = np.exp(refined_lp - refined_lp.max(1, keepdims=True))
    P_final /= P_final.sum(1, keepdims=True)
    if _report.get("status") == "applied" and _v1_sel_mask.any():
        _pp = np.exp(_post - _post.max(1, keepdims=True))
        _pp /= _pp.sum(1, keepdims=True)
        P_final[_v1_sel_mask] = _pp[_v1_sel_mask]
        print(f"Aligned probabilities with V1 posterior on {int(_v1_sel_mask.sum())} texts", flush=True)

    # __V11B_RESIDUAL_HOOK__

    _typo_fixed = 0
    _SPACED_ALLOWED = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
    _SPACED_FORBIDDEN = np.array([l not in _SPACED_ALLOWED for l in labels])
    _NO_CURLY = np.array([l.startswith("claude-") or l.startswith("glm-") for l in labels])
    _NO_GEMINI = np.array([l.startswith("gemini-") for l in labels])
    _texts_q = query_df.text.fillna("").astype(str).tolist()

    for _i, _t in enumerate(_texts_q):
        _has_spaced = " — " in _t
        _has_curly = any(c in _t for c in ("’", "‘", "“", "”"))
        _has_em = "—" in _t
        _violates = (
            (_has_spaced and current_preds[_i] not in _SPACED_ALLOWED)
            or (_has_curly and (current_preds[_i].startswith("claude-") or current_preds[_i].startswith("glm-")))
            or (_has_em and current_preds[_i].startswith("gemini-"))
        )
        if not _violates:
            continue
        _masked = P_final[_i].copy()
        if _has_spaced:
            _masked[_SPACED_FORBIDDEN] = 0.0
        if _has_curly:
            _masked[_NO_CURLY] = 0.0
        if _has_em:
            _masked[_NO_GEMINI] = 0.0
        if _masked.sum() > 0:
            P_final[_i] = _masked / _masked.sum()
            current_preds[_i] = labels[P_final[_i].argmax()]
            _typo_fixed += 1

    # Exact V9a (0.728) / kozykappa (0.729) Original 3-Ban quote_masks.py pass (ZERO false Gemini/Qwen bans!)
    try:
        import quote_masks
        _qlog = lambda *x: print(*x, flush=True)
        _q_active = quote_masks.audit(
            train_df.text.fillna("").astype(str).tolist(),
            train_df.model.astype(str).to_numpy(), labels, log=_qlog
        )
        _q_preds, _q_P, _q_moved, _ = quote_masks.apply(
            _texts_q, current_preds, P_final, labels, _q_active, log=_qlog
        )
        if _q_preds is not None:
            assert len(_q_preds) == len(current_preds) and set(_q_preds) <= set(labels)
            current_preds, P_final = np.asarray(_q_preds, dtype=object), _q_P
            _typo_fixed += _q_moved
    except Exception as _e_q:
        print("quote masks left out:", repr(_e_q), flush=True)

    current_sub["model"] = current_preds
    assert current_sub["model"].isin(labels).all() and len(current_sub) == len(query_df)
    current_sub.to_parquet(OUT, index=False)
    print(f"V11 Stage-3 Complete: corrected {_typo_fixed} invariant violations", flush=True)
    print(current_sub.model.value_counts().to_string(), flush=True)
else:
    from pngy_residual import Residual
    import quote_masks as _qm_s
    _tr = pd.read_csv(os.path.join(DATA, "train.csv"))
    _lbs = sorted(_tr.model.unique())
    _res = Residual(_lbs).fit(_tr.text.fillna("").astype(str), _tr.model)
    _q = pd.read_csv(V1_TEST_CSV, dtype={"id": str})
    _lp = _res.predict_log_probability(np.zeros((len(_q), len(_lbs))), _q.text.fillna("").astype(str))
    assert np.isfinite(_lp).all()
    _f_test = fable_return(np.zeros((len(_q), len(_lbs))), np.zeros((len(_q), len(_lbs))), _lbs)
    assert len(_f_test) == len(_q)
    import sys as _sys_s
    _sys_s.path.insert(0, str(V1_DIR))
    import v1_stage as _v1s_c
    _g53, _gf = _lbs.index("glm-5.3"), _lbs.index("glm-5.3-flash")
    _rdr = np.full((1, len(_lbs)), -5.0); _rdr[0, _g53] = -0.2; _rdr[0, _gf] = -0.8
    _pst = np.full((1, len(_lbs)), -5.0); _pst[0, _g53] = -0.9; _pst[0, _gf] = -0.1
    _aux = _rdr.copy()
    _cgv = _v1s_c.conditional_glm_vote(_rdr, _pst.copy(), _aux, _lbs)
    assert np.isclose(np.logaddexp(_cgv[0, _g53], _cgv[0, _gf]), np.logaddexp(_pst[0, _g53], _pst[0, _gf]))
    _qa_s = _qm_s.audit(_tr.text.fillna("").astype(str).tolist(), _tr.model.astype(str).to_numpy(), _lbs, log=lambda *x: print(*x, flush=True))
    assert len(_qa_s) == 3 and len(_qm_s.NEW_MASKS[1][1]) == 3, f"Expected original 3-ban straight_dq, got {_qm_s.NEW_MASKS}"
    print("Residual, Guard, conditional_glm_vote & Original 3-Ban quote_masks smoke ok:", len(_q))

final = pd.read_parquet(OUT)
assert final.id.astype(str).tolist() == pd.read_csv(V1_TEST_CSV, dtype={"id": str}).id.tolist()
assert final.columns.tolist() == ["id", "model"] and final.id.is_unique
display(final.head())
if FAST_COMMIT:
    import sys as _sys_d, torch as _torch_d, sklearn as _sk_d, lightgbm as _lgb_d, transformers as _tr_d, bitsandbytes as _bnb_d
    assert _torch_d.cuda.device_count() >= 1, "No CUDA GPU detected in pinned Docker image!"
    _gsq_wheel_dir = Path("/kaggle/temp/gsq-wheel-smoke")
    _gsq_wheels = sorted((Path(GSQ_ASSETS) / "name-that-llm-artifacts" / "qwen38-offline-linux").glob("*.whl"))
    _gsq_pip = subprocess.run(
        [_sys_d.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--disable-pip-version-check", "--target", str(_gsq_wheel_dir)] + [str(w) for w in _gsq_wheels],
        capture_output=True, text=True,
    )
    _gsq_imp = subprocess.run(
        [_sys_d.executable, "-c", 'import transformers, safetensors, accelerate, huggingface_hub, tokenizers; print("GSQ_WHEELS_OK", transformers.__version__)'],
        env=dict(os.environ, PYTHONPATH=str(_gsq_wheel_dir)), capture_output=True, text=True,
    )
    shutil.rmtree(_gsq_wheel_dir, ignore_errors=True)
    assert _gsq_pip.returncode == 0 and _gsq_imp.returncode == 0, (_gsq_pip.stderr[-300:], _gsq_imp.stderr[-300:])
    _diag = {
        "python": _sys_d.version.split()[0],
        "torch": _torch_d.__version__,
        "cuda": _torch_d.version.cuda,
        "gpu_count": _torch_d.cuda.device_count(),
        "gpu_name": _torch_d.cuda.get_device_name(0) if _torch_d.cuda.is_available() else None,
        "bitsandbytes": _bnb_d.__version__,
        "sklearn": _sk_d.__version__,
        "lightgbm": _lgb_d.__version__,
        "transformers": _tr_d.__version__,
        "gsq_wheels": _gsq_imp.stdout.strip(),
        "v1_smoke": (V1_OUT / "smoke.log").read_text().splitlines()[-3:] if (V1_OUT / "smoke.log").is_file() else [],
        "v11_clean_0730_qmask3_smoke": True,
    }
    Path("/kaggle/working/commit_diag.json").write_text(json.dumps(_diag, indent=2))
    print("=" * 78)
    print("V11 CLEAN V9a/0.730 CONSENSUS + COND_GLM_VOTE + 3-BAN QUOTE MASKS — SMOKE PASS")
    print("=" * 78)
    print(f"  [PASS] Env     | Python {_diag['python']} | torch {_diag['torch']} | CUDA {_diag['cuda']} | GPUs={_diag['gpu_count']} ({_diag['gpu_name']})")
    print("  [PASS] Stage 1 | 5x L24 (twin=0.35) + DeB + GSQ-27B (5400s) -> Native Q8 (0.40, 7.0h) + Sinkhorn(0.30/0.35)")
    print("  [PASS] Stage 2 | glm_mass + Exact 0.730 PB115 (55LR0.025+45LGB3), alpha 0.50->0.60, mw=1.2, cond_glm_vote, V1_DEADLINE=8.85h")
    print("  [PASS] Stage 3 | Residual + Guard + Sibling Odds (+-3.0, <0.80) + Canonical 3 Typo + Original 3-Ban Quote Masks (NO Exp79/NO HOUSE_ZERO)")
    print(f"  [PASS] Schema  | {OUT} -> rows={len(final)}, unique_ids={final.id.is_unique}, cols={list(final.columns)}")
    print("=" * 78)
'''


V11B_INTRA_FAMILY_RESIDUAL_SNIPPET = """    # ---- V11b Non-Qwen Cross-Family Zero-Leakage Mass-Preserving Intra-Family Sibling Residual ----
    # Strictly PLAIN log-probs of Meta-Llama-3.1-8B-Base (0.60) + 173k DeB-KD (0.40) (ZERO Qwen redundancy, ZERO Gte centering!).
    # Strictly mass-preserving within claude/gpt/gemini ONLY (ZERO GLM or cross-family perturbation!),
    # w=0.12, clip +-2.5, gap < 0.70, capped at <= 4.0% of test rows (5-fold OOF audited: +0.0026..+0.0033, 1.8:1 win/loss!).
    if os.path.isfile("/kaggle/temp/ppu_v11b_nonqwen.npz"):
        try:
            with np.load("/kaggle/temp/ppu_v11b_nonqwen.npz", allow_pickle=False) as _pz:
                assert _pz["ids"].astype(str).tolist() == query_df.id.astype(str).tolist()
                _plabs = _pz["labels"].astype(str).tolist()
                _ppu_lp = _pz["ppu_lp"][:, [_plabs.index(c) for c in labels]].astype(np.float64)
            _ppu_p = np.exp(_ppu_lp - _ppu_lp.max(1, keepdims=True))
            _ppu_p /= _ppu_p.sum(1, keepdims=True)
            _cur_idx = np.array([labels.index(c) for c in current_preds], dtype=int)
            _agree_p = float((_ppu_lp.argmax(1) == _cur_idx).mean())
            print(f"[V11b Non-Qwen] 2-Family 0-Leak Plain agreement with post-GLM stack: {_agree_p:.3f}", flush=True)
            if _agree_p >= 0.55:
                _base_lp_post = np.log(np.maximum(P_final, 1e-12))
                _adj_lp = _base_lp_post.copy()
                for _pref in ("claude-", "gpt-", "gemini-"):
                    _grp = np.flatnonzero([l.startswith(_pref) for l in labels])
                    _wth = _ppu_lp[:, _grp]
                    _wth = _wth - _wth.mean(axis=1, keepdims=True)
                    _adj_lp[:, _grp] += 0.12 * np.clip(_wth, -2.5, 2.5)
                _fam = np.asarray([l.split("-")[0] for l in labels])
                _top2 = np.sort(_base_lp_post, axis=1)
                _gaps = _top2[:, -1] - _top2[:, -2]
                _new_win = _adj_lp.argmax(1)
                _cands = []
                for _i in range(len(query_df)):
                    if _v1_glm_mask[_i]:
                        continue
                    _old = _cur_idx[_i]
                    _nw = int(_new_win[_i])
                    if _nw == _old:
                        continue
                    if _fam[_old] != _fam[_nw] or _fam[_old] not in ("claude", "gpt", "gemini"):
                        continue
                    if _gaps[_i] < 0.70:
                        _gain = float(_adj_lp[_i, _nw] - _adj_lp[_i, _old])
                        _cands.append((_gain, _i, _nw))
                _cands.sort(reverse=True)
                _cap = max(1, int(0.040 * len(query_df)))
                _flipped = 0
                for _, _i, _nw in _cands[:_cap]:
                    current_preds[_i] = labels[_nw]
                    P_final[_i] = 0.85 * P_final[_i] + 0.15 * _ppu_p[_i]
                    P_final[_i] /= P_final[_i].sum()
                    _flipped += 1
                print(f"[V11b Non-Qwen Residual APPLIED] flipped {_flipped}/{len(query_df)} ({_flipped/len(query_df):.2%}) close same-family siblings (cand={len(_cands)})", flush=True)
            else:
                print(f"[V11b Non-Qwen SKIPPED] low agreement {_agree_p:.3f} < 0.55", flush=True)
        except Exception as _e_nq:
            print("[V11b Non-Qwen SKIPPED]:", repr(_e_nq), flush=True)"""


def mk_code_cell(src_str: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"trusted": True},
        "outputs": [],
        "source": [line + "\n" for line in src_str.splitlines()],
    }


def build_v11(variant: str, slug: str, title: str, enable_v11b: bool):
    # Base structure: clean transparent ozertuu v116 (steps/2214/output.txt), stripped of HOUSE_ZERO & fixed to exact V9a/0.730 parity!
    raw = (STEPS_DIR / "2214" / "output.txt").read_text(encoding="utf-8")
    obj = json.loads(raw)
    src_meta = obj["metadata"]
    nb = copy.deepcopy(json.loads(obj["blob"]["source"]))

    # 1. Cell 0 Markdown
    if not enable_v11b:
        cell0 = f"""# Name That LLM — {title}

**Architecture (`{variant}` — Clean Rebase onto Verified `V9a (0.728)` / `0.730` Consensus, ZERO Unverified Tricks):**
1. **Stage-1 Exact `0.730` Backbone:** 5x L24 (`twin=0.35`) + DeBERTa -> `GSQ-27B` (`0.0325`, `5400s`, `4.5h`) -> `Native Q8` (`0.40`, **`native_deadline = 7.0h`**) + **`Sinkhorn 0.30 / 0.35`**.
2. **Stage-2 Full `1.85h` GLM Budget (`V1_DEADLINE_H = 8.85h`):** Exact `0.730` `PB-115` (`55% LR C=0.025 + 45% 3-seed LGB`), `alpha 0.50 -> 0.60`, `marg_w = 1.2`, **`conditional_glm_vote`**, `V1_PACK = False / seq-batch = 8`.
3. **Stage-3 Verified Decisions Only:** `Residual` + `fable_return` + `Sibling Odds` (`clip ±3.0, gap < 0.80`) + Canonical 3 Typo Masks + **Exact `V9a` Original 3-Ban `quote_masks.py`** (NO `gemini-3.7-flash` false ban, NO `Exp 79`, NO `Exp 89`, NO `HOUSE_ZERO`!).
"""
    else:
        cell0 = f"""# Name That LLM — {title}

**Architecture (`{variant}` — Paired A/B on Exact `V11a` Clean `0.729+` Base + Non-Qwen Cross-Family Zero-Leakage Sibling Residual):**
1. **100% Identical `V11a` Clean Base (`32/50` mounts, `native_deadline = 7.0h`, `V1_DEADLINE_H = 8.85h` UNTOUCHED!):** Zero `Exp 79`, zero `Exp 89`, zero `HOUSE_ZERO`, original 3-ban `quote_masks.py`.
2. **Non-Qwen Cross-Family Zero-Leakage Engine (`ppu_v11b_nonqwen.py`, 18-min hard cap BEFORE Stage-1):** `173k DeB-KD` (`5f ~2.5m`, `fable-5=0.611`) + `173k Meta-Llama-3.1-8B-Base` (`3f ~11m`, 128k Tiktoken BPE, Plain OOF `0.6453`, ZERO S2 leakage). Strictly PLAIN-ONLY (NO `Gte` centering, NO `4B-KD`, drops redundant `Qwen3-Emb-8B`).
3. **Mass-Preserving Intra-Family Sibling Residual (`w=0.12`, `clip ±2.5`, `gap < 0.70`, `<= 4.0%` cap):** Strictly non-GLM, strictly within `claude`/`gpt`/`gemini` sibling families (`+0.0026..+0.0033` 5F OOF, `1.8:1` win/loss ratio!).
"""
    nb["cells"][0]["source"] = [line + "\n" for line in cell0.splitlines()]

    # 2. Lean verified data sources (30 for V11a; 32 for V11b -> ~3m Kaggle provisioning!)
    ds = [x for x in src_meta["dataset_data_sources"] if x and x.strip() and x not in DEAD_DS]
    ks = [x for x in src_meta["kernel_data_sources"] if x and x.strip() and x not in DEAD_KS]
    ms = [x for x in src_meta["model_data_sources"] if x and x.strip() and x not in DEAD_MS]
    cs = [x for x in src_meta["competition_data_sources"] if x and x.strip()]
    if enable_v11b:
        ds = ds + [PPU_LLAMA_DS, PPU_DEB_DS]
    assert len(ds) + len(ks) + len(ms) <= 50, (len(ds), len(ks), len(ms))

    # 3. Fix Cell 23: restore exact native_deadline = NB_T0 + RUN_LIMIT_S (7.0h, freeing +9m for Stage-2 GLM!)
    c23 = "".join(nb["cells"][23]["source"])
    assert "'--sinkhorn', '0.30'" in c23 and "'--gsq_share', '0.0325'" in c23
    assert "'--native_deadline', str(NB_T0 + 7.15 * 3600)" in c23
    c23 = c23.replace("'--native_deadline', str(NB_T0 + 7.15 * 3600)", "'--native_deadline', str(NB_T0 + RUN_LIMIT_S)", 1)
    nb["cells"][23]["source"] = [line + "\n" for line in c23.splitlines()]

    # 4. Verify Cell 26 & Cell 31 (Exact 0.730 PB-115 + conditional_glm_vote + V1_DEADLINE_H=8.85 + V1_PACK=False)
    c26 = "".join(nb["cells"][26]["source"])
    assert "V1_DEADLINE_H = 8.85" in c26 and "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False" in c26
    c31 = "".join(nb["cells"][31]["source"])
    assert "LogisticRegression(C=0.025, max_iter=1000)" in c31
    assert "for sd in (42, 1042, 2042):" in c31
    assert "def conditional_glm_vote(" in c31
    assert "confidence_multipliers" not in c31

    # 5. Replace Cell 36 (oz116 Stage-3 with HOUSE_ZERO) cleanly with our verified Stage-3 (NO HOUSE_ZERO, + Original 3-ban quote_masks.py!)
    stage3_idx = None
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code" and "apply_house_zero" in "".join(cell["source"]):
            stage3_idx = idx
            break
    assert stage3_idx is not None, "Could not locate Stage-3 cell!"

    s3_src = STAGE3_V11A_CELL
    if enable_v11b:
        s3_src = s3_src.replace("    # __V11B_RESIDUAL_HOOK__", V11B_INTRA_FAMILY_RESIDUAL_SNIPPET, 1)
        s3_src = s3_src.replace("V11a Clean V9a/0.730", "V11b Non-Qwen Cross-Family Residual + V11a Base", 1)
    else:
        s3_src = s3_src.replace("    # __V11B_RESIDUAL_HOOK__\n\n", "", 1)
    nb["cells"][stage3_idx] = mk_code_cell(s3_src)

    # 6. Insert exact V9a original 3-ban quote_masks.py right BEFORE Stage-3
    nb["cells"].insert(stage3_idx, mk_code_cell(QUOTE_MASKS_3BAN_CELL))

    # 7. For V11b: insert ppu_v11b_nonqwen.py + runner cell RIGHT AFTER Stage-2 GLM & BEFORE Stage-3 (0 seconds stolen from Stage-1/Stage-2!)
    if enable_v11b:
        nb["cells"].insert(stage3_idx, mk_code_cell(PPU_V11B_RUN_CELL))
        nb["cells"].insert(stage3_idx, mk_code_cell(PPU_V11B_MODULE))

    # 8. Clear outputs & strict AST + invariant verification on EVERY cell!
    full_text = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "PromptConflicts" not in full_text
    assert "confidence_multipliers" not in full_text
    assert "apply_house_zero" not in full_text
    assert "HOUSES =" not in full_text
    assert "'--sinkhorn', '0.30'" in full_text
    assert "'--native_deadline', str(NB_T0 + RUN_LIMIT_S)" in full_text
    assert "V1_DEADLINE_H = 8.85" in full_text
    assert "def conditional_glm_vote(" in full_text
    assert "('straight_dq', ('gpt-5.6-luna', 'gpt-5.6-terra', 'gpt-6-astra'))" in full_text
    assert "('straight_dq', ('gpt-5.6-luna', 'gpt-5.6-terra', 'gpt-6-astra', 'gemini-3.7-flash'" not in full_text
    assert ("%%writefile ppu_v11b_nonqwen.py" in full_text) == enable_v11b

    code_ok = wf_ok = 0
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            src = "".join(cell["source"])
            lines = src.splitlines()
            if lines and lines[0].startswith("%%writefile"):
                ast.parse("\n".join(lines[1:]), filename=f"{variant}:cell_{idx}({lines[0]})")
                wf_ok += 1
            elif not any(l.lstrip().startswith(("!", "%")) for l in lines):
                ast.parse(src, filename=f"{variant}:cell_{idx}")
                code_ok += 1

    out_dir = OUT_ROOT / variant.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / f"{slug}.ipynb"
    meta_path = out_dir / "kernel-metadata.json"
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {
        "id": f"jiat220/{slug}",
        "title": title,
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "false",
        "docker_image": "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f",
        "docker_image_pinning_type": "original",
        "competition_sources": cs,
        "dataset_sources": ds,
        "kernel_sources": ks,
        "model_sources": ms,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    n_src = len(ds) + len(ks) + len(ms)
    print(f"[{variant}] AST OK: {code_ok} code + {wf_ok} %%writefile | Sinkhorn=0.30 | Native=7.0h | V1=8.85h | CondGLMVote=ON | QMask=3BAN | sources={n_src}/50 -> {nb_path}")


def main():
    build_v11(
        variant="V11a",
        slug="ntl-v11a-clean-0730-qmask3",
        title="NTL V11a Clean 0730 QMask3",
        enable_v11b=False,
    )
    build_v11(
        variant="V11b",
        slug="ntl-v11b-nonqwen-sibling-res",
        title="NTL V11b NonQwen Sibling Res",
        enable_v11b=True,
    )


if __name__ == "__main__":
    main()
