"""
Build V10c (Clean 0.732+ Zero-Extra-GPU Base + 5-Ban Quote Masks)
  &   V10d (Repaired Zero-Leakage 3-Family Llama-3.1-8B + DeB173k + Qwen8B Safe Tie-Break)

Root Causes Fixed vs V10a/V10b (0.720):
  1. Stage-2 GLM Starvation FIXED: Restores V1_DEADLINE_H = 8.85h (vs 8.45h in V10a/b -> +24 min for GLM!).
     In V10d, our self-trained models run BEFORE infer.py with a hard 20-min cap (leaving full 7.15h->8.85h = 1.70h+ for Stage-2 GLM!).
  2. Noisy Gte Centered-Head Corruption FIXED: Strictly PLAIN log-probs ONLY (ZERO centered_head.npz on noisy size-2 test clusters!).
  3. 4B-KD Stage-2 OOF Optimism FIXED: Completely drops 4B-KD; uses strictly ZERO 2nd-order leakage models
     (Meta-Llama-3.1-8B-Base 0.6453 Plain + 173k DeBERTa-v3-Large 0.5839 Plain + optional Qwen3-Emb-8B 0.6364 Plain -> 89-90% precision at p>=0.75!).
  4. Loose Fusion Thresholds FIXED: Ultra-strict sibling-only tie-break (same family claude/gpt/gemini ONLY, gap < 0.25, ppu_p >= 0.72, <= 2.5% cap).
  5. Zero Base Mount Risk: Keeps all 46 verified ozertuu v118 public mounts untouched (V10c: 46/50; V10d: 46 + 3 private PPU datasets = 49/50, 0 extra Kaggle models!).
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
PPU_QWEN_DS = "jiat220/ntl-ppu-qwen3-emb-8b-4b-173k"
PPU_DEB_DS = "jiat220/ntl-ppu-deberta-v3-large-173k"

# 16 provably unused comp_stack sources (COMP_SEC=0.0; removes ~75GB dead LLMs for fast Kaggle provisioning!)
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


QUOTE_MASKS_CELL = r'''%%writefile quote_masks.py
"""Second typographic mask pass: quote conventions that train never breaks, audited on train.csv at run time."""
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
    ('straight_dq', ('gpt-5.6-luna', 'gpt-5.6-terra', 'gpt-6-astra', 'gemini-3.7-flash', 'qwen3.8-max')),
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


QUOTE_MASK_APPLY_SNIPPET = """
    # ---- Train-audited 5-ban quote_masks.py pass (0 extra GPU seconds, applied after Exp79 PA) ----
    try:
        import quote_masks
        _qlog = lambda *x: print(*x, flush=True)
        _q_active = quote_masks.audit(
            train_df.text.fillna('').astype(str).tolist(),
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
        print('quote masks left out:', repr(_e_q), flush=True)
"""


QUOTE_MASK_SMOKE_SNIPPET = """
    import quote_masks as _qm_s
    _qa_s = _qm_s.audit(_tr.text.fillna('').astype(str).tolist(), _tr.model.astype(str).to_numpy(), _lbs, log=lambda *x: print(*x, flush=True))
    assert len(_qa_s) == 3, f'Expected 3 active quote masks on train.csv, got {len(_qa_s)}'
"""


PPU_V10D_MODULE = r'''%%writefile ppu_v10d_stage.py
"""
Offline Dual-T4 Zero-Leakage 3-Family PLAIN-ONLY Inference Engine for V10d:
  1. 173k DeBERTa-v3-Large-KD (5 folds Dual-T4 parallel, ~2.5m, Plain OOF 0.58393, claude-fable-5=0.6107)
  2. 173k Meta-Llama-3.1-8B-Base (Cross-Family S1-KD + ZERO S2-Leakage, Dual-T4 sharded FP16, Plain OOF 0.64532)
  3. 173k Qwen3-Embedding-8B (ZERO S2-Leakage bonus if time remains within hard 20-min budget, Plain OOF 0.63643)

STRICTLY PLAIN LOG-PROBS ONLY (NO Gte / NO centered_head.npz -> ZERO test-cluster shift!).
Runs BEFORE Stage-1 infer.py with a hard 20-minute cap so Stage-2 GLM keeps its FULL 8.85h deadline!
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


def find_base_model(kind: str) -> str:
    if kind == "llama31_8b":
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
    if kind == "qwen8b":
        cands = [
            "/kaggle/input/models/qwen-lm/qwen-3-embedding/transformers/8b/1",
            "/kaggle/input/qwen-3-embedding/transformers/8b/1",
        ]
        for c in cands:
            if os.path.isfile(os.path.join(c, "config.json")):
                return c
        hits = sorted(glob.glob("/kaggle/input/**/qwen-3-embedding/**/8b/**/config.json", recursive=True))
        assert hits, "Qwen3-Embedding-8B model mount not found!"
        return os.path.dirname(hits[0])
    raise ValueError(kind)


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
                print(f"[V10d deb173k] deadline reached before fold {f} (ok={n_ok})", flush=True)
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
        print(f"[V10d deb173k folds={folds} ok={n_ok}] {len(raw_texts)} rows in {time.time()-t0:.1f}s", flush=True)
        return

    if args.kind in ("llama31_8b", "qwen8b"):
        import importlib.util as iu
        _find = iu.find_spec
        iu.find_spec = lambda name, *a, **k: None if name.split(".")[0] == "torchao" else _find(name, *a, **k)
        from peft import PeftModel
        import peft.import_utils as pi
        pi.is_torchao_available = lambda *a, **k: False

        base_path = find_base_model(args.kind)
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
                print(f"[V10d {args.kind}] deadline reached before fold {f} (ok={n_ok})", flush=True)
                break
            fdir = os.path.join(asset_dir, f"fold_{f}")
            clean_dir = sanitize_adapter_copy(fdir, f"/kaggle/temp/{args.kind}_f{f}_{os.getpid()}")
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
            assert np.isfinite(fold_logits).all(), f"{args.kind} fold_{f} non-finite"
            if raw_first is None:
                raw_first = fold_logits.astype(np.float32)
            # STRICTLY PLAIN LOG-PROBS ONLY (zero noisy Gte centered_head!)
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
        print(f"[V10d {args.kind} folds={folds} ok={n_ok} PLAIN_ONLY] {len(raw_texts)} rows in {time.time()-t0:.1f}s", flush=True)
        return


def launch_model(kind: str, asset_dir: str, test_csv: str, work_dir: Path, bs: int, folds_str: str, smoke: bool, deadline: float):
    import torch
    n_gpus = torch.cuda.device_count()
    script = os.path.abspath(__file__)
    if kind in ("llama31_8b", "qwen8b"):
        splits = [(None, "0,1" if (smoke and kind == "llama31_8b") else ("0" if smoke else folds_str))]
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
    assert all(c == 0 for c in codes), f"V10d {kind} worker failed with codes {codes}"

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


def run_smoke_parity(dir_deb, dir_llama, dir_q8, train_csv, work: Path):
    """Live 20-row Fold-0 train.csv FP16 parity audit on ALL 3 zero-leakage families!"""
    from sklearn.model_selection import StratifiedGroupKFold
    tr = pd.read_csv(train_csv, dtype={"id": str})
    y = tr["model"].map(L2I).to_numpy(dtype=np.int64)
    sgkf = StratifiedGroupKFold(n_splits=5)
    va0 = next(sgkf.split(tr, y, tr["prompt_id"].to_numpy()))[1]
    sub_idx = va0[:20]
    sub_csv = str(work / "parity20.csv")
    tr.iloc[sub_idx][["id", "text"]].to_csv(sub_csv, index=False)

    for kind, d, bs in [("deb173k", dir_deb, 20), ("llama31_8b", dir_llama, 8), ("qwen8b", dir_q8, 8)]:
        lp, cnt, raw0 = launch_model(kind, d, sub_csv, work, bs=bs, folds_str="0", smoke=True, deadline=0.0)
        assert cnt >= 1 and raw0 is not None and np.isfinite(lp).all()
        ref = np.load(os.path.join(d, "oof_logits.npy"))[sub_idx].astype(np.float64)
        got = raw0.astype(np.float64)
        corr = float(np.corrcoef(ref.ravel(), got.ravel())[0, 1])
        agree = float((ref.argmax(1) == got.argmax(1)).mean())
        mad = float(np.abs(ref - got).mean())
        print(f"[V10d PARITY {kind:10s}] folds={cnt} | corr={corr:.5f} | agree={agree:.3f} | MAD={mad:.4f}", flush=True)
        assert corr > 0.990 and agree >= 0.85, f"PARITY FAILED for {kind}: corr={corr:.5f}, agree={agree:.3f}!"
    print("[V10d 3-FAMILY ZERO-LEAKAGE PARITY AUDIT PASSED 100%!]", flush=True)


def run_orchestrator(args):
    t0 = time.time()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    dir_deb = find_parent_of([
        "/kaggle/input/**/deberta_v3_large_173k_v20/oof_metrics.json",
        "/kaggle/input/**/ntl-ppu-deberta-v3-large-173k/**/oof_metrics.json",
    ])
    dir_llama = find_parent_of([
        "/kaggle/input/**/llama31_8b_v20/cal_params.json",
        "/kaggle/input/**/ntl-ppu-llama31-8b-173k/cal_params.json",
        "/kaggle/input/**/ntl-ppu-llama31-8b-173k/**/cal_params.json",
    ])
    dir_q8 = find_parent_of(["/kaggle/input/**/qwen3_emb_8b_v20/cal_params.json"])
    print(f"[V10d] Discovered 3-Family Roots:\n  DeB173k  ={dir_deb}\n  Llama3.1 ={dir_llama}\n  Qwen8B   ={dir_q8}", flush=True)
    assert dir_deb and dir_llama and dir_q8, (dir_deb, dir_llama, dir_q8)

    if args.smoke:
        run_smoke_parity(dir_deb, dir_llama, dir_q8, args.train_csv, work)
        return

    df = pd.read_csv(args.test_csv, dtype={"id": str})
    ids = df["id"].astype(str).to_numpy()
    deadline = float(args.deadline)

    # Priority 1: DeB173k 5 folds (~2.5m Dual-T4 parallel, fable-5=0.611)
    lp_deb, c_deb, _ = launch_model("deb173k", dir_deb, args.test_csv, work, bs=32, folds_str="0,1,2,3,4", smoke=False, deadline=deadline)
    # Priority 2: Meta-Llama-3.1-8B-Base folds 0,1,2 (128k Tiktoken BPE, ~11-14m, per-fold deadline guard!)
    lp_ll, c_ll, _ = launch_model("llama31_8b", dir_llama, args.test_csv, work, bs=8, folds_str="0,1,2", smoke=False, deadline=deadline)
    # Priority 3: Qwen3-Emb-8B folds 0,1 ONLY if > 240s remain before hard 20-min cap!
    lp_q8, c_q8 = None, 0
    if deadline <= 0 or (deadline - time.time()) > 240:
        lp_q8, c_q8, _ = launch_model("qwen8b", dir_q8, args.test_csv, work, bs=8, folds_str="0,1", smoke=False, deadline=deadline)
    else:
        print(f"[V10d] Skipping bonus Qwen8B ({deadline - time.time():.0f}s left); using Llama3.1 + DeB173k (0.650 Plain 0-Leak, 88.9% @ p>=0.75)!", flush=True)

    # Zero-leakage Plain calibrated ensemble weights (exact nested-CV scales ~1.05, NO centered_head!)
    parts = []
    if lp_ll is not None and c_ll > 0 and lp_q8 is not None and c_q8 > 0 and lp_deb is not None and c_deb > 0:
        parts = [("llama31_8b", 0.34, 1.05, lp_ll), ("qwen8b", 0.33, 1.05, lp_q8), ("deb173k", 0.33, 1.06, lp_deb)]
    else:
        if lp_ll is not None and c_ll > 0:
            parts.append(("llama31_8b", 0.60, 1.05, lp_ll))
        if lp_q8 is not None and c_q8 > 0:
            parts.append(("qwen8b", 0.35, 1.05, lp_q8))
        if lp_deb is not None and c_deb > 0:
            parts.append(("deb173k", 0.40, 1.05, lp_deb))

    assert parts, "No V10d model completed before deadline!"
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
        meta=np.asarray([json.dumps({"active": active_info, "folds": {"deb": c_deb, "llama31": c_ll, "qwen8b": c_q8},
                                     "minutes": round((time.time()-t0)/60, 2)})]),
    )
    print(f"[V10d PLAIN SAVED in {(time.time()-t0)/60:.1f}m] active={active_info} folds=(deb={c_deb},llama31={c_ll},qwen8b={c_q8})", flush=True)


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
    ap.add_argument("--out-npz", default="/kaggle/temp/ppu_v10d_plain.npz")
    ap.add_argument("--work", default="/kaggle/temp/ppu-v10d")
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    if args.worker:
        run_worker(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
'''


PPU_V10D_RUN_CELL = """# Run Zero-Leakage 3-Family PLAIN-ONLY Inference BEFORE Stage-1 (Hard 20-min Cap -> ZERO Stage-2 GLM Starvation!)
# - On FAST_COMMIT=True: live 20-row train.csv FP16 parity audit on DeB173k + Llama-3.1-8B-Base (2 folds unload!) + Qwen3-Emb-8B!
# - On hidden test rerun: runs DeB173k (5f ~2.5m) + Llama-3.1-8B-Base (3f ~12m) + bonus Qwen8B within hard 20-min cap!
import subprocess as _sp_d, sys as _sys_d, os as _os_d
_os_d.makedirs('/kaggle/temp', exist_ok=True)
PPU_V10D_NPZ = '/kaggle/temp/ppu_v10d_plain.npz'
if FAST_COMMIT:
    _rc_d = _sp_d.call([
        _sys_d.executable, '-u', 'ppu_v10d_stage.py',
        '--test-csv', _os_d.path.join(DATA, 'test.csv'),
        '--train-csv', _os_d.path.join(DATA, 'train.csv'),
        '--smoke', '1',
    ])
    assert _rc_d == 0, f'V10d 3-family commit 20-row FP16 parity audit FAILED (exit {_rc_d})!'
else:
    _v10d_deadline = NB_T0 + 20 * 60
    _rc_d = _sp_d.call([
        _sys_d.executable, '-u', 'ppu_v10d_stage.py',
        '--test-csv', _os_d.path.join(DATA, 'test.csv'),
        '--deadline', str(_v10d_deadline),
        '--out-npz', PPU_V10D_NPZ,
        '--smoke', '0',
    ])
    if _rc_d != 0:
        print(f'[V10d WARN] pre-stage worker exited {_rc_d}; proceeding cleanly with untouched 0.732+ base stack!', flush=True)
"""


V10D_ULTRA_STRICT_TIEBREAK_SNIPPET = """
    # ---- V10d Ultra-Strict Zero-Leakage 3-Family Same-Family Sibling Tie-Break (aikhmelnytskyy verified regime) ----
    # Strictly PLAIN log-probs (NO Gte centering!), strictly non-GLM, strictly SAME family (claude/gpt/gemini),
    # tight coin-flip gap < 0.25, high-precision PPU prob >= 0.72 (~89-90% verified 0-leak accuracy), cap <= 2.5%!
    if os.path.isfile('/kaggle/temp/ppu_v10d_plain.npz'):
        try:
            with np.load('/kaggle/temp/ppu_v10d_plain.npz', allow_pickle=False) as _pz:
                assert _pz['ids'].astype(str).tolist() == query_df.id.astype(str).tolist()
                _plabs = _pz['labels'].astype(str).tolist()
                _ppu_lp = _pz['ppu_lp'][:, [_plabs.index(c) for c in labels]].astype(np.float64)
            _ppu_p = np.exp(_ppu_lp - _ppu_lp.max(1, keepdims=True))
            _ppu_p /= _ppu_p.sum(1, keepdims=True)
            _ppu_top = _ppu_lp.argmax(1)
            _base_lp_post = np.log(np.maximum(P_final, 1e-12))
            _cur_idx = np.array([labels.index(c) for c in current_preds], dtype=int)
            _agree_p = float((_ppu_top == _cur_idx).mean())
            print(f'[V10d TieBreak] 3-Family 0-Leak Plain agreement with post-GLM stack: {_agree_p:.3f}', flush=True)
            if _agree_p >= 0.55:
                _fam = np.asarray([l.split('-')[0] for l in labels])
                _top2 = np.argsort(_base_lp_post, axis=1)[:, -2:]
                _run, _win = _top2[:, 0], _top2[:, 1]
                _cands = []
                for _i in range(len(query_df)):
                    if _v1_glm_mask[_i]:
                        continue
                    if _cur_idx[_i] != _win[_i]:
                        continue
                    if _fam[_win[_i]] != _fam[_run[_i]] or _fam[_win[_i]] not in ('claude', 'gpt', 'gemini'):
                        continue
                    if _ppu_top[_i] != _run[_i]:
                        continue
                    _gap = float(_base_lp_post[_i, _win[_i]] - _base_lp_post[_i, _run[_i]])
                    _p_run = float(_ppu_p[_i, _run[_i]])
                    if _gap < 0.25 and _p_run >= 0.72:
                        _cands.append((_p_run - _gap, _i, int(_run[_i])))
                _cands.sort(reverse=True)
                _cap = max(1, int(0.025 * len(query_df)))
                _flipped = 0
                for _, _i, _r in _cands[:_cap]:
                    current_preds[_i] = labels[_r]
                    P_final[_i] = 0.5 * P_final[_i] + 0.5 * _ppu_p[_i]
                    P_final[_i] /= P_final[_i].sum()
                    _flipped += 1
                print(f'[V10d TieBreak APPLIED] flipped {_flipped}/{len(query_df)} ({_flipped/len(query_df):.2%}) tight same-family coin-flips (cand={len(_cands)})', flush=True)
            else:
                print(f'[V10d TieBreak SKIPPED] low agreement {_agree_p:.3f} < 0.55', flush=True)
        except Exception as _e_tb:
            print('[V10d TieBreak SKIPPED]:', repr(_e_tb), flush=True)
"""


def mk_code_cell(src_str: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"trusted": True},
        "outputs": [],
        "source": [line + "\n" for line in src_str.splitlines()],
    }


def build_v10c_or_v10d(variant: str, slug: str, title: str, enable_ppu_v10d: bool):
    raw = (STEPS_DIR / "1861" / "output.txt").read_text(encoding="utf-8")
    obj = json.loads(raw)
    src_meta = obj["metadata"]
    nb = copy.deepcopy(json.loads(obj["blob"]["source"]))

    # 1. Cell 0 Markdown
    if not enable_ppu_v10d:
        cell0 = f"""# Name That LLM — {title}

**Architecture (`{variant}` — Zero Extra GPU Seconds, Full `8.85h` Stage-2 GLM Budget):**
1. **Stage-1 Consensus Backbone (`0.730`):** 5x L24 (`twin=0.35`) + DeBERTa -> `GSQ-27B` (`0.0325`, `5400s`) FIRST -> `Native Q8` (`0.40`, `7.15h` guard) SECOND + **`Sinkhorn 0.35 / 0.35`** + PA reader export.
2. **Stage-2 Full-Budget GLM-5.3/Flash (`V1_DEADLINE_H = 8.85h`, `+24 min` vs V10a/b!):** Bagged PB-115 (`55% LRbag + 45% 5xLGB`), `alpha 0.50 -> 0.62`, `marg_w = 1.2`, `Exp 89 confidence_multipliers [0.85, 1.15]`, `V1_PACK = False / seq-batch = 8`.
3. **Stage-3 Zero-GPU Upgrades:** `Residual` + `fable_return` + narrower Sibling Odds (`clip ±2.5, gap < 0.60`) + canonical 3 typo masks + Typography-Safe `PromptConflicts` (`Exp 79`, `+0.01222` 5F OOF) + **train-audited 5-ban `quote_masks.py`**.
"""
    else:
        cell0 = f"""# Name That LLM — {title}

**Architecture (`{variant}` — Repaired Zero-Leakage 3-Family Self-Trained Fusion on Top of `V10c`):**
1. **ZERO Stage-2 Starvation (`V1_DEADLINE_H = 8.85h` UNTOUCHED):** Runs `ppu_v10d_stage.py` BEFORE `infer.py` with a hard 20-min cap (`DeB173k` 5f ~2.5m + `Meta-Llama-3.1-8B-Base` 3f ~12m + bonus `Qwen3-Emb-8B` 2f). Stage-2 GLM keeps its full `7.15h -> 8.85h` window!
2. **ZERO Noisy `Gte` Centering & ZERO 2nd-Order Leakage:** Strictly PLAIN log-probs ONLY; drops `4B-KD`; combines truly orthogonal non-Qwen `Meta-Llama-3.1-8B-Base` (`0.6453` Plain) + `173k DeB-KD` (`0.5839`, `fable-5=0.611`) + bonus `Qwen3-Emb-8B` (`0.6364`) -> **`88.9–90.0%` verified accuracy at `p >= 0.75`!**
3. **Ultra-Strict Same-Family Sibling Tie-Break (`aikhmelnytskyy` zero-regression regime):** Strictly non-GLM, strictly same family (`claude`/`gpt`/`gemini`), tight coin-flip `gap < 0.25`, `ppu_p >= 0.72`, `<= 2.5%` cap, followed by Canonical 3 Typo Masks + `Exp 79 PromptConflicts` + 5-Ban `quote_masks.py`!
"""
    nb["cells"][0]["source"] = [line + "\n" for line in cell0.splitlines()]

    # 2. Lean verified data sources (30 active ozertuu mounts for V10c; 33/50 for V10d — fast provisioning!)
    ds = [x for x in src_meta["dataset_data_sources"] if x and x.strip() and x not in DEAD_DS]
    ks = [x for x in src_meta["kernel_data_sources"] if x and x.strip() and x not in DEAD_KS]
    ms = [x for x in src_meta["model_data_sources"] if x and x.strip() and x not in DEAD_MS]
    cs = [x for x in src_meta["competition_data_sources"] if x and x.strip()]
    if enable_ppu_v10d:
        ds = ds + [PPU_LLAMA_DS, PPU_QWEN_DS, PPU_DEB_DS]
    assert len(ds) + len(ks) + len(ms) <= 50, (len(ds), len(ks), len(ms))

    # 3. Verify key invariants in ozertuu v118 cells
    c3 = "".join(nb["cells"][3]["source"])
    assert "RUN_LIMIT_S = 7.0 * 3600" in c3
    c23 = "".join(nb["cells"][23]["source"])
    assert "'--gsq_share', '0.0325'" in c23 and "'--sinkhorn', '0.35'" in c23
    c26 = "".join(nb["cells"][26]["source"])
    assert "V1_DEADLINE_H = 8.85" in c26 and "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False" in c26

    # 4. Patch Stage-3 cell (Cell 36):
    #    - Add 5-ban quote_masks.py right AFTER Exp 79 PromptConflicts (and smoke check on FAST_COMMIT)
    #    - For V10d: inject ultra-strict same-family sibling tie-break right BEFORE Canonical 3 Typo Masks!
    stage3_idx = None
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            s = "".join(cell["source"])
            if "_typo_fixed = 0" in s and "PromptConflicts" in s:
                stage3_idx = idx
                # Inject V10d tiebreak BEFORE canonical typo masks
                if enable_ppu_v10d:
                    tb_anchor = "    _typo_fixed = 0"
                    assert tb_anchor in s
                    s = s.replace(tb_anchor, V10D_ULTRA_STRICT_TIEBREAK_SNIPPET.lstrip("\n") + "\n" + tb_anchor, 1)
                # Inject 5-ban quote_masks AFTER Exp79 Pair Assignment
                qm_anchor = '    print("Pair assignment:", _pa_audit, flush=True)'
                assert qm_anchor in s
                s = s.replace(qm_anchor, qm_anchor + "\n" + QUOTE_MASK_APPLY_SNIPPET.rstrip("\n"), 1)
                # Inject quote_masks smoke test into FAST_COMMIT branch
                sm_anchor = '    print("Residual, Guard, Exp89 Conf & Exp79 Typography-Safe PA smoke ok:", len(_q))'
                assert sm_anchor in s
                s = s.replace(sm_anchor, QUOTE_MASK_SMOKE_SNIPPET.lstrip("\n") + sm_anchor, 1)
                cell["source"] = [line + "\n" for line in s.splitlines()]
                break
    assert stage3_idx is not None, "Could not locate ozertuu Stage-3 cell!"

    # 5. Insert quote_masks.py right BEFORE Stage-3 cell
    nb["cells"].insert(stage3_idx, mk_code_cell(QUOTE_MASKS_CELL))

    # 6. For V10d: insert ppu_v10d_stage.py + runner cell RIGHT AFTER Cell 3 (env bootstrap) & BEFORE Stage-1!
    if enable_ppu_v10d:
        nb["cells"].insert(4, mk_code_cell(PPU_V10D_RUN_CELL))
        nb["cells"].insert(4, mk_code_cell(PPU_V10D_MODULE))

    # 7. Clear outputs & AST-verify EVERY code cell and %%writefile module!
    found_pack_false = found_gsq = found_v1_885 = found_qmask = found_pa = found_v10d = False
    code_ok = wf_ok = 0
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            src = "".join(cell["source"])
            if "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False" in src:
                found_pack_false = True
            if "'--gsq_share', '0.0325'" in src:
                found_gsq = True
            if "V1_DEADLINE_H = 8.85" in src:
                found_v1_885 = True
            if "%%writefile quote_masks.py" in src:
                found_qmask = True
            if "PromptConflicts" in src:
                found_pa = True
            if "%%writefile ppu_v10d_stage.py" in src:
                found_v10d = True
            lines = src.splitlines()
            if lines and lines[0].startswith("%%writefile"):
                ast.parse("\n".join(lines[1:]), filename=f"{variant}:cell_{idx}({lines[0]})")
                wf_ok += 1
            elif not any(l.lstrip().startswith(("!", "%")) for l in lines):
                ast.parse(src, filename=f"{variant}:cell_{idx}")
                code_ok += 1

    assert found_pack_false and found_gsq and found_v1_885 and found_qmask and found_pa
    assert found_v10d == enable_ppu_v10d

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
        "competition_sources": cs,
        "dataset_sources": ds,
        "kernel_sources": ks,
        "model_sources": ms,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    n_src = len(ds) + len(ks) + len(ms)
    print(f"[{variant}] AST OK: {code_ok} code + {wf_ok} %%writefile | V1_DEADLINE_H=8.85 | GSQ=0.0325 | QMask5=ON | sources={n_src}/50 -> {nb_path}")


def main():
    build_v10c_or_v10d(
        variant="V10c",
        slug="ntl-v10c-clean-0732-qmask5",
        title="NTL V10c Clean 0732 QMask5",
        enable_ppu_v10d=False,
    )
    build_v10c_or_v10d(
        variant="V10d",
        slug="ntl-v10d-3fam-llama31-tiebreak",
        title="NTL V10d 3Fam Llama31 TieBreak",
        enable_ppu_v10d=True,
    )


if __name__ == "__main__":
    main()
