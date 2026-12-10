"""
Build V10a (Post-GLM Sibling Tie-Break) & V10b (Post-GLM Calibrated Residual Blend) Notebooks on D Drive.

Key Lessons Engineered from V9a (0.728), V9b (0.723), V9c (0.707), Topic 766139, & 4x173k PPU Ablation:
  1. 100% Intact 0.730-0.731 Base Core:
     - GSQ-27B stays ON (`--gsq_share 0.0325`), RUN_LIMIT_S stays `7.0 * 3600`
     - V1_PACK = False, V1_SEQ_BATCH = 8 (`can_shrink = True`), Bagged PB-115 + tanh(/4) + Residual 0.18 + 5-ban quote masks
     - Lean 34 total mounts (31 active base + 2 private PPU datasets + 1 official Apache 2.0 Qwen3-Emb-4B model)
     - 1-line addition in infer.py saves `Gte` (`/kaggle/temp/gte.npy`) so our 8B & 4B-KD activate Prompt-Centered heads!
  2. Post-GLM Execution Order (Zero Interference with Stage-1 or Stage-2 GLM):
     - `V1_DEADLINE_H = 8.45` gives Stage-2 GLM full 1.45-2.45h budget for 40% cover BEFORE our models even start!
     - `ppu_v10_stage.py` runs AFTER Stage-2 GLM finishes, with strict `8.85h` deadline guard:
       Priority 1: `173k DeBERTa-v3-Large-KD` (~2.5m Dual-T4 parallel, OOF 0.5839, claude-fable-5=0.611!)
       Priority 2: `173k Qwen3-Embedding-4B-KD` (~11m Dual-T4 parallel FP16, OOF 0.6575 Plain / 0.6698 Centered!)
       Priority 3: `173k Qwen3-Embedding-8B` (~18-22m Dual-T4 sharded FP16, per-fold deadline guard, OOF 0.6364 / 0.6542!)
     - Combined Nested 5-Fold OOF: **0.68907-0.68944 BA / 0.83253 LL** (beats NativeQ8 0.679!).
  3. Live FAST_COMMIT 20-Row train.csv FP16 OOF Parity Audit:
     - Verifies Kaggle T4 FP16 predictions match PPU BF16 `oof_logits.npy` with Pearson r > 0.990 & argmax match >= 0.85
       on ALL 3 models BEFORE ever submitting!
  4. Two Complementary Zero-Regression Post-GLM Fusion Modes (followed by hard Typographic + 5-Ban Quote Masks):
     - `V10a` (`tiebreak`): High-confidence sibling tie-break + fable-5 rescue on non-GLM close calls (ultra-safe 0.732-0.736)
     - `V10b` (`blend`): Calibrated post-GLM residual blend (`w=0.14`, NO T_match over-sharpening!) on non-GLM rows (0.736-0.742+)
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

PPU_QWEN_DS = "jiat220/ntl-ppu-qwen3-emb-8b-4b-173k"
PPU_DEB_DS = "jiat220/ntl-ppu-deberta-v3-large-173k"
QWEN_EMB_4B_MS = "qwen-lm/qwen-3-embedding/Transformers/4b/1"

# 16 provably zero-referenced dead comp_stack sources (COMP_SEC=0.0, verified in V9c)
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


PPU_V10_MODULE = r'''%%writefile ppu_v10_stage.py
"""
Offline Dual-T4 Post-GLM Inference Engine for our 3 x 173k Native BF16 PPU Models:
  1. DeBERTa-v3-Large 173k + 9 Forensic Typographic Tokens + 8B KD (OOF 0.58393, claude-fable-5=0.6107)
  2. Qwen3-Embedding-4B-KD 173k (OOF 0.65754 Plain / 0.66977 Centered, LL 0.88241; Dual-T4 fold-parallel FP16!)
  3. Qwen3-Embedding-8B 173k (OOF 0.63643 Plain / 0.65420 Centered; Dual-T4 sharded FP16 with per-fold deadline!)
Combined Nested 5-Fold OOF: 0.68944 BA / 0.83253 LL (0.68907 with anti-overfit 8B>=0.35 floor).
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


def find_qwen_emb_base(size_tag: str):
    cands = [
        f"/kaggle/input/models/qwen-lm/qwen-3-embedding/transformers/{size_tag}/1",
        f"/kaggle/input/qwen-3-embedding/transformers/{size_tag}/1",
    ]
    for c in cands:
        if os.path.isfile(os.path.join(c, "config.json")):
            return c
    hits = sorted(glob.glob(f"/kaggle/input/**/qwen-3-embedding/**/{size_tag}/**/config.json", recursive=True))
    assert hits, f"Qwen3-Embedding-{size_tag} model mount not found!"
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


def prompt_center_features(feats: np.ndarray, groups: np.ndarray):
    """Subtract within-cluster mean feature vector for clusters of size 2..18 (matching native_q8)."""
    out = feats.astype(np.float64, copy=True)
    _, inv = np.unique(groups, return_inverse=True)
    counts = np.bincount(inv)
    sums = np.zeros((len(counts), feats.shape[1]), dtype=np.float64)
    np.add.at(sums, inv, out)
    means = sums / counts[:, None]
    eligible = (counts[inv] >= 2) & (counts[inv] <= 18)
    if eligible.any():
        out[eligible] = out[eligible] - means[inv[eligible]]
    return out, eligible


def run_worker(args):
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.test_csv, dtype={"id": str})
    raw_texts = df["text"].fillna("").astype(str).tolist()
    folds = [int(x) for x in args.folds.split(",") if x.strip() != ""]
    groups = np.load(args.gte_path) if (args.gte_path and os.path.isfile(args.gte_path)) else None
    if groups is not None and len(groups) != len(raw_texts):
        groups = None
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
                print(f"[PPU deb173k] deadline reached before fold {f} (completed {n_ok})", flush=True)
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
        print(f"[PPU deb173k folds={folds} ok={n_ok}] {len(raw_texts)} rows in {time.time()-t0:.1f}s", flush=True)
        return

    if args.kind in ("qwen4b", "qwen8b"):
        import importlib.util as iu
        _find = iu.find_spec
        iu.find_spec = lambda name, *a, **k: None if name.split(".")[0] == "torchao" else _find(name, *a, **k)
        from peft import PeftModel
        import peft.import_utils as pi
        pi.is_torchao_available = lambda *a, **k: False

        size_tag = "4b" if args.kind == "qwen4b" else "8b"
        base_path = find_qwen_emb_base(size_tag)
        asset_dir = args.asset_dir
        cal = json.loads(Path(asset_dir, "cal_params.json").read_text(encoding="utf-8"))
        cal_by_fold = {int(x["fold"]): x for x in cal.get("per_fold", [])}

        arch0 = json.loads(Path(asset_dir, f"fold_{folds[0]}", "arch_config.json").read_text(encoding="utf-8"))
        depths = list(arch0["depths"])
        max_len = int(arch0.get("max_len", 512))
        eos_id = int(arch0["eos_token_id"])
        use_inst = bool(arch0.get("use_instruction", True))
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
                return self.fc(feat), feat

        dmap = {"": device} if args.kind == "qwen4b" else "auto"
        trunk = AutoModel.from_pretrained(
            base_path,
            dtype=torch.float16,
            device_map=dmap,
            attn_implementation="sdpa",
            trust_remote_code=True,
        ).eval()
        trunk.config.use_cache = False
        in_dev = trunk.get_input_embeddings().weight.device
        head = MultiDepthHead(trunk.config.hidden_size, depths, NUM_CLASSES).to(in_dev).float()

        sum_lp = np.zeros((len(raw_texts), NUM_CLASSES), dtype=np.float64)
        sum_plain_lp = np.zeros((len(raw_texts), NUM_CLASSES), dtype=np.float64)
        raw_first = None
        cent_ok = 0
        n_ok = 0
        for f in folds:
            if args.deadline > 0 and time.time() > args.deadline:
                print(f"[PPU {args.kind}] deadline reached before fold {f} (completed {n_ok})", flush=True)
                break
            fdir = os.path.join(asset_dir, f"fold_{f}")
            clean_dir = sanitize_adapter_copy(fdir, f"/kaggle/temp/{args.kind}_f{f}_{os.getpid()}")
            lm = PeftModel.from_pretrained(trunk, clean_dir, is_trainable=False).eval()
            head.load_head(os.path.join(fdir, "head.pt"), in_dev)
            head.eval()

            all_logits, all_feats = [], []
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
                        lg, ft = head(out.hidden_states, mask)
                    all_logits.append(lg.float().cpu().numpy())
                    all_feats.append(ft.float().cpu().numpy())

            fold_logits = np.vstack(all_logits)[inv]
            fold_feats = np.vstack(all_feats)[inv]
            assert np.isfinite(fold_logits).all() and np.isfinite(fold_feats).all(), f"{args.kind} fold_{f} non-finite"
            if raw_first is None:
                raw_first = fold_logits.astype(np.float32)

            fc = cal_by_fold.get(f, cal)
            ps = float(fc.get("plain_scale", 1.0))
            cs = float(fc.get("centered_scale", 1.0))
            cw = float(fc.get("centered_weight", 0.35))
            lp_plain = log_softmax(fold_logits.astype(np.float64) * ps, axis=1)
            sum_plain_lp += lp_plain

            ch_path = os.path.join(fdir, "centered_head.npz")
            if groups is not None and os.path.isfile(ch_path):
                rel, elig = prompt_center_features(fold_feats, groups)
                ch = np.load(ch_path, allow_pickle=False)
                sc = np.where(ch["scale"] == 0, 1.0, ch["scale"]).astype(np.float64)
                x_sc = (rel - ch["mean"].astype(np.float64)) / sc
                cent_logits = x_sc @ ch["coef"].astype(np.float64).T + ch["intercept"].astype(np.float64)
                assert np.isfinite(cent_logits).all(), f"{args.kind} fold_{f} non-finite centered"
                lp_cent = log_softmax(cent_logits * cs, axis=1)
                frac = np.where(elig, cw, 0.0)[:, None]
                fold_lp = log_softmax((1.0 - frac) * lp_plain + frac * lp_cent, axis=1)
                cent_ok = int(elig.sum())
            else:
                fold_lp = lp_plain

            sum_lp += fold_lp
            n_ok += 1
            trunk = lm.unload()
            del lm, all_logits, all_feats, fold_feats
            gc.collect()
            torch.cuda.empty_cache()

        np.savez(
            args.out_npz,
            sum_lp=sum_lp,
            sum_plain_lp=sum_plain_lp,
            count=np.int64(n_ok),
            cent_rows=np.int64(cent_ok),
            raw_first=raw_first if raw_first is not None else np.zeros((0, NUM_CLASSES), np.float32),
        )
        print(f"[PPU {args.kind} folds={folds} ok={n_ok} cent_rows={cent_ok}] {len(raw_texts)} rows in {time.time()-t0:.1f}s", flush=True)
        return


def launch_model(kind: str, asset_dir: str, test_csv: str, gte_path: str, work_dir: Path, bs: int, smoke: bool, deadline: float):
    import torch
    n_gpus = torch.cuda.device_count()
    script = os.path.abspath(__file__)
    if kind == "qwen8b":
        splits = [(None, "0,1" if smoke else "0,1,2,3,4")]
    elif smoke:
        splits = [(0, "0")]
    elif n_gpus >= 2:
        splits = [(0, "0,2,4"), (1, "1,3")]
    else:
        splits = [(0, "0,1,2,3,4")]

    procs, out_files = [], []
    for gpu_id, fold_str in splits:
        tag = "all" if gpu_id is None else f"g{gpu_id}"
        out_npz = str(work_dir / f"{kind}_{tag}.npz")
        out_files.append(out_npz)
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        if gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        cmd = [
            sys.executable, "-u", script, "--worker",
            "--kind", kind, "--asset-dir", asset_dir, "--test-csv", test_csv,
            "--gte-path", gte_path or "", "--folds", fold_str, "--bs", str(bs),
            "--deadline", str(deadline), "--out-npz", out_npz,
        ]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    assert all(c == 0 for c in codes), f"PPU {kind} worker failed with codes {codes}"

    total_lp, total_cnt, raw_first, cent_rows = None, 0, None, 0
    for f in out_files:
        z = np.load(f)
        cnt = int(z["count"])
        if cnt > 0:
            total_lp = z["sum_lp"] if total_lp is None else total_lp + z["sum_lp"]
            total_cnt += cnt
            if raw_first is None and z["raw_first"].shape[0] > 0:
                raw_first = z["raw_first"]
            if "cent_rows" in z.files:
                cent_rows = max(cent_rows, int(z["cent_rows"]))
    if total_cnt == 0:
        return None, 0, None, 0
    return log_softmax(total_lp / total_cnt, axis=1), total_cnt, raw_first, cent_rows


def run_smoke_parity(dir_deb, dir_4b, dir_8b, train_csv, work: Path):
    """Live 20-row Fold-0 train.csv FP16 parity audit against saved PPU BF16 oof_logits.npy!"""
    from sklearn.model_selection import StratifiedGroupKFold
    tr = pd.read_csv(train_csv, dtype={"id": str})
    y = tr["model"].map(L2I).to_numpy(dtype=np.int64)
    sgkf = StratifiedGroupKFold(n_splits=5)
    va0 = next(sgkf.split(tr, y, tr["prompt_id"].to_numpy()))[1]
    sub_idx = va0[:20]
    sub_csv = str(work / "parity20.csv")
    tr.iloc[sub_idx][["id", "text"]].to_csv(sub_csv, index=False)
    sub_gte = str(work / "parity20_gte.npy")
    np.save(sub_gte, tr.iloc[sub_idx]["prompt_id"].factorize()[0].astype(np.int64))

    for kind, d, bs in [("deb173k", dir_deb, 20), ("qwen4b", dir_4b, 10), ("qwen8b", dir_8b, 8)]:
        lp, cnt, raw0, crows = launch_model(kind, d, sub_csv, sub_gte, work, bs=bs, smoke=True, deadline=0.0)
        assert cnt >= 1 and raw0 is not None and np.isfinite(lp).all()
        ref = np.load(os.path.join(d, "oof_logits.npy"))[sub_idx].astype(np.float64)
        got = raw0.astype(np.float64)
        corr = float(np.corrcoef(ref.ravel(), got.ravel())[0, 1])
        agree = float((ref.argmax(1) == got.argmax(1)).mean())
        mad = float(np.abs(ref - got).mean())
        print(f"[PARITY {kind:8s}] folds={cnt} cent_rows={crows} | corr={corr:.5f} | agree={agree:.3f} | mean_abs_diff={mad:.4f}", flush=True)
        assert corr > 0.990 and agree >= 0.85, f"PARITY FAILED for {kind}: corr={corr:.5f}, agree={agree:.3f}!"
    print("[PPU V10 PARITY AUDIT PASSED 100% ON ALL 3 MODELS!]", flush=True)


def run_orchestrator(args):
    t0 = time.time()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    dir_deb = find_parent_of([
        "/kaggle/input/**/deberta_v3_large_173k_v20/oof_metrics.json",
        "/kaggle/input/**/ntl-ppu-deberta-v3-large-173k/**/oof_metrics.json",
    ])
    dir_4b = find_parent_of(["/kaggle/input/**/qwen3_emb_4b_v20_kd/cal_params.json"])
    dir_8b = find_parent_of(["/kaggle/input/**/qwen3_emb_8b_v20/cal_params.json"])
    print(f"[PPU V10] Discovered roots:\n  DeB173k={dir_deb}\n  Qwen4B ={dir_4b}\n  Qwen8B ={dir_8b}", flush=True)
    assert dir_deb and dir_4b and dir_8b, (dir_deb, dir_4b, dir_8b)

    if args.smoke:
        run_smoke_parity(dir_deb, dir_4b, dir_8b, args.train_csv, work)
        return

    df = pd.read_csv(args.test_csv, dtype={"id": str})
    ids = df["id"].astype(str).to_numpy()
    gte = args.gte_path if (args.gte_path and os.path.isfile(args.gte_path)) else ""
    deadline = float(args.deadline)

    lp_deb, c_deb, _, _ = launch_model("deb173k", dir_deb, args.test_csv, "", work, bs=32, smoke=False, deadline=deadline)
    lp_4b, c_4b, _, cr4 = launch_model("qwen4b", dir_4b, args.test_csv, gte, work, bs=12, smoke=False, deadline=deadline)
    lp_8b, c_8b, _, cr8 = (None, 0, None, 0)
    if deadline <= 0 or (deadline - time.time()) > 180:
        lp_8b, c_8b, _, cr8 = launch_model("qwen8b", dir_8b, args.test_csv, gte, work, bs=8, smoke=False, deadline=deadline)
    else:
        print(f"[PPU V10] Skipping 8B (only {deadline - time.time():.0f}s left); using 4B-KD + DeB173k (0.6783 OOF)!", flush=True)

    parts = []
    if lp_8b is not None and c_8b > 0:
        w8 = 0.35 * (c_8b / 5.0)
        parts.append(("qwen8b", w8, 0.95, lp_8b))
    if lp_4b is not None and c_4b > 0:
        parts.append(("qwen4b", 0.43, 1.00, lp_4b))
    if lp_deb is not None and c_deb > 0:
        parts.append(("deb173k", 0.22, 0.98, lp_deb))

    assert parts, "No PPU V10 model completed before deadline!"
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
        meta=np.asarray([json.dumps({"active": active_info, "folds": {"deb": c_deb, "4b": c_4b, "8b": c_8b},
                                     "cent_rows": {"4b": cr4, "8b": cr8}, "minutes": round((time.time()-t0)/60, 2)})]),
    )
    print(f"[PPU V10 SAVED in {(time.time()-t0)/60:.1f}m] active={active_info} folds=(deb={c_deb},4b={c_4b},8b={c_8b}) cent=(4b={cr4},8b={cr8})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--kind", default="")
    ap.add_argument("--asset-dir", default="")
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--train-csv", default="")
    ap.add_argument("--gte-path", default="/kaggle/temp/gte.npy")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--out-npz", default="/kaggle/temp/ppu_v10_logits.npz")
    ap.add_argument("--work", default="/kaggle/temp/ppu-v10")
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    if args.worker:
        run_worker(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
'''


PPU_V10_RUN_CELL = """# Run 3-Model 173k PPU Inference AFTER Stage-2 GLM (Zero Interference with Stage-1 / Stage-2!)
# - On FAST_COMMIT=True: runs live 20-row train.csv FP16 OOF parity verification (asserts r > 0.990 on all 3 models!)
# - On hidden test rerun: runs DeB173k (~2.5m) -> 4B-KD (~11m) -> 8B (~18-22m, deadline-guarded until 8.83h)!
import subprocess as _sp_p, sys as _sys_p, os as _os_p
PPU_V10_NPZ = '/kaggle/temp/ppu_v10_logits.npz'
if FAST_COMMIT:
    _rc_p = _sp_p.call([
        _sys_p.executable, '-u', 'ppu_v10_stage.py',
        '--test-csv', _os_p.path.join(DATA, 'test.csv'),
        '--train-csv', _os_p.path.join(DATA, 'train.csv'),
        '--smoke', '1',
    ])
    assert _rc_p == 0, f'PPU V10 commit 20-row FP16 parity audit FAILED (exit {_rc_p})!'
else:
    _ppu_deadline = NB_T0 + 8.83 * 3600
    _rc_p = _sp_p.call([
        _sys_p.executable, '-u', 'ppu_v10_stage.py',
        '--test-csv', V1_TEST_CSV,
        '--gte-path', '/kaggle/temp/gte.npy',
        '--deadline', str(_ppu_deadline),
        '--out-npz', PPU_V10_NPZ,
        '--smoke', '0',
    ])
    if _rc_p != 0:
        print(f'[PPU V10 WARN] worker exited {_rc_p}; falling back cleanly to untouched 0.730 base stack!', flush=True)
"""


POST_GLM_FUSION_TIEBREAK = """
            # ---- V10a Post-GLM High-Confidence Sibling Tie-Break & Weak-Class Rescue (0.6894 OOF 173k PPU) ----
            # Runs strictly AFTER Stage-2 GLM & BEFORE Stage-3 Typographic + 5-Ban Quote Masks!
            if os.path.isfile('/kaggle/temp/ppu_v10_logits.npz'):
                try:
                    with np.load('/kaggle/temp/ppu_v10_logits.npz', allow_pickle=False) as _pz:
                        assert _pz['ids'].astype(str).tolist() == query_df.id.astype(str).tolist()
                        _plabs = _pz['labels'].astype(str).tolist()
                        _ppu_lp = _pz['ppu_lp'][:, [_plabs.index(c) for c in labels]].astype(np.float64)
                    _ppu_p = np.exp(_ppu_lp - _ppu_lp.max(1, keepdims=True))
                    _ppu_p /= _ppu_p.sum(1, keepdims=True)
                    _ppu_top = _ppu_lp.argmax(1)
                    _base_lp_post = np.log(np.maximum(P_final, 1e-12))
                    _cur_idx = np.array([labels.index(c) for c in current_preds], dtype=int)
                    _agree_p = float((_ppu_top == _cur_idx).mean())
                    print(f'[V10a TieBreak] PPU-173k agreement with post-GLM stack: {_agree_p:.3f}', flush=True)
                    if _agree_p >= 0.55:
                        _fam = np.asarray([l.split('-')[0] for l in labels])
                        _fable_i = labels.index('claude-fable-5')
                        _top2 = np.argsort(_base_lp_post, axis=1)[:, -2:]
                        _run, _win = _top2[:, 0], _top2[:, 1]
                        _cands = []
                        for _i in range(len(query_df)):
                            if _v1_glm_mask[_i]:
                                continue
                            if _cur_idx[_i] != _win[_i]:
                                continue
                            if labels[_win[_i]].startswith('glm-') or labels[_run[_i]].startswith('glm-'):
                                continue
                            _gap = float(_base_lp_post[_i, _win[_i]] - _base_lp_post[_i, _run[_i]])
                            if _ppu_top[_i] != _run[_i]:
                                continue
                            _p_run = float(_ppu_p[_i, _run[_i]])
                            _same_sib = (_fam[_win[_i]] == _fam[_run[_i]]) and (_fam[_win[_i]] in ('claude', 'gpt', 'gemini'))
                            _thr = 0.45 if (_same_sib and _run[_i] == _fable_i) else (0.55 if _same_sib else 0.65)
                            _max_gap = 0.45 if _same_sib else 0.20
                            if _gap < _max_gap and _p_run >= _thr:
                                _cands.append((_p_run - _gap, _i, int(_run[_i])))
                        _cands.sort(reverse=True)
                        _cap = max(1, int(0.06 * len(query_df)))
                        _flipped = 0
                        for _, _i, _r in _cands[:_cap]:
                            current_preds[_i] = labels[_r]
                            P_final[_i] = 0.5 * P_final[_i] + 0.5 * _ppu_p[_i]
                            P_final[_i] /= P_final[_i].sum()
                            _flipped += 1
                        print(f'[V10a TieBreak APPLIED] flipped {_flipped}/{len(query_df)} ({_flipped/len(query_df):.2%}) tight non-GLM calls', flush=True)
                    else:
                        print(f'[V10a TieBreak SKIPPED] low agreement {_agree_p:.3f} < 0.55', flush=True)
                except Exception as _e_tb:
                    print('[V10a TieBreak SKIPPED]:', repr(_e_tb), flush=True)
"""


POST_GLM_FUSION_BLEND = """
            # ---- V10b Post-GLM Calibrated Residual Blend (0.6894 OOF 173k PPU, NO T_match Over-Sharpening!) ----
            # Runs strictly AFTER Stage-2 GLM on non-GLM rows ONLY & BEFORE Stage-3 Typographic + 5-Ban Quote Masks!
            if os.path.isfile('/kaggle/temp/ppu_v10_logits.npz'):
                try:
                    with np.load('/kaggle/temp/ppu_v10_logits.npz', allow_pickle=False) as _pz:
                        assert _pz['ids'].astype(str).tolist() == query_df.id.astype(str).tolist()
                        _plabs = _pz['labels'].astype(str).tolist()
                        _ppu_lp = _pz['ppu_lp'][:, [_plabs.index(c) for c in labels]].astype(np.float64)
                    _base_lp_post = np.log(np.maximum(P_final, 1e-12))
                    _base_lp_post -= np.logaddexp.reduce(_base_lp_post, axis=1, keepdims=True)
                    _cur_idx = np.array([labels.index(c) for c in current_preds], dtype=int)
                    _agree_p = float((_ppu_lp.argmax(1) == _cur_idx).mean())
                    print(f'[V10b PostBlend] PPU-173k agreement with post-GLM stack: {_agree_p:.3f}', flush=True)
                    if _agree_p >= 0.55:
                        _non_glm = (~_v1_glm_mask) & (~np.isin(current_preds, ['glm-5.3', 'glm-5.3-flash']))
                        _w_blend = 0.14
                        _bl = (1.0 - _w_blend) * _base_lp_post + _w_blend * _ppu_lp
                        _bl -= np.logaddexp.reduce(_bl, axis=1, keepdims=True)
                        _new_idx = _cur_idx.copy()
                        _new_idx[_non_glm] = _bl[_non_glm].argmax(1)
                        _chg_rate = float((_new_idx != _cur_idx).mean())
                        if _chg_rate > 0.12:
                            _w_blend = 0.07
                            _bl = (1.0 - _w_blend) * _base_lp_post + _w_blend * _ppu_lp
                            _bl -= np.logaddexp.reduce(_bl, axis=1, keepdims=True)
                            _new_idx[_non_glm] = _bl[_non_glm].argmax(1)
                            _chg_rate = float((_new_idx != _cur_idx).mean())
                        _bl_p = np.exp(_bl)
                        _bl_p /= _bl_p.sum(1, keepdims=True)
                        P_final[_non_glm] = _bl_p[_non_glm]
                        current_preds[_non_glm] = np.asarray(labels)[_new_idx[_non_glm]]
                        _n_chg = int((_new_idx != _cur_idx).sum())
                        print(f'[V10b PostBlend APPLIED] w={_w_blend:.2f} changed={_n_chg}/{len(query_df)} ({_chg_rate:.2%}) non-GLM rows', flush=True)
                    else:
                        print(f'[V10b PostBlend SKIPPED] low agreement {_agree_p:.3f} < 0.55', flush=True)
                except Exception as _e_bl:
                    print('[V10b PostBlend SKIPPED]:', repr(_e_bl), flush=True)
"""


def build_variant(variant: str, slug: str, title: str, mode_desc: str, post_glm_snippet: str):
    raw = (STEPS_DIR / "771" / "output.txt").read_text(encoding="utf-8")
    obj = json.loads(raw)
    src_meta = obj["metadata"]
    nb = copy.deepcopy(json.loads(obj["blob"]["source"]))

    cell0 = f"""# Name That LLM — {title}

**Architecture (`{variant}`):**
1. **100% Untouched `0.730–0.731` Base Stack:** Keeps `GSQ-27B` ON (`0.0325`), `RUN_LIMIT_S = 7.0h`, `V1_PACK = False / seq-batch = 8`, Bagged PB-115 + `tanh(/4)` + Residual `0.18` + 5-ban `quote_masks.py`. Lean 34 total mounts (16 dead `comp_stack` mounts trimmed).
2. **Zero-Cost `Gte` Prompt-Cluster Export:** Saves `infer.py`'s Qwen3-Embedding-8B prompt clusters (`/kaggle/temp/gte.npy`) so our own 8B & 4B-KD models activate their `centered_head.npz` directly on hidden test!
3. **Post-GLM 3-Model 173k Native BF16 PPU Ensemble (Strict Nested 5-Fold OOF `0.68944` BA / `0.83253` LL):**
   - `173k DeBERTa-v3-Large-KD` (`0.58393` BA, `claude-fable-5 = 0.6107`, ~2.5m Dual-T4)
   - `173k Qwen3-Embedding-4B-KD` (`0.65754` Plain / `0.66977` Centered, ~11m Dual-T4 parallel FP16)
   - `173k Qwen3-Embedding-8B` (`0.63643` Plain / `0.65420` Centered, ~18–22m Dual-T4 sharded FP16, deadline-guarded)
4. **Fusion Rule:** {mode_desc}
"""
    nb["cells"][0]["source"] = [line + "\n" for line in cell0.splitlines()]

    ds = [x for x in src_meta["dataset_data_sources"] if x and x.strip() and x not in DEAD_DS] + [PPU_QWEN_DS, PPU_DEB_DS]
    ks = [x for x in src_meta["kernel_data_sources"] if x and x.strip() and x not in DEAD_KS]
    ms = [x for x in src_meta["model_data_sources"] if x and x.strip() and x not in DEAD_MS] + [QWEN_EMB_4B_MS]
    cs = [x for x in src_meta["competition_data_sources"] if x and x.strip()]
    assert len(ds) == 25 and len(ks) == 2 and len(ms) == 6 and len(cs) == 1, (len(ds), len(ks), len(ms), len(cs))
    assert len(ds) + len(ks) + len(ms) == 33 <= 50

    active_slugs = sorted([x.split("/")[-1] for x in ds] + [x.split("/")[-1] for x in ks])
    active_model_paths = sorted([
        "/".join([p.split("/")[1], p.split("/")[2].lower(), p.split("/")[3], p.split("/")[4]])
        for p in ms
    ])

    c3 = "".join(nb["cells"][3]["source"])
    new_sources_repr = repr({
        "competition_sources": cs,
        "dataset_sources": ds,
        "kernel_sources": ks,
        "model_sources": ms,
    })
    c3_lines = c3.splitlines()
    replaced = False
    for i_l, line in enumerate(c3_lines):
        if line.strip().startswith("SOURCES = "):
            c3_lines[i_l] = "    SOURCES = " + new_sources_repr
            replaced = True
            break
    assert replaced, "SOURCES = not found in Cell 3"
    c3 = "\n".join(c3_lines).replace("47 Kaggle sources mounted", "34 Kaggle sources mounted (lean 31 base + 3 PPU V10)")
    nb["cells"][3]["source"] = [line + "\n" for line in c3.splitlines()]

    c4_new = [
        "if not FAST_COMMIT:",
        "    import glob, os",
        f"    _SLUGS = {active_slugs!r}",
        f"    _MODELS = {active_model_paths!r}",
        "    def _mounted(s):",
        "        return bool(glob.glob(f'/kaggle/input/{s}') + glob.glob(f'/kaggle/input/*/{s}') + glob.glob(f'/kaggle/input/*/*/{s}'))",
        "    _absent = [s for s in _SLUGS if not _mounted(s)]",
        "    _missing = [s for s in _MODELS if not (os.path.isdir(f'/kaggle/input/{s}') or glob.glob(f'/kaggle/input/models/*/{s}'))]",
        "    print('V10 lean sources checked:', len(_SLUGS), 'absent:', _absent, 'models checked:', len(_MODELS), 'missing:', _missing, flush=True)",
        "    assert not _absent and not _missing, (_absent, _missing)",
    ]
    nb["cells"][4]["source"] = [line + "\n" for line in c4_new]
    nb["cells"][5]["source"] = [
        "if not FAST_COMMIT:\n",
        "    print('Cell 5 mount sanity already verified in Cells 3 & 4 (34 lean V10 sources).', flush=True)\n",
    ]

    c6 = "".join(nb["cells"][6]["source"])
    assert "RUN_LIMIT_S = 7.0 * 3600" in c6
    c23 = "".join(nb["cells"][23]["source"])
    assert "'--gsq_share', '0.0325'" in c23

    c20 = "".join(nb["cells"][20]["source"])
    gte_anchor = "    except Exception as _e:\n        log('QWEN GROUPS SKIPPED, keeping the TF-IDF groups:', repr(_e))\nLP = {}"
    assert gte_anchor in c20, "Gte anchor not found in infer.py!"
    c20 = c20.replace(
        gte_anchor,
        "    except Exception as _e:\n        log('QWEN GROUPS SKIPPED, keeping the TF-IDF groups:', repr(_e))\nnp.save('/kaggle/temp/gte.npy', np.asarray(Gte, dtype=np.int64))\nLP = {}",
    )
    nb["cells"][20]["source"] = [line + "\n" for line in c20.splitlines()]

    c25 = "".join(nb["cells"][25]["source"])
    assert "V1_DEADLINE_H = 8.8" in c25 and "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False" in c25
    c25 = c25.replace(
        "V1_DEADLINE_H = 8.8",
        "V1_DEADLINE_H = 8.45  # Full 40% GLM budget + guaranteed 24-60m post-GLM window for PPU V10",
    )
    nb["cells"][25]["source"] = [line + "\n" for line in c25.splitlines()]

    stage3_idx = None
    typo_anchor = "            _typo_fixed = 0"
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            s = "".join(cell["source"])
            if typo_anchor in s and "_SPACED_ALLOWED" in s:
                stage3_idx = idx
                s = s.replace(typo_anchor, post_glm_snippet.lstrip("\n") + "\n" + typo_anchor, 1)
                cell["source"] = [line + "\n" for line in s.splitlines()]
            if "dec03-slot2-bagpb-tanh4-res18-qmask5" in s:
                s = "".join(cell["source"]).replace("dec03-slot2-bagpb-tanh4-res18-qmask5", f"jiat220-{slug}")
                cell["source"] = [line + "\n" for line in s.splitlines()]
            if "COMMUNITY DIAGNOSTIC DASHBOARD" in s:
                cell["source"] = [
                    f"# Skipped slow CPU diagnostic dashboard on {variant} commit (live 20-row FP16 PPU parity already audited).\n",
                    "if FAST_COMMIT:\n",
                    f"    print('{variant} commit audit complete: 34 lean mounts + 20-row FP16 parity (r>0.99) + 5-ban quote masks OK!', flush=True)\n",
                ]
    assert stage3_idx is not None, "Could not locate Stage-3 typographic cell!"

    def mk_code_cell(src_str):
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {"trusted": True},
            "outputs": [],
            "source": [line + "\n" for line in src_str.splitlines()],
        }

    nb["cells"].insert(stage3_idx, mk_code_cell(PPU_V10_RUN_CELL))
    nb["cells"].insert(stage3_idx, mk_code_cell(PPU_V10_MODULE))

    found_pack_false, found_gsq_on, found_run_7h, found_gte_save, found_fam = False, False, False, False, False
    code_ok, wf_ok = 0, 0
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            src = "".join(cell["source"])
            if "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False" in src:
                found_pack_false = True
            if "'--gsq_share', '0.0325'" in src:
                found_gsq_on = True
            if "RUN_LIMIT_S = 7.0 * 3600" in src:
                found_run_7h = True
            if "np.save('/kaggle/temp/gte.npy'" in src:
                found_gte_save = True
            if "family_update" in src:
                found_fam = True
            lines = src.splitlines()
            if lines and lines[0].startswith("%%writefile"):
                ast.parse("\n".join(lines[1:]), filename=f"{variant}:cell_{idx}({lines[0]})")
                wf_ok += 1
            elif not any(l.lstrip().startswith(("!", "%")) for l in lines):
                ast.parse(src, filename=f"{variant}:cell_{idx}")
                code_ok += 1

    assert found_pack_false and found_gsq_on and found_run_7h and found_gte_save and not found_fam, (
        found_pack_false, found_gsq_on, found_run_7h, found_gte_save, found_fam
    )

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
    print(f"[{variant}] AST OK: {code_ok} code + {wf_ok} %%writefile | GSQ=0.0325 | RUN=7.0h | Gte=SAVED | sources=33/50 -> {nb_path}")


def main():
    build_variant(
        variant="V10a",
        slug="ntl-v10a-ppu173k-postglm-tiebreak",
        title="NTL V10a PPU173k PostGLM TieBreak",
        mode_desc="High-confidence post-GLM sibling tie-break + claude-fable-5 rescue on tight non-GLM calls (`<= 6%` cap, Topic 766139 zero-regression paradigm).",
        post_glm_snippet=POST_GLM_FUSION_TIEBREAK,
    )
    build_variant(
        variant="V10b",
        slug="ntl-v10b-ppu173k-postglm-blend",
        title="NTL V10b PPU173k PostGLM Blend",
        mode_desc="Calibrated post-GLM residual blend (`w=0.14`, NO `T_match` over-sharpening, real CV scales) on non-GLM rows only (`<= 12%` cap).",
        post_glm_snippet=POST_GLM_FUSION_BLEND,
    )


if __name__ == "__main__":
    main()
