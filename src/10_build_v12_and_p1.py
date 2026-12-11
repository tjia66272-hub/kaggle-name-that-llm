"""
Build 3 Clean, Controlled Experiments on the Fast Pinned CUDA 12.8 Docker Image (f6b083ad2b2f):

1. V12a (jiat220/ntl-v12a-glm-cover75):
   - Frozen byte-exact clone of V11a (0.728, fast pinned cu128 image, 30 lean mounts, Original 3-Ban Quote Masks).
   - STRICT SINGLE VARIABLE: ONLY raise Stage-2 GLM `--max-cover` from `0.40` -> `0.75` (consumes the ~1.5h idle GPU slack
     we just observed on V11a <=7h25m while keeping GSQ-27B ON!).

2. V12b (jiat220/ntl-v12b-gsq-off-cover100):
   - Frozen byte-exact clone of V11a (0.728, fast pinned cu128 image, 30 lean mounts, Original 3-Ban Quote Masks).
   - STRICT SINGLE VARIABLE (Claude P0 recommendation): ONLY disable GSQ-27B (`--gsq_share 0.0`, freeing ~1.5h)
     and raise Stage-2 GLM `--max-cover` from `0.40` -> `1.00` (giving ~3.0-4.0h for deterministic 100% full-test GLM coverage!).

3. P1-anchor (jiat220/ntl-p1-ppu173k-plain-anchor):
   - Standalone ~50-minute anchor submission of our own 3-Family 4-Model 173k Plain-Only PPU Ensemble
     (Meta-Llama-3.1-8B-Base 0.30 + Qwen3-Emb-8B 0.25 + Qwen3-Emb-4B-KD 0.25 + DeBERTa-v3-Large-KD 0.20,
      Plain 5-Fold OOF = 0.67278 / LL = 0.90384; ZERO public stack, ZERO Sinkhorn, ZERO Gte centering, ZERO masks!).
   - Gives the exact unconfounded OOF -> hidden-test LB anchor needed before starting P2 (348k domain cleaning + sibling specialists + 14B-Base).
   - Includes full live 20-row Fold-0 train.csv FP16 parity audit on ALL 4 models during FAST_COMMIT smoke!
"""

import ast
import copy
import json
from pathlib import Path

V11A_DIR = Path(r"D:\kaggle_name_that_llm\notebooks\v11a")
OUT_ROOT = Path(r"D:\kaggle_name_that_llm\notebooks")
PINNED_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"


def mk_md_cell(text: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def mk_code_cell(text: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"trusted": True},
        "outputs": [],
        "source": [line + "\n" for line in text.splitlines()],
    }


def verify_and_write_nb(nb: dict, meta: dict, out_dir: Path, slug: str, tag: str):
    code_ok = wf_ok = 0
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            src = "".join(cell["source"])
            lines = src.splitlines()
            if lines and lines[0].startswith("%%writefile"):
                ast.parse("\n".join(lines[1:]), filename=f"{tag}:cell_{idx}({lines[0]})")
                wf_ok += 1
            elif not any(l.lstrip().startswith(("!", "%")) for l in lines):
                ast.parse(src, filename=f"{tag}:cell_{idx}")
                code_ok += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / f"{slug}.ipynb"
    meta_path = out_dir / "kernel-metadata.json"
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    n_src = len(meta["dataset_sources"]) + len(meta["kernel_sources"]) + len(meta["model_sources"])
    print(f"[{tag}] AST OK: {code_ok} code + {wf_ok} %%writefile | sources={n_src}/50 | image=f6b083ad2b2f -> {nb_path}")


def build_v12_variant(variant: str, slug: str, title: str, gsq_share: str, max_cover: str):
    nb = copy.deepcopy(json.loads((V11A_DIR / "ntl-v11a-clean-0730-qmask3.ipynb").read_text(encoding="utf-8")))
    meta = copy.deepcopy(json.loads((V11A_DIR / "kernel-metadata.json").read_text(encoding="utf-8")))

    # Cell 0 description
    cell0 = f"""# Name That LLM — {title}

**Strict Single-Variable Experiment on Frozen `V11a` (`0.728`, Fast Pinned CUDA 12.8 Image `f6b083ad2b2f`):**
- Identical `30/50` lean mounts, `Sinkhorn 0.30/0.35`, `Native Q8 (0.40, 7.0h)`, `V1_DEADLINE_H = 8.85h`, `V1_PACK = False / seq-batch = 8`, exact `0.730` `PB-115` (`55LR0.025 + 45LGB3`, `alpha 0.50->0.60`, `marg_w = 1.2`, `conditional_glm_vote`), `Sibling Odds (±3.0, <0.80)`, Canonical 3 Typo Masks, Original 3-Ban `quote_masks.py`.
- **Exact Controlled Parameter Change vs `V11a` (`gsq_share=0.0325`, `max_cover=0.40`):**
  - `--gsq_share` = **`{gsq_share}`**
  - `--max-cover` = **`{max_cover}`**
"""
    nb["cells"][0]["source"] = [line + "\n" for line in cell0.splitlines()]

    # Cell 23: GSQ share
    c23 = "".join(nb["cells"][23]["source"])
    assert "'--gsq_share', '0.0325'" in c23
    if gsq_share != "0.0325":
        c23 = c23.replace("'--gsq_share', '0.0325'", f"'--gsq_share', '{gsq_share}'", 1)
    nb["cells"][23]["source"] = [line + "\n" for line in c23.splitlines()]

    # Cell 34: Stage-2 GLM --max-cover
    c34 = "".join(nb["cells"][34]["source"])
    assert "'--max-cover', '0.40'" in c34
    c34 = c34.replace("'--max-cover', '0.40'", f"'--max-cover', '{max_cover}'", 1)
    nb["cells"][34]["source"] = [line + "\n" for line in c34.splitlines()]

    # Strict invariants: prove zero unintended drift vs V11a
    full_text = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert f"'--gsq_share', '{gsq_share}'" in full_text
    assert f"'--max-cover', '{max_cover}'" in full_text
    assert "'--sinkhorn', '0.30'" in full_text
    assert "'--native_deadline', str(NB_T0 + RUN_LIMIT_S)" in full_text
    assert "V1_DEADLINE_H = 8.85" in full_text
    assert "def conditional_glm_vote(" in full_text
    assert "('straight_dq', ('gpt-5.6-luna', 'gpt-5.6-terra', 'gpt-6-astra'))" in full_text
    assert "PromptConflicts" not in full_text
    assert "apply_house_zero" not in full_text

    meta["id"] = f"jiat220/{slug}"
    meta["title"] = title
    meta["code_file"] = f"{slug}.ipynb"
    meta["docker_image"] = PINNED_IMAGE
    meta["docker_image_pinning_type"] = "original"
    verify_and_write_nb(nb, meta, OUT_ROOT / variant.lower(), slug, variant)


P1_SCRIPT = r'''%%writefile p1_plain_anchor.py
"""
Standalone 3-Family 4-Model 173k Plain-Only PPU Anchor Inference Engine (P1).
Runs ALL 20 folds across 4 self-trained 173k BF16 models on Dual-T4 FP16 (~50 min total):
  1. DeBERTa-v3-Large-KD 173k  (5f Dual-T4 parallel, w=0.20, Plain OOF 0.58393)
  2. Qwen3-Embedding-4B-KD 173k (5f Dual-T4 parallel, w=0.25, Plain OOF 0.65754)
  3. Meta-Llama-3.1-8B-Base 173k (5f Dual-T4 sharded, w=0.30, Plain OOF 0.64532)
  4. Qwen3-Embedding-8B 173k    (5f Dual-T4 sharded, w=0.25, Plain OOF 0.63643)

Combined Exact 5-Fold Plain OOF = 0.67278 | LogLoss = 0.90384.
STRICTLY RAW PLAIN ENSEMBLE: ZERO public stack, ZERO Sinkhorn, ZERO Gte centering, ZERO typo/quote masks!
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
        ]
        glob_pat = "/kaggle/input/**/llama-3-1-8b-base/**/config.json"
    else:
        size_tag = "4b" if kind == "qwen4b" else "8b"
        cands = [
            f"/kaggle/input/models/qwen-lm/qwen-3-embedding/transformers/{size_tag}/1",
            f"/kaggle/input/qwen-3-embedding/transformers/{size_tag}/1",
        ]
        glob_pat = f"/kaggle/input/**/qwen-3-embedding/**/{size_tag}/**/config.json"
    for c in cands:
        if os.path.isfile(os.path.join(c, "config.json")):
            return c
    hits = sorted(glob.glob(glob_pat, recursive=True))
    assert hits, f"Base model mount not found for {kind}!"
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
        np.savez(args.out_npz, sum_lp=sum_lp, count=np.int64(n_ok), raw_first=raw_first)
        print(f"[P1 deb173k folds={folds} ok={n_ok}] {len(raw_texts)} rows in {time.time()-t0:.1f}s", flush=True)
        return

    if args.kind in ("qwen4b", "qwen8b", "llama31_8b"):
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
        default_inst = False if args.kind == "llama31_8b" else True
        use_inst = bool(arch0.get("use_instruction", default_inst))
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
        raw_first = None
        n_ok = 0
        for f in folds:
            fdir = os.path.join(asset_dir, f"fold_{f}")
            clean_dir = sanitize_adapter_copy(fdir, f"/kaggle/temp/p1_{args.kind}_f{f}_{os.getpid()}")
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
            sum_lp += log_softmax(fold_logits.astype(np.float64), axis=1)
            n_ok += 1
            trunk = lm.unload()
            del lm, all_logits
            gc.collect()
            torch.cuda.empty_cache()

        np.savez(args.out_npz, sum_lp=sum_lp, count=np.int64(n_ok), raw_first=raw_first)
        print(f"[P1 {args.kind} folds={folds} ok={n_ok} PLAIN] {len(raw_texts)} rows in {time.time()-t0:.1f}s", flush=True)
        return


def launch_model(kind: str, asset_dir: str, test_csv: str, work_dir: Path, bs: int, smoke: bool):
    import torch
    n_gpus = torch.cuda.device_count()
    script = os.path.abspath(__file__)
    if kind in ("llama31_8b", "qwen8b"):
        splits = [(None, "0" if smoke else "0,1,2,3,4")]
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
            "--folds", fstr, "--bs", str(bs), "--out-npz", out_npz,
        ]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    assert all(c == 0 for c in codes), f"P1 {kind} worker failed: {codes}"

    total_lp, total_cnt, raw_first = None, 0, None
    for f in out_files:
        z = np.load(f)
        cnt = int(z["count"])
        total_lp = z["sum_lp"] if total_lp is None else total_lp + z["sum_lp"]
        total_cnt += cnt
        if raw_first is None:
            raw_first = z["raw_first"]
    assert total_cnt > 0
    return log_softmax(total_lp / total_cnt, axis=1), total_cnt, raw_first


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
    dir_q4b = find_parent_of([
        "/kaggle/input/**/qwen3_emb_4b_v20_kd/cal_params.json",
        "/kaggle/input/**/ntl-ppu-qwen3-emb-8b-4b-173k/**/qwen3_emb_4b_v20_kd/cal_params.json",
    ])
    dir_q8b = find_parent_of([
        "/kaggle/input/**/qwen3_emb_8b_v20/cal_params.json",
        "/kaggle/input/**/ntl-ppu-qwen3-emb-8b-4b-173k/**/qwen3_emb_8b_v20/cal_params.json",
    ])
    print(f"[P1] Asset Roots:\n  DeB173k  ={dir_deb}\n  Qwen4B-KD={dir_q4b}\n  Llama3.1 ={dir_llama}\n  Qwen8B   ={dir_q8b}", flush=True)
    assert all([dir_deb, dir_q4b, dir_llama, dir_q8b]), (dir_deb, dir_q4b, dir_llama, dir_q8b)

    if args.smoke:
        from sklearn.model_selection import StratifiedGroupKFold
        tr = pd.read_csv(args.train_csv, dtype={"id": str})
        y = tr["model"].map(L2I).to_numpy(dtype=np.int64)
        va0 = next(StratifiedGroupKFold(n_splits=5).split(tr, y, tr["prompt_id"].to_numpy()))[1]
        sub_idx = va0[:20]
        sub_csv = str(work / "parity20.csv")
        tr.iloc[sub_idx][["id", "text"]].to_csv(sub_csv, index=False)

        for kind, d, bs in [("deb173k", dir_deb, 20), ("qwen4b", dir_q4b, 8), ("llama31_8b", dir_llama, 8), ("qwen8b", dir_q8b, 8)]:
            lp, cnt, raw0 = launch_model(kind, d, sub_csv, work, bs=bs, smoke=True)
            assert cnt == 1 and np.isfinite(lp).all()
            ref = np.load(os.path.join(d, "oof_logits.npy"))[sub_idx].astype(np.float64)
            got = raw0.astype(np.float64)
            corr = float(np.corrcoef(ref.ravel(), got.ravel())[0, 1])
            agree = float((ref.argmax(1) == got.argmax(1)).mean())
            mad = float(np.abs(ref - got).mean())
            print(f"[P1 PARITY {kind:10s}] corr={corr:.5f} | agree={agree:.3f} | MAD={mad:.4f}", flush=True)
            assert corr > 0.990 and agree >= 0.85, f"PARITY FAILED for {kind}: {corr}, {agree}"
        print("[P1 ALL-4-MODEL 20-ROW FP16 PARITY AUDIT PASSED 100%!]", flush=True)
        return

    # Full hidden-test run: ALL 20 folds across 4 models, pure raw Plain ensemble!
    df = pd.read_csv(args.test_csv, dtype={"id": str})
    ids = df["id"].astype(str).to_numpy()

    lp_deb, c_deb, _ = launch_model("deb173k", dir_deb, args.test_csv, work, bs=32, smoke=False)
    lp_q4b, c_q4b, _ = launch_model("qwen4b", dir_q4b, args.test_csv, work, bs=8, smoke=False)
    lp_ll,  c_ll,  _ = launch_model("llama31_8b", dir_llama, args.test_csv, work, bs=8, smoke=False)
    lp_q8b, c_q8b, _ = launch_model("qwen8b", dir_q8b, args.test_csv, work, bs=8, smoke=False)

    # Clean anti-overfit weights matching Plain 5F OOF = 0.67278 / LL = 0.90384 (ZERO S2 optimism!)
    ens_lp = log_softmax(0.30 * lp_ll + 0.25 * lp_q8b + 0.25 * lp_q4b + 0.20 * lp_deb, axis=1)
    assert np.isfinite(ens_lp).all()
    preds = np.asarray(LABELS)[ens_lp.argmax(1)]
    sub = pd.DataFrame({"id": ids, "model": preds})
    assert len(sub) == len(df) and sub.id.is_unique and sub.model.isin(LABELS).all()
    sub.to_parquet(args.out_parquet, index=False)
    print(f"[P1 PLAIN ANCHOR DONE in {(time.time()-t0)/60:.1f}m] folds=(deb={c_deb},q4b={c_q4b},llama31={c_ll},q8b={c_q8b}) -> {args.out_parquet}", flush=True)
    print(sub.model.value_counts().to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--kind", default="")
    ap.add_argument("--asset-dir", default="")
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--train-csv", default="")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out-npz", default="")
    ap.add_argument("--out-parquet", default="/kaggle/working/submission.parquet")
    ap.add_argument("--work", default="/kaggle/temp/p1-anchor")
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    if args.worker:
        run_worker(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
'''


P1_RUN_CELL = """import json, os, subprocess, sys, time
from pathlib import Path
import pandas as pd
import torch

t0 = time.time()
DATA = '/kaggle/input/competitions/name-that-llm' if os.path.isdir('/kaggle/input/competitions/name-that-llm') else '/kaggle/input/name-that-llm'
OUT = '/kaggle/working/submission.parquet'
TEST_CSV = os.path.join(DATA, 'test.csv')
TRAIN_CSV = os.path.join(DATA, 'train.csv')
FAST_COMMIT = os.getenv('KAGGLE_IS_COMPETITION_RERUN') is None

print(f'Env: Python {sys.version.split()[0]} | torch {torch.__version__} | CUDA {torch.version.cuda} | GPUs={torch.cuda.device_count()} | FAST_COMMIT={FAST_COMMIT}', flush=True)
assert torch.cuda.device_count() >= 1, 'No CUDA GPU detected!'

if FAST_COMMIT:
    rc = subprocess.call([sys.executable, '-u', 'p1_plain_anchor.py', '--test-csv', TEST_CSV, '--train-csv', TRAIN_CSV, '--smoke', '1'])
    assert rc == 0, f'P1 4-model parity smoke failed ({rc})!'
    ids = pd.read_csv(TEST_CSV, dtype={'id': str}).id
    pd.DataFrame({'id': ids, 'model': 'gpt-5.5'}).to_parquet(OUT, index=False)
    Path('/kaggle/working/commit_diag.json').write_text(json.dumps({
        'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'gpu_count': torch.cuda.device_count(), 'p1_4model_parity_pass': True, 'elapsed_s': round(time.time() - t0, 1),
    }, indent=2))
else:
    rc = subprocess.call([sys.executable, '-u', 'p1_plain_anchor.py', '--test-csv', TEST_CSV, '--out-parquet', OUT, '--smoke', '0'])
    assert rc == 0, f'P1 inference failed ({rc})!'

final = pd.read_parquet(OUT)
assert final.id.astype(str).tolist() == pd.read_csv(TEST_CSV, dtype={'id': str}).id.tolist()
assert final.columns.tolist() == ['id', 'model'] and final.id.is_unique
print(f'Verified {OUT}: rows={len(final)}, elapsed={(time.time()-t0)/60:.1f}m', flush=True)
display(final.head())
"""


def build_p1_anchor():
    slug = "ntl-p1-ppu173k-plain-anchor"
    title = "NTL P1 PPU173k Plain Anchor"
    nb = {
        "cells": [
            mk_md_cell(f"""# Name That LLM — {title}

**P1 Standalone Real-LB Anchor for Our 3-Family 4-Model 173k PPU Plain Ensemble:**
- `0.30 × Meta-Llama-3.1-8B-Base (5f)` + `0.25 × Qwen3-Emb-8B (5f)` + `0.25 × Qwen3-Emb-4B-KD (5f)` + `0.20 × DeBERTa-v3-Large-KD (5f)`
- Local 5-Fold `StratifiedGroupKFold(prompt_id)` **Plain OOF = `0.67278` | LogLoss = `0.90384`**
- **STRICTLY PURE RAW PLAIN ENSEMBLE**: ZERO public stack, ZERO GLM, ZERO Sinkhorn, ZERO Gte centering, ZERO typo/quote masks -> exact 1:1 measurement of OOF → hidden-test LB translation gap (~50 min runtime)!
"""),
            mk_code_cell(P1_SCRIPT),
            mk_code_cell(P1_RUN_CELL),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13.15"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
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
        "docker_image": PINNED_IMAGE,
        "docker_image_pinning_type": "original",
        "competition_sources": ["name-that-llm"],
        "dataset_sources": [
            "jiat220/ntl-ppu-llama31-8b-173k",
            "jiat220/ntl-ppu-qwen3-emb-8b-4b-173k",
            "jiat220/ntl-ppu-deberta-v3-large-173k",
        ],
        "kernel_sources": [],
        "model_sources": [
            "alexchilton/llama-3-1-8b-base/Transformers/default/1",
            "qwen-lm/qwen-3-embedding/Transformers/8b/1",
            "qwen-lm/qwen-3-embedding/Transformers/4b/1",
        ],
    }
    verify_and_write_nb(nb, meta, OUT_ROOT / "p1_anchor", slug, "P1-anchor")


def main():
    build_v12_variant(
        variant="V12a",
        slug="ntl-v12a-glm-cover75",
        title="NTL V12a GLM Cover75",
        gsq_share="0.0325",
        max_cover="0.75",
    )
    build_v12_variant(
        variant="V12b",
        slug="ntl-v12b-gsq-off-cover100",
        title="NTL V12b GSQ Off Cover100",
        gsq_share="0.0",
        max_cover="1.00",
    )
    build_p1_anchor()


if __name__ == "__main__":
    main()
