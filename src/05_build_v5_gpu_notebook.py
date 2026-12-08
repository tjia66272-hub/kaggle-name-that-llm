import json
import os
import copy

SRC_NB = r"D:\kaggle_name_that_llm\references\nb_0730_v2\0-730-residual-sibling-gating-pb115-hybrid.ipynb"
SRC_META = r"D:\kaggle_name_that_llm\references\nb_0730_v2\kernel-metadata.json"
OUT_DIR = r"D:\kaggle_name_that_llm\notebooks\v5_sota_seqbatch4"
os.makedirs(OUT_DIR, exist_ok=True)

nb = json.load(open(SRC_NB, encoding="utf-8"))
meta = json.load(open(SRC_META, encoding="utf-8"))

# 1. Update header markdown (Cell 0) with clear documentation of our V5 engineering upgrade & full attribution
nb["cells"][0]["source"] = [
    "# Name That LLM — V5 Multi-Stage SOTA Ensemble (`seq-batch=4` Dual-T4 Race-Fix)\n",
    "\n",
    "Offline Dual-T4 GPU three-stage authorship attribution pipeline:\n",
    "- **Stage 1 (Multi-Backbone Deep + Spectral Ensemble)**: 5× L24 LoRA backbones (`twin=0.35`) + DeBERTa + GSQ-27B + Native Qwen3-Embedding-8B + 16-Expert Complementary Stack + Sinkhorn (`0.35/0.35`).\n",
    "- **Stage 2 (Race-Free GLM-5.3 / GLM-5.3-Flash Autoregressive Likelihood — PB-115 + 54-Feature User-Prefix)**: Applies the **Dual-T4 `llama.cpp` pipeline-parallelism corruption fix (`V1_SEQ_BATCH = 4`)**, eliminating the sub-batch `u+4` GPU→GPU stream overwrite bug that corrupts per-token log-probabilities on ~2.6% of texts under `--seq-batch 8`, while preserving `--priority-order` and `can_shrink=True` deadline safety.\n",
    "- **Stage 3 (Sibling Refinement & Forensic Typographic Invariants)**: Mass-preserving intra-family Residual + All-GLM-Out Guard (`fable_return`) + Sibling Odds Gating + Canonical Zero-Violation Typographic Masks.\n",
    "\n",
    "Built with clean original asset mounts (`jinghengwu/*` segments, no withdrawn mirrors) and full attribution to community contributors.\n",
]

# 2. Apply surgical --seq-batch 4 race-condition fix in Cell 26 & Cell 33
c26 = "".join(nb["cells"][26]["source"])
assert "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False" in c26
c26_new = c26.replace(
    "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False",
    "# Race-fix (Topic #765688): seq-batch=4 guarantees <=4 sub-batches on 2xT4 (0 corrupted rows, keeps can_shrink=True)\n"
    "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 4, False",
)
nb["cells"][26]["source"] = [ln + "\n" for ln in c26_new.splitlines()]

c33 = "".join(nb["cells"][33]["source"])
assert "--seq-batch 8 --split-mid" in c33
c33_new = c33.replace("--seq-batch 8 --split-mid", "--seq-batch 4 --split-mid")
nb["cells"][33]["source"] = [ln + "\n" for ln in c33_new.splitlines()]

# Also update smoke banner text in Cell 36 to reflect our V5 seq-batch=4 build
c36 = "".join(nb["cells"][36]["source"])
c36_new = c36.replace(
    "0.731+ | CLEAN 0.730 + PB115 TRI-HEAD + DENNIS SIBLING GATING (v114) — SMOKE",
    "V5 SOTA | DUAL-T4 SEQ-BATCH=4 RACE-FIX + PB115 TRI-HEAD + SIBLING GATING — SMOKE",
)
nb["cells"][36]["source"] = [ln + "\n" for ln in c36_new.splitlines()]

# Clear stale cell outputs before pushing
for cell in nb["cells"]:
    if cell.get("cell_type") == "code":
        cell["outputs"] = []
        cell["execution_count"] = None

out_nb_path = os.path.join(OUT_DIR, "ntl-v5-sota-seqbatch4.ipynb")
with open(out_nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

# Build clean kernel-metadata.json with exact matching id & title
out_meta = {
    "id": "jiat220/ntl-v5-sota-seqbatch4",
    "title": "NTL V5 SOTA SeqBatch4",
    "code_file": "ntl-v5-sota-seqbatch4.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_tpu": "false",
    "enable_internet": "false",
    "competition_sources": ["name-that-llm"],
    "dataset_sources": [d for d in meta.get("dataset_sources", []) if d],
    "kernel_sources": [k for k in meta.get("kernel_sources", []) if k],
    "model_sources": [m for m in meta.get("model_sources", []) if m],
}
out_meta_path = os.path.join(OUT_DIR, "kernel-metadata.json")
with open(out_meta_path, "w", encoding="utf-8") as f:
    json.dump(out_meta, f, ensure_ascii=False, indent=2)

print("Built V5 Dual-T4 GPU Notebook successfully!")
print(f"  Notebook: {out_nb_path} ({os.path.getsize(out_nb_path)/1024:.1f} KB)")
print(f"  Sources:  {len(out_meta['dataset_sources'])} datasets, {len(out_meta['kernel_sources'])} kernels, {len(out_meta['model_sources'])} models")
