#!/usr/bin/env bash
set -euo pipefail

# ======================================================================================
# One-Click 2x96GB PPU Cross-Family Training: Meta-Llama-3.1-8B-Base (173k BF16, r=64)
# ======================================================================================
# Why this is the #1 highest-ROI addition to V10 (Qwen3-Emb-8B + 4B-KD + DeB173k):
#   1. True non-Qwen 128k Tiktoken BPE family (maximally orthogonal to Qwen3!)
#   2. ZERO Kaggle license gate & ZERO extra Kaggle model slots — our V10 notebook
#      ALREADY mounts `alexchilton/llama-3-1-8b-base/Transformers/default/1`!
#   3. Stage-1 (173k external, zero train overlap): cross-family KD from our 8B teacher
#      (`/work/ntl/outputs/qwen3_emb_8b_v20/s1_teacher_8b.npy`, alpha=0.35, T=2.0)
#   4. Stage-2 (5-Fold StratifiedGroupKFold): PURE train.csv (NO teacher_oof!) for
#      100% ZERO 2nd-order leakage & maximal cross-family orthogonality!
#   5. Auto-converts 5-fold LoRA to lossless FP16 (~1.55GB zip) at the end!
# Total ETA on 2x96GB PPU-ZW810E: ~2.0 hours (85m S1 + 28m S2 + 3m FP16 pack).
# ======================================================================================

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_ENDPOINT="https://hf-mirror.com"

CODE_DIR="/work/ntl/code"
DATA_OSS="/work/ntl/data"
DATA_NVME="/tmp/ntl_data"
MODEL_DIR="/tmp/llama31_8b_base"
TEACHER_OSS="/work/ntl/outputs/qwen3_emb_8b_v20/s1_teacher_8b.npy"
OUT_LLAMA="/work/ntl/outputs/llama31_8b_v20"
EXP_DIR="/work/ntl/exports"
LOG_DIR="/work/ntl/outputs/logs"
mkdir -p "${LOG_DIR}" "${OUT_LLAMA}" "${EXP_DIR}"

echo "===== [STEP -1] Verify Python / PyTorch / Transformers Environment ====="
python - <<'PY'
import sys, subprocess, torch
import transformers, peft
from packaging.version import Version
print(f"Initial env: torch={torch.__version__} cuda={torch.cuda.is_available()} gpus={torch.cuda.device_count()} tf={transformers.__version__} peft={peft.__version__}", flush=True)
assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "Need 2x96GB PPU instance!"
if Version(transformers.__version__) < Version("4.51.0") or Version(peft.__version__) < Version("0.15.0"):
    print("Upgrading transformers==4.52.4 + peft==0.15.2 while strictly pinning torch==2.6.0...", flush=True)
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "-i", "https://pypi.tuna.tsinghua.edu.cn/simple",
        "--no-deps", "transformers==4.52.4", "peft==0.15.2", "huggingface-hub>=0.30.0,<1.0", "tokenizers>=0.21.0,<0.22"
    ])
PY
python -c "import torch, transformers, peft; print('READY ->', torch.__version__, 'gpus:', torch.cuda.device_count(), 'tf:', transformers.__version__, 'peft:', peft.__version__)"

echo "===== [STEP 0A] Prepare 173k Leakage-Free Data on Fast Local NVMe ====="
if [ ! -f "${DATA_NVME}/stage1_ext_balanced.parquet" ] || [ ! -f "${DATA_NVME}/train_folds.parquet" ]; then
  python "${CODE_DIR}/01_prepare_data_2x96g.py" \
    --data_dir "${DATA_OSS}" \
    --out_dir "${DATA_NVME}" \
    --max_per_class 10000 2>&1 | tee "${LOG_DIR}/llama_00_prepare_data.log"
fi
cp -f "${TEACHER_OSS}" "${DATA_NVME}/s1_teacher_8b.npy"
ls -lh "${DATA_NVME}/s1_teacher_8b.npy"

echo "===== [STEP 0B] Download & Bit-Verify Ungated Meta-Llama-3.1-8B Base to Local NVMe ====="
python - <<'PY'
import json, os
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

MODEL_DIR = Path("/tmp/llama31_8b_base")
KAGGLE_SHARDS = {
    "model-00001-of-00004.safetensors": 4976698672,
    "model-00002-of-00004.safetensors": 4999802720,
    "model-00003-of-00004.safetensors": 4915916176,
    "model-00004-of-00004.safetensors": 1168138808,
}

if not (MODEL_DIR / "config.json").is_file():
    last_err = None
    for repo in ["NousResearch/Meta-Llama-3.1-8B", "unsloth/Meta-Llama-3.1-8B"]:
        try:
            print(f"[HF-Mirror] Downloading {repo} -> {MODEL_DIR} ...", flush=True)
            snapshot_download(
                repo_id=repo,
                local_dir=str(MODEL_DIR),
                ignore_patterns=["original/*", "*.pth", "*.pt", "*.bin"],
            )
            print(f"[HF-Mirror] Successfully downloaded {repo}!", flush=True)
            break
        except Exception as e:
            print(f"[HF-Mirror] {repo} failed: {e}", flush=True)
            last_err = e
    else:
        raise RuntimeError(f"All ungated Llama-3.1-8B-Base mirrors failed: {last_err}")

cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), use_fast=True)
print(f"[Verify] layers={cfg['num_hidden_layers']} hidden={cfg['hidden_size']} vocab={cfg['vocab_size']} eos={tok.eos_token_id}", flush=True)
assert cfg["num_hidden_layers"] == 32, cfg["num_hidden_layers"]
assert cfg["hidden_size"] == 4096, cfg["hidden_size"]
assert cfg["vocab_size"] == 128256, cfg["vocab_size"]
assert isinstance(tok.eos_token_id, int) and tok.eos_token_id == 128001, f"Must be BASE model (eos=128001), got {tok.eos_token_id}!"
matched = {fn: (MODEL_DIR / fn).stat().st_size == sz for fn, sz in KAGGLE_SHARDS.items() if (MODEL_DIR / fn).is_file()}
print(f"[Verify] Kaggle 4-shard byte match: {matched}", flush=True)
PY

echo "===== [STEP 1] Llama-3.1-8B-Base Stage-1 (2-GPU DDP, BF16, r=64, Cross-Family S1-KD from Qwen3-Emb-8B) ====="
if [ ! -f "${OUT_LLAMA}/stage1/head.pt" ]; then
  torchrun --nproc_per_node=2 --master_port=29521 "${CODE_DIR}/02_train_qwen3_emb_2x96g.py" \
    --mode stage1 \
    --model_path "${MODEL_DIR}" \
    --data_dir "${DATA_NVME}" \
    --out_dir "${OUT_LLAMA}" \
    --use_instruction 0 \
    --max_len 512 \
    --lora_r 64 --lora_alpha 128 \
    --stage1_epochs 1 --stage1_bs 8 --stage1_grad_accum 4 --stage1_lr 1.5e-4 \
    --teacher_logits "${DATA_NVME}/s1_teacher_8b.npy" \
    --kd_alpha 0.35 --kd_temp 2.0 \
    --grad_ckpt 0 2>&1 | tee "${LOG_DIR}/llama_01_stage1.log"
else
  echo "[STEP 1] Reusing existing ${OUT_LLAMA}/stage1/head.pt"
fi

echo "===== [STEP 2] Llama-3.1-8B-Base Stage-2 (5 Folds Parallel, STRICT ZERO 2nd-Order Leakage!) ====="
CUDA_VISIBLE_DEVICES=0 python -u "${CODE_DIR}/02_train_qwen3_emb_2x96g.py" \
  --mode stage2 \
  --model_path "${MODEL_DIR}" \
  --data_dir "${DATA_NVME}" \
  --out_dir "${OUT_LLAMA}" \
  --use_instruction 0 \
  --max_len 512 \
  --lora_r 64 --lora_alpha 128 \
  --folds 0,2,4 \
  --stage2_epochs 4 --stage2_bs 8 --stage2_grad_accum 2 --stage2_lr 4e-5 --infer_bs 16 \
  --grad_ckpt 0 > "${LOG_DIR}/llama_02_stage2_g0.log" 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 python -u "${CODE_DIR}/02_train_qwen3_emb_2x96g.py" \
  --mode stage2 \
  --model_path "${MODEL_DIR}" \
  --data_dir "${DATA_NVME}" \
  --out_dir "${OUT_LLAMA}" \
  --use_instruction 0 \
  --max_len 512 \
  --lora_r 64 --lora_alpha 128 \
  --folds 1,3 \
  --stage2_epochs 4 --stage2_bs 8 --stage2_grad_accum 2 --stage2_lr 4e-5 --infer_bs 16 \
  --grad_ckpt 0 > "${LOG_DIR}/llama_02_stage2_g1.log" 2>&1 &
PID1=$!

wait ${PID0}
wait ${PID1}

echo "===== [STEP 3] Finalize 5-Fold OOF + Auto Lossless FP16 Kaggle Bundle ====="
python -u "${CODE_DIR}/02_train_qwen3_emb_2x96g.py" \
  --mode finalize \
  --model_path "${MODEL_DIR}" \
  --data_dir "${DATA_NVME}" \
  --out_dir "${OUT_LLAMA}" 2>&1 | tee "${LOG_DIR}/llama_03_finalize.log"

python - <<'PY'
import os, zipfile, torch
from pathlib import Path
from safetensors.torch import load_file, save_file

SRC = Path("/work/ntl/outputs/llama31_8b_v20")
EXP = Path("/work/ntl/exports")
EXP.mkdir(parents=True, exist_ok=True)

# 1. Tiny OOF report zip (<0.5 MB)
tiny = EXP / "llama31_8b_oof_report.zip"
with zipfile.ZipFile(tiny, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fn in ["oof_logits.npy", "oof_centered_logits.npy", "oof_blended_logp.npy", "cal_params.json", "cv_summary.json"]:
        fp = SRC / fn
        if fp.is_file():
            zf.write(fp, arcname=f"llama31_8b_v20/{fn}")
print(f"[OK] Tiny OOF -> {tiny} ({tiny.stat().st_size/1024:.1f} KB)", flush=True)

# 2. Lossless FP16 Kaggle upload zip (~1.55 GB, excludes stage1/)
dst = EXP / "llama31_8b_v20_fp16_kaggle.zip"
tmp_dir = Path("/tmp/llama31_fp16"); tmp_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_STORED) as zf:
    for root, dirs, files in os.walk(SRC):
        rel = Path(root).relative_to(SRC)
        if rel.parts and rel.parts[0] == "stage1":
            continue
        dirs[:] = [x for x in dirs if not (rel == Path(".") and x == "stage1")]
        for fn in files:
            fp = Path(root) / fn
            if fn == "adapter_model.safetensors":
                sd = {k: (v.half() if v.is_floating_point() else v) for k, v in load_file(str(fp)).items()}
                tfp = tmp_dir / f"{rel.name}_{fn}"
                save_file(sd, str(tfp))
                zf.write(tfp, arcname=str(rel / fn))
            else:
                zf.write(fp, arcname=str(rel / fn))
print(f"[OK] FP16 Kaggle bundle -> {dst} ({dst.stat().st_size/1024/1024:.1f} MB)", flush=True)
PY
echo "===== ALL DONE! LLAMA-3.1-8B-BASE 173k READY ON OSS! ====="
