#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# One-Click 2x96GB PPU Training Pipeline for Name That LLM (V10 Top 1% Push)
#   Step 0: Prepare leakage-free 180k balanced corpus + 5-fold train_folds on /tmp/ntl_data
#   Step 1: Train Qwen3-Embedding-8B (Stage-1 2-GPU DDP + Stage-2 Dual-GPU 5-Fold Parallel + Cal)
#   Step 2: Export 8B Stage-1 teacher logits (6.4MB fp16) in ~5 min
#   Step 3: Train Qwen3-Embedding-4B distilled from 8B (Stage-1 KD + Stage-2 OOF KD + Cal)
#   All checkpoints + OOF logits saved persistently to /work/ntl/outputs/
# ==============================================================================

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CODE_DIR="/work/ntl/code"
DATA_OSS="/work/ntl/data"
DATA_NVME="/tmp/ntl_data"
OUT_8B="/work/ntl/outputs/qwen3_emb_8b_v20"
OUT_4B="/work/ntl/outputs/qwen3_emb_4b_v20_kd"
LOG_DIR="/work/ntl/outputs/logs"
mkdir -p "${LOG_DIR}" "${OUT_8B}" "${OUT_4B}"

echo "===== [STEP 0] Preparing leakage-free data on local 2.1TB NVMe ====="
python "${CODE_DIR}/01_prepare_data_2x96g.py" \
  --data_dir "${DATA_OSS}" \
  --out_dir "${DATA_NVME}" \
  --max_per_class 10000 2>&1 | tee "${LOG_DIR}/00_prepare_data.log"

echo "===== [STEP 1A] Qwen3-Embedding-8B Stage-1 (2-GPU DDP, BF16, r=64) ====="
torchrun --nproc_per_node=2 --master_port=29501 \
  "${CODE_DIR}/02_train_qwen3_emb_2x96g.py" \
  --mode stage1 \
  --model_path /work/models/qwen3-emb-8b \
  --data_dir "${DATA_NVME}" \
  --out_dir "${OUT_8B}" \
  --use_instruction 1 \
  --max_len 512 \
  --lora_r 64 --lora_alpha 128 \
  --stage1_epochs 1 --stage1_bs 16 --stage1_grad_accum 2 --stage1_lr 1.5e-4 \
  --grad_ckpt 0 2>&1 | tee "${LOG_DIR}/01a_8b_stage1.log"

echo "===== [STEP 1B] Qwen3-Embedding-8B Stage-2 (5 Folds Parallel on 2 GPUs) ====="
CUDA_VISIBLE_DEVICES=0 python "${CODE_DIR}/02_train_qwen3_emb_2x96g.py" \
  --mode stage2 --folds 0,2,4 \
  --model_path /work/models/qwen3-emb-8b \
  --data_dir "${DATA_NVME}" \
  --out_dir "${OUT_8B}" \
  --use_instruction 1 --max_len 512 \
  --lora_r 64 --lora_alpha 128 \
  --stage2_epochs 4 --stage2_bs 16 --stage2_grad_accum 1 --stage2_lr 6.0e-5 \
  --infer_bs 32 --grad_ckpt 0 > "${LOG_DIR}/01b_8b_s2_gpu0.log" 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 python "${CODE_DIR}/02_train_qwen3_emb_2x96g.py" \
  --mode stage2 --folds 1,3 \
  --model_path /work/models/qwen3-emb-8b \
  --data_dir "${DATA_NVME}" \
  --out_dir "${OUT_8B}" \
  --use_instruction 1 --max_len 512 \
  --lora_r 64 --lora_alpha 128 \
  --stage2_epochs 4 --stage2_bs 16 --stage2_grad_accum 1 --stage2_lr 6.0e-5 \
  --infer_bs 32 --grad_ckpt 0 > "${LOG_DIR}/01b_8b_s2_gpu1.log" 2>&1 &
PID1=$!

wait ${PID0}
wait ${PID1}

echo "===== [STEP 1C] Finalize Qwen3-Embedding-8B 5-Fold OOF & Calibration ====="
python "${CODE_DIR}/02_train_qwen3_emb_2x96g.py" \
  --mode finalize \
  --model_path /work/models/qwen3-emb-8b \
  --data_dir "${DATA_NVME}" \
  --out_dir "${OUT_8B}" 2>&1 | tee "${LOG_DIR}/01c_8b_finalize.log"

echo "===== [STEP 2] Export 8B Stage-1 Soft Teacher Logits (for 4B Distillation) ====="
torchrun --nproc_per_node=2 --master_port=29502 \
  "${CODE_DIR}/02_train_qwen3_emb_2x96g.py" \
  --mode export_teacher \
  --model_path /work/models/qwen3-emb-8b \
  --data_dir "${DATA_NVME}" \
  --out_dir "${OUT_8B}" \
  --teacher_out "${DATA_NVME}/s1_teacher_8b.npy" \
  --use_instruction 1 --max_len 512 --infer_bs 48 2>&1 | tee "${LOG_DIR}/02_export_teacher.log"

echo "===== [STEP 3A] Qwen3-Embedding-4B Stage-1 KD (2-GPU DDP, BF16, r=64) ====="
torchrun --nproc_per_node=2 --master_port=29503 \
  "${CODE_DIR}/02_train_qwen3_emb_2x96g.py" \
  --mode stage1 \
  --model_path /work/models/qwen3-emb-4b \
  --data_dir "${DATA_NVME}" \
  --out_dir "${OUT_4B}" \
  --use_instruction 1 --max_len 512 \
  --lora_r 64 --lora_alpha 128 \
  --stage1_epochs 1 --stage1_bs 24 --stage1_grad_accum 1 --stage1_lr 2.0e-4 \
  --teacher_logits "${DATA_NVME}/s1_teacher_8b.npy" --kd_alpha 0.45 --kd_temp 2.0 \
  --grad_ckpt 0 2>&1 | tee "${LOG_DIR}/03a_4b_stage1.log"

echo "===== [STEP 3B] Qwen3-Embedding-4B Stage-2 OOF-KD (5 Folds Parallel on 2 GPUs) ====="
CUDA_VISIBLE_DEVICES=0 python "${CODE_DIR}/02_train_qwen3_emb_2x96g.py" \
  --mode stage2 --folds 0,2,4 \
  --model_path /work/models/qwen3-emb-4b \
  --data_dir "${DATA_NVME}" \
  --out_dir "${OUT_4B}" \
  --use_instruction 1 --max_len 512 \
  --lora_r 64 --lora_alpha 128 \
  --stage2_epochs 4 --stage2_bs 24 --stage2_grad_accum 1 --stage2_lr 8.0e-5 \
  --teacher_oof "${OUT_8B}/oof_logits.npy" --kd_alpha 0.35 --kd_temp 2.0 \
  --infer_bs 48 --grad_ckpt 0 > "${LOG_DIR}/03b_4b_s2_gpu0.log" 2>&1 &
PID2=$!

CUDA_VISIBLE_DEVICES=1 python "${CODE_DIR}/02_train_qwen3_emb_2x96g.py" \
  --mode stage2 --folds 1,3 \
  --model_path /work/models/qwen3-emb-4b \
  --data_dir "${DATA_NVME}" \
  --out_dir "${OUT_4B}" \
  --use_instruction 1 --max_len 512 \
  --lora_r 64 --lora_alpha 128 \
  --stage2_epochs 4 --stage2_bs 24 --stage2_grad_accum 1 --stage2_lr 8.0e-5 \
  --teacher_oof "${OUT_8B}/oof_logits.npy" --kd_alpha 0.35 --kd_temp 2.0 \
  --infer_bs 48 --grad_ckpt 0 > "${LOG_DIR}/03b_4b_s2_gpu1.log" 2>&1 &
PID3=$!

wait ${PID2}
wait ${PID3}

echo "===== [STEP 3C] Finalize Qwen3-Embedding-4B 5-Fold OOF & Calibration ====="
python "${CODE_DIR}/02_train_qwen3_emb_2x96g.py" \
  --mode finalize \
  --model_path /work/models/qwen3-emb-4b \
  --data_dir "${DATA_NVME}" \
  --out_dir "${OUT_4B}" 2>&1 | tee "${LOG_DIR}/03c_4b_finalize.log"

echo "===== ALL DONE! Artifacts saved persistently under /work/ntl/outputs/ ====="
ls -lh "${OUT_8B}" "${OUT_4B}"
