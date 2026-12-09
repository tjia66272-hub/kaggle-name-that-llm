#!/usr/bin/env bash
set -euo pipefail

export TOKENIZERS_PARALLELISM=false
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/tmp/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CODE_DIR="/work/ntl/code"
DATA_OSS="/work/ntl/data"
DATA_NVME="/tmp/ntl_data"
LOG_DIR="/work/ntl/outputs/logs"
mkdir -p "${LOG_DIR}" "${DATA_NVME}" /tmp/hf_cache

echo "===== [ENC STEP 0] Preparing exact 173k balanced corpus on local NVMe ====="
python "${CODE_DIR}/01_prepare_data_2x96g.py" \
  --data_dir "${DATA_OSS}" \
  --out_dir "${DATA_NVME}" \
  --max_per_class 10000 2>&1 | tee "${LOG_DIR}/enc_00_prep.log"

echo "===== [ENC STEP 1] 173k BF16 Forensic DeBERTa-v3-Large (5-Fold + 8B OOF KD) ====="
python "${CODE_DIR}/03_train_encoders_173k_96g.py" \
  --model_choice deberta-v3-large \
  --data_dir "${DATA_NVME}" \
  --out_dir /work/ntl/outputs/deberta_v3_large_173k_v20 \
  --stage1_epochs 2 \
  --stage2_epochs 5 \
  --teacher_oof /work/ntl/outputs/qwen3_emb_8b_v20/oof_logits.npy \
  --kd_alpha 0.25 --kd_temp 2.0 2>&1 | tee "${LOG_DIR}/enc_01_deberta173k.log"

echo "===== [ENC STEP 2] 173k BF16 Native Byte-BPE RoBERTa-Large (5-Fold + 8B OOF KD) ====="
python "${CODE_DIR}/03_train_encoders_173k_96g.py" \
  --model_choice roberta-large \
  --data_dir "${DATA_NVME}" \
  --out_dir /work/ntl/outputs/roberta_large_173k_v20 \
  --stage1_epochs 2 \
  --stage2_epochs 5 \
  --teacher_oof /work/ntl/outputs/qwen3_emb_8b_v20/oof_logits.npy \
  --kd_alpha 0.25 --kd_temp 2.0 2>&1 | tee "${LOG_DIR}/enc_02_roberta173k.log"

echo "===== ALL 173K ENCODERS DONE! ====="
ls -lh /work/ntl/outputs/deberta_v3_large_173k_v20 /work/ntl/outputs/roberta_large_173k_v20
