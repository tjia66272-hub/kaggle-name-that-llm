# 2×96GB PPU-ZW810E 一键开跑指南（Name That LLM V10 Top 1%）

## 1. 上传文件到网页版 VS Code
在 `/work/ntl` 目录中：
1. 将下载好的 `ntl_open_pool.parquet` 拖入 **`/work/ntl/data/`**（与已上传的 `train.csv`、`claude_generations.parquet`、`train_competition_format.csv` 放一起）。
2. 将本目录的 3 个文件拖入 **`/work/ntl/code/`**：
   - `01_prepare_data_2x96g.py`
   - `02_train_qwen3_emb_2x96g.py`
   - `run_8b_then_4b.sh`

## 2. 终端一键启动（建议开 `tmux` 或 `nohup` 防浏览器断连）
```bash
sed -i 's/\r$//' /work/ntl/code/run_8b_then_4b.sh
chmod +x /work/ntl/code/run_8b_then_4b.sh
nohup bash /work/ntl/code/run_8b_then_4b.sh > /work/ntl/outputs/master_run.log 2>&1 &
tail -f /work/ntl/outputs/master_run.log
```

## 3. 实时看进度（另开一个终端）
- 看 Stage-1 速度与显存：`tail -f /work/ntl/outputs/logs/01a_8b_stage1.log`
- 看 Stage-2 双卡 5 折并行：`tail -f /work/ntl/outputs/logs/01b_8b_s2_gpu0.log /work/ntl/outputs/logs/01b_8b_s2_gpu1.log`
- 看 8B / 4B 最终 5-Fold OOF 分数：`cat /work/ntl/outputs/qwen3_emb_8b_v20/cv_summary.json`

## 4. 应急排错（基本不会触发，留作兜底）
- 若 Stage-1 8B `bs=16` 遇到显存峰值 OOM，把 `run_8b_then_4b.sh` 里 `--grad_ckpt 0` 改为 `--grad_ckpt 1`（或 `--stage1_bs 8 --stage1_grad_accum 4`）即可。
- 若 Stage-1 跑完后因为任何原因中断，**无需重跑 Stage-1**：`/work/ntl/outputs/qwen3_emb_8b_v20/stage1/` 已安全保存在 OSS，直接从 STEP 1B 继续即可。
- 全部跑完后，直接打包下载 `/work/ntl/outputs/qwen3_emb_8b_v20`（剔除 `stage1/` 目录，仅需 `fold_0..4` + `oof_*.npy` + `cal_params.json` + `cv_summary.json`，约 450–600MB）和 `qwen3_emb_4b_v20_kd`（约 300–400MB），上传成私有 Kaggle Dataset 即可无缝接入 V10！
