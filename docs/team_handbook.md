# 3 人团队 0.74+（Top 1%）自训模型冲榜操作手册

> **核心目标**：充分利用 3 人合计 **90h/周免费 Kaggle Dual-T4 GPU**，在 **2026-12-08 最新发布的 348k Route-Checked OpenPool v20 + 24k CC0 Claude + 13k 全 18 语料** 上训练两套公开 `0.730` 流水线里**完全没有**的原创异构 5 折深度模型，然后无缝融合进我们的 `V7/V8`（`--pack` + `Curly-Free GLM Queue`）打造 **V9 冲刺 `0.74+`（Top 1%）**！

---

## 一、全队防泄漏统一约定（必读）

1. 两份训练脚本内置了**完全一致的 5 折 `StratifiedGroupKFold(groups=prompt_id)`** 和 **字母序 18 类标签**，所有人训练产出的 `oof_logits.npy` `(2699, 18)` 行列一一对齐，可直接做零泄漏本地集成验证。
2. 外部语料均已自动剔除 `train_prompt_replay`（3,857 条）及与 `train.csv` 重合文本，并对 18 类做每类最多 2,000 条均衡采样（共约 36,000 条纯净 Stage-1 语料）。
3. **训练阶段可以开启 Internet ON**；最终将输出目录保存为 **Kaggle Dataset（Private，共享给全队）**，由组长挂载进 **离线 V9 推理提交 Notebook**。

---

## 二、队友 A 任务：5 折两阶段 `Qwen3-8B` QLoRA（Decoder-Only 骨干）

- **代码文件**：`team_training/teammate_A_qwen3_8b/train_teammateA_qwen3_8b.py`
- **预计耗时**：约 **3.5 ～ 4.5 小时**（Dual-T4 并行跑完 Stage-1 + 全部 5 折 Stage-2，仅消耗 ~4h 个人周配额）
- **预期单模型 5 折 GroupKFold CV**：**`0.65 – 0.70+`**

### 队友 A 启动操作
1. Kaggle 新建 Notebook，导入/粘贴脚本，设置 `GPU T4 x2` + `Internet ON`。
2. 添加 5 个输入：`name-that-llm` + Model `qwen-lm/qwen-3/Transformers/8b-base/1` + 3 个公开数据集（`crtproduction/name-that-llm-open-pool`、`kaanefekeles/ntl-claude-api-generations`、`alisheryusufov/name-that-llm-13k-api-responses-with-provenance`）。
3. 点击 **Save Version → Save & Run All (Commit)**；跑完将输出目录保存为 Private Dataset 共享给全队，并回传 `oof_logits.npy` 与 `oof_metrics.json`。

---

## 三、队友 B 任务：5 折两阶段 `DeBERTa-v3-large` + `RoBERTa-large`（双向编码器异构对）

- **代码文件**：`team_training/teammate_B_encoder/train_teammateB_encoder.py`
- **独家亮点**：内置**法证排版无损特殊 Token 注入**（`[EM_SPACED]`、`[EM_TIGHT]`、`[CURLY_DQ_L]` 等）+ Layer-wise LR Decay (`0.92`) + Last-4 层注意力池化 + 5× Multi-Sample Dropout。
- **预计耗时**：`deberta-v3-large` 约 2.2h；改 `MODEL_CHOICE = "roberta-large"` 第二轮约 1.8h；离线 4,000 条推理仅 ~45 秒！

---

## 四、组长收口：合成 V9 冲击 `0.74+`（Top 1%）

收到 `oof_logits.npy` 与私有模型 Dataset 后，运行 `src/optimize_and_fuse_v9.py` 校准融合权重并注入 V7/V8 Stage-1 `FINAL_LOGITS`，离线推送提交 V9。
