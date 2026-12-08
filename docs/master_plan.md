# Name That LLM 竞赛作战计划与执行手册
> **赛题**：Kaggle Featured Competition — *Name That LLM* (`name-that-llm`)  
> **本地工作目录**：`D:\kaggle_name_that_llm\`  
> **核心目标**：冲刺 Top 1%–2%（`≥ 0.731–0.745+`）+ 完整可复现消融实验体系

---

## 一、目标量化拆解

| 维度 | 量化标准 | 当前赛题分位线（共 8,491 支队伍） | 项目目标 |
|---|---|---|---|
| **线上排行榜成绩** | Kaggle Featured 前 10% 为核心基准 | Top 10% = `0.729`（Rank 849）；Top 2% = `0.730`（Rank 169）；Top 1% = `0.738`（Rank 84） | **冲刺 `≥ 0.731–0.745+`（Top 1%–2%）** |
| **实验消融体系** | EDA + 特征工程 + 模型对比 + 消融分析 + 全量 Submission ID 追踪 | 严格 5-Fold `StratifiedGroupKFold(prompt_id)` 无泄漏验证 | 完整 V0→V9 渐进式消融 + 10+ 高清图表 + 全量实验台账 |
| **团队工程化协作** | 三位一体（Antigravity + GitHub + Kaggle） | 3 人团队 × 30h/周免费 Kaggle GPU 算力 | 统一折划分、统一 OOF 接口、分支/PR 协同迭代 |

---

## 二、赛题核心机制与技术诊断

1. **任务定义**：18 分类文本溯源（Authorship Attribution），识别 40–250 词短文本由哪一个前沿大模型生成：
   - **OpenAI (5)**：`gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`
   - **Anthropic (5)**：`claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5`
   - **Google (4)**：`gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`
   - **Zhipu / GLM (2)**：`glm-5.3`, `glm-5.3-flash`（**开源权重！可计算真实 Token 级自回归似然指纹**）
   - **Qwen (1)**：`qwen3.8-max`
   - **Moonshot (1)**：`kimi-k3`
2. **评估指标**：`Balanced Accuracy`（18 类宏平均召回率）。弱类（如 `claude-fable-5`、`glm-5.3`、`gemini-3.7/3.8` 同门兄弟）对总分拖累极大。
3. **验证陷阱**：
   - `train.csv` 共 2,699 条样本、150 个 `prompt_id`（几乎每个 prompt 含 18 个模型各一条回复）。
   - `test.csv`（隐藏测试集约 4,000 条）均来自**未见过的全新 prompt**，且每个 prompt 仅出现约 1–2 条文本（无 `prompt_id` 列，整组 Sinkhorn 分配在线上会失效）。
   - **铁律**：本地必须采用 **5-Fold `StratifiedGroupKFold(groups=prompt_id)`**，并在报告中量化展示 Random KFold 与 GroupKFold 的反转偏差（`0.0789` vs `0.2704`）。
4. **代码竞赛规则**：无网离线运行（`Internet Off`）、CPU/GPU ≤ 9 小时、输出 `submission.parquet`（列为 `id`, `model`）、允许公开免费外部数据与预训练模型。

---

## 三、V0 → V9 渐进式高分路线图

| 版本 | 硬件 | 核心技术方案 | 预期 / 实测 CV & LB | 工程与方法价值 |
|---|---|---|---|---|
| **V0** | CPU | Word TF-IDF (1–2) + LogisticRegression + 5-Fold `StratifiedGroupKFold` | CV `0.2704` / LB `0.275` | 建立严格无泄漏基线，实测 Random vs Group CV 反转现象 |
| **V1** | CPU | **大小写/标点敏感多粒度 TF-IDF**（Word 1–3 + Char 2–6 + Char-WB 3–5）+ 多线性模型族 | CV `0.3356`–`0.3519` | 证明表面标点、大小写与字符 n-gram 对 LLM 溯源的显著增益 |
| **V2** | CPU | **143 维法证文体特征工程**（Unicode 排版指纹、句长节律、TTR/Hapax/Yule's K、话语标志词、熵/压缩比）+ LightGBM/XGBoost/CatBoost + 二层 Stacking | CV `0.4093` / LB `0.396` | 纯手工特征工程 + 异构融合拉升 `+0.121` LB |
| **V3** | CPU | **两阶段外部公开语料增强 + Mass-Preserving 同门残差头**：CC0 24k Claude + CC BY 13k All-18 | CV `0.4234` / LB `0.361` | 揭示稀疏特征下外部数据的域偏移风险 |
| **V5/V6** | 2×T4 GPU | 多阶段深度 + GLM 自回归似然（`--seq-batch 4` 竞态修复基线验证） | LB `0.723` / `0.722` | 诊断 `ozertuu v114` 缺 54-Feature Vote 与 `--seq-batch 4` 降速瓶颈 |
| **V7/V8** | 2×T4 GPU | `#1 0.730` 底座 + **`V1_PACK=True`**（0 损坏且提速 42%）+ **Curly-Free GLM Queue** 法证队列优化 | 冲刺 `0.731–0.736+` | 越过 636 支 `0.730` 同分拥堵带 |
| **V9** | 3 人 × 2×T4 GPU | **团队自训多架构深度骨干融合**：Teammate A（Qwen3-8B 两阶段 QLoRA）+ Teammate B（排版无损 DeBERTa-v3-Large / RoBERTa-Large）在 385k 最新语料微调后注入 Stage 1 | 冲刺 `0.740+` (Top 1%) | 真正原创深度模型资产 + 跨架构多样性突破 |

---

## 四、项目目录结构（与 GitHub 仓库一致）

```text
kaggle-name-that-llm/
├── configs/                 # 实验注册表与超参配置（experiment_registry.yaml）
├── docs/                    # 三位一体工作流指南、作战计划、团队协作手册
├── src/                     # 核心 EDA、143 维法证特征引擎、V0-V3 消融、V5-V8 构建器、V9 融合器
├── team_training/           # 3 人团队并行训练脚本（Qwen3-8B QLoRA + DeBERTa/RoBERTa）
├── notebooks/               # Kaggle CLI 推送内核源码与 kernel-metadata.json
├── results/                 # 轻量结构化实验结果（CSV/JSON 指标与 Submission 台账）
├── scripts/                 # PowerShell 自动化监控提交与结果刷新脚本
└── data/ & deliverables/    # 受 .gitignore 保护，仅保留本地 D 盘，不上传 GitHub
```
