# Kaggle — Name That LLM (18-Class LLM Authorship Attribution)

> **Antigravity + GitHub + Kaggle 三位一体竞赛工程项目**  
> 赛题：[Kaggle Featured — Name That LLM](https://www.kaggle.com/competitions/name-that-llm)（18 类前沿大语言模型短文本溯源，评估指标：**Balanced Accuracy**，离线无网代码竞赛 ≤ 9h，全榜 8,491 支队伍）

---

## 1. 核心进展与线上实验总表

| 版本 | 核心技术与改动 | 5 折 GroupKFold CV | LogLoss | Public LB | Submission ID | 关键发现 |
|---|---|---:|---:|---:|---|---|
| **对照** | V0 Word TF-IDF + LR（错误 **Random KFold**） | `0.0789` | `2.7664` | — | — | 实证同题跨模型**负干扰反转**（`-0.1915`） |
| **V0** | Word TF-IDF(1-2) + LogisticRegression | `0.2704` | `2.5096` | **`0.275`** | `59499056` | CV–LB 误差仅 `+0.0046`，验证协议高度可信 |
| **V1** | 大小写/标点敏感 33 万维多粒度 TF-IDF + LR | `0.3356` | `2.1625` | — | — | 保留 Unicode 排版与字符 n-gram (`+0.0652`) |
| **V2a** | **仅 143 维法证文体特征** + CatBoost | `0.3301` | `1.9182` | — | — | 143 维手工特征反超 4 万维词袋 (`+0.0597`) |
| **V2** | 多粒度稀疏 + 143 维文体 + LGB/XGB/Cat Stacking | **`0.4093`** | `1.7019` | **`0.396`** | `59500153` | 纯官方 2,699 条数据实现 **`+0.121` 真实 LB 跃迁** |
| **V3** | + 22.7k 无泄漏外部语料 + 保质量同门精修 | **`0.4234`** | `1.6632` | `0.361` | `59521641` | Claude-5 同门头 `+0.1243` CV，但稀疏特征在隐藏集存在域漂移 |
| **V5** | Dual-T4 三阶段架构 + GLM PB-115 (`--seq-batch 4`) | — | — | **`0.723`** | `59521649` | 跃升 `+0.327`；确认 `seq-batch=4` 吞吐偏慢导致 Stage-2 缩容 |
| **V6** | V5 + Stage-3 外部 22.7k TF-IDF 残差 | — | — | `0.722` | `59521657` | 受控 A/B 实证 Stage-3 外部稀疏残差引入 `-0.001` 漂移 |
| **V7** | `#1 0.730` 底座（54-Feat GLM Vote）+ **`--pack`** | — | — | 排队中 | — | 0 行竞态损坏 + **提速 42%**，冲击 `≥ 0.731`（Top 1.6%） |
| **V8** | V7 + **法证无弯引号 GLM 队列（Curly-Free Queue）** | — | — | 排队中 | — | 基于 EDA 发现 GLM 0% 弯引号不变量，优化似然预算分配 |
| **V9** | **3 人团队原创骨干融合**（Qwen3-8B QLoRA + 排版特殊 Token DeBERTa-v3-Large + RoBERTa-Large，训于 2026-12-08 OpenPool v20 348k） | 训练中 | — | 目标 `0.74+` | — | 冲击全榜 **Top 1%** |

---

## 2. 项目工程架构

```text
kaggle-name-that-llm/
├── README.md                              # 项目主页与实验总览
├── .gitignore                             # 严格隔离数据、大权重、密钥与个人隐私文档
├── requirements.txt                       # 本地复现依赖
├── configs/
│   └── experiment_registry.yaml           # 结构化实验与 Submission ID 注册表
├── docs/
│   ├── workflow_guide.md                  # Antigravity + GitHub + Kaggle 三位一体 SOP（可跨赛题复用）
│   ├── master_plan.md                     # Name That LLM 高分作战计划与执行手册
│   └── team_handbook.md                   # 3 人团队 90h/周 GPU 冲刺 0.74+ 分工手册
├── src/
│   ├── 01_eda_forensics.py                # 深度法证 EDA + 5 张 300 DPI 图表
│   ├── 02_fe_stylometry.py                # 143 维法证文体/排版/词汇/句法/熵特征引擎
│   ├── 03_exp_v0_v1_v2.py                 # 5 折 GroupKFold V0→V2 全量消融与 Stacking
│   ├── 04_exp_v3_external.py              # 22.7k 外部语料防泄漏过滤与精确类质量平衡加权
│   ├── 05_build_v5_gpu_notebook.py        # 构建 V5 Dual-T4 GPU 离线提交 Notebook
│   ├── 05b_build_v6_gpu_notebook.py       # 构建 V6 Dual-T4 GPU 离线提交 Notebook
│   ├── 05c_build_v7_v8_pack_notebooks.py  # 构建 V7 (`--pack`) & V8 (`--pack + Curly-Free`)
│   └── optimize_and_fuse_v9.py            # 团队 5 折 OOF 温度校准、权重寻优与 V9 注入模块
├── team_training/
│   ├── teammate_A_qwen3_8b/               # 队友 A：Qwen3-8B 两阶段 5 折 QLoRA 训练脚本
│   └── teammate_B_encoder/                # 队友 B：法证特殊 Token DeBERTa-v3-Large / RoBERTa-Large 训练脚本
├── notebooks/                             # Kaggle CLI 可直接推送的 CPU 基准与消融内核
├── results/                               # 轻量化实验消融 CSV、EDA JSON、提交追踪与特征重要性
└── scripts/                               # PowerShell 自动监听提交与一键刷新报告脚本
```

---

## 3. 核心法证与工程发现

1. **三大硬性排版不变量**：全部 5 个 Anthropic 模型与 2 个 GLM 模型的弯引号/弯撇号（`‘’“”`）触发率严格为 **`0.0%`**（OpenAI 全系达 `46.7%–58.0%`）；空格长破折号（` — `）几乎仅由 `claude-opus-4-6/5` 与 GLM 发出；同题控制下 `gemini-3.8-flash` 比 `gemini-3.7-flash` 稳定偏短 `16.5` 词。
2. **验证规则反转**：因官方训练集每道 `prompt_id` 包含 18 个不同模型回复，随机 KFold 会产生强烈负向主题排斥（CV 暴跌至 `0.0789`），必须严格按 `prompt_id` 分组（`0.2704` vs Public LB `0.275`）。
3. **Dual-T4 `llama.cpp` 管线并行竞态修复**：针对 `--seq-batch 8` 损坏 2.6% 文本 token 似然的问题，对比验证了 `--seq-batch 4`（V5/V6：0 损坏但吞吐受限致覆盖率缩水）与 **`--pack`**（V7/V8：0 损坏 + 提速 42%），并结合 EDA 提出 **Curly-Free GLM Queue**。
4. **排版无损特殊 Token 编码器（队友 B）**：针对 SentencePiece 会吞并弯引号与破折号空格的缺陷，显式注入 `[EM_SPACED]`、`[EM_TIGHT]`、`[CURLY_DQ_L]` 等专属 Token，使双向编码器完整保留法证排版信号。

---

## 4. 快速复现指令

```powershell
# 1. 下载赛题数据至 D 盘
kaggle competitions download -c name-that-llm -p D:\kaggle_name_that_llm\data --force

# 2. 执行深度法证 EDA 与 V0-V3 全量 5 折 GroupKFold 消融
python src/01_eda_forensics.py
python src/03_exp_v0_v1_v2.py
python src/04_exp_v3_external.py

# 3. 团队 OOF 融合寻优（收到两位队友的 oof_logits.npy 后执行）
python src/optimize_and_fuse_v9.py --oof qwen3=oof_a.npy --oof deberta=oof_b1.npy --oof roberta=oof_b2.npy

# 4. 推送并提交 Kaggle 离线 Notebook
kaggle kernels push -p notebooks/v2_stylometry_stack
kaggle competitions submit name-that-llm -k jiat220/ntl-v2-stylometry-stack -f submission.parquet -v 1 -m "V2 Stylometry Stack"
```
