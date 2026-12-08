# Antigravity + GitHub + Kaggle 三位一体竞赛开发 SOP

本规范旨在将所有机器学习与数据科学竞赛（NLP、Tabular、CV、Playground、Featured）沉淀为**可复用、可追踪、零泄漏、团队协同**的标准工程体系。

---

## 一、三端职责边界

| 平台/工具 | 核心定位 | 负责事项 |
|---|---|---|
| **Antigravity (本地 IDE / Agent)** | 大脑与研发中枢 | 法证 EDA、特征工程脚本开发、本地快速验证、代码审查、消融分析、自动生成实验报告与答辩 PPT |
| **GitHub (via GitHub MCP)** | 版本控制与团队协同中枢 | 私有仓库托管源码/实验注册表/文档、分支管理（`main` / `exp/*` / `team/*`）、PR 审查与变更留痕 |
| **Kaggle (via Kaggle CLI / MCP)** | 云端算力与评测平台 | 数据托管、3×30h/周免费 Dual-T4 GPU 训练、离线无网推理执行、排行榜评测与 Submission ID 留档 |

---

## 二、标准项目目录模板（适用于任何新赛题）

```text
<competition-repo>/
├── README.md                  # 赛题概览、CV/LB 总表、复现指令
├── .gitignore                 # 严禁提交数据、大权重、密钥与隐私文档
├── requirements.txt           # 锁定依赖环境
├── configs/
│   └── experiment_registry.yaml  # 结构化记录每次实验的 CV、LB、Submission ID 与结论
├── docs/
│   ├── workflow_guide.md      # 本 SOP 文档
│   ├── master_plan.md         # 赛题高分作战方案
│   └── team_handbook.md       # 多人协作与分工规范
├── src/
│   ├── 01_eda_*.py            # 数据完整性检查 + 法证 EDA + 300 DPI 可视化
│   ├── 02_fe_*.py             # 可离线复用的模块化特征引擎
│   ├── 03_exp_baseline.py     # V0-V2 本地严格分组 CV 与消融实验
│   ├── 04_exp_external.py     # 外部数据防泄漏引入与领域加权验证
│   ├── 05_build_kaggle_*.py   # 自动生成并 AST 校验离线 Kaggle 提交 Notebook
│   └── optimize_and_fuse.py   # 多成员 OOF 温度校准与最优融合寻优
├── team_training/             # 队友独立的 Kaggle GPU 训练脚本（严格共享同一套 CV Fold）
├── notebooks/                 # Kaggle CLI 推送目录（含 kernel-metadata.json）
├── results/                   # 轻量级可追踪产物（消融 CSV、特征重要性、EDA JSON、提交记录）
└── scripts/                   # 自动化监听提交与一键刷新文档脚本
```

---

## 三、标准迭代闭环（5 步铁律）

1. **先定验证铁律，再写第一行模型代码**
   - 固化统一折次划分（如 `StratifiedGroupKFold(groups=prompt_id)`）并落盘，全队所有模型严格对齐同一份 OOF。
   - 每次改动只变 1 个受控变量（单变量 A/B 消融），正向/负向结果一律登记进 `configs/experiment_registry.yaml`。
2. **代码入库规范（GitHub）**
   - 活跃竞赛期间仓库**必须设为 `Private`**（遵守 Kaggle 规则）。
   - 严禁提交 `data/`、`*.npy`、`*.parquet`、`*.pt`、`*.safetensors`、`kaggle.json`、`access_token` 等大文件或凭证。
   - 每次重大版本里程碑（`V0`、`V2`、`V5`、`V7`、`V9`）通过 GitHub MCP 或 Git 提交清晰 commit message（如 `feat(v7): enable --pack 0-corruption speedup on #1 0.730 base`）。
3. **云端提交规范（Kaggle）**
   - 所有提交统一通过 `kaggle kernels push` + `kaggle competitions submit` 执行，每次提交必须带清晰 `-m` 描述。
   - 跑完后通过 `kaggle competitions submissions -c <slug> --csv` 归档完整 **Submission ID** 与 **Public LB** 到 `results/submissions_history.csv`。
4. **多人协作规范（3 人 90h/周 GPU）**
   - 每日 5 次提交额度按队伍共享，群内报备再提交；训练脚本跑完只打包 **Private Dataset** 共享，不直接点 Submit。
   - 新成员模型必须先通过 `optimize_and_fuse.py` 验证 5 折 OOF 增益，确认有效后再合入主推理流水线。
5. **跨赛题一键复用**
   - 参加下一场竞赛（Titanic / Playground / CV / NLP）时，只需在 GitHub 复制本目录骨架、替换 `src/01–05` 与 `configs/experiment_registry.yaml`，即可 10 分钟搭好完整竞赛流水线。
