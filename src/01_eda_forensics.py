import json
import os
import re
import math
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Configure clean Chinese + English typography on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
sns.set_style("whitegrid", {"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"]})

DATA_DIR = r"D:\kaggle_name_that_llm\data"
META_DIR = r"D:\kaggle_name_that_llm\meta"
FIG_DIR = r"D:\kaggle_name_that_llm\outputs\figures"
OOF_DIR = r"D:\kaggle_name_that_llm\outputs\oof"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OOF_DIR, exist_ok=True)

FAMILY_MAP = {
    "gpt-5.5": "OpenAI",
    "gpt-5.6-luna": "OpenAI",
    "gpt-5.6-sol": "OpenAI",
    "gpt-5.6-terra": "OpenAI",
    "gpt-6-astra": "OpenAI",
    "claude-fable-5": "Anthropic",
    "claude-opus-4-6": "Anthropic",
    "claude-opus-4-8": "Anthropic",
    "claude-opus-5": "Anthropic",
    "claude-sonnet-5": "Anthropic",
    "gemini-3.1-pro-preview": "Google",
    "gemini-3.6-flash": "Google",
    "gemini-3.7-flash": "Google",
    "gemini-3.8-flash": "Google",
    "glm-5.3": "Zhipu (GLM)",
    "glm-5.3-flash": "Zhipu (GLM)",
    "qwen3.8-max": "Qwen",
    "kimi-k3": "Moonshot",
}

MODEL_ORDER = list(FAMILY_MAP.keys())
FAMILY_PALETTE = {
    "OpenAI": "#10a37f",
    "Anthropic": "#d97757",
    "Google": "#4285f4",
    "Zhipu (GLM)": "#7c3aed",
    "Qwen": "#f59e0b",
    "Moonshot": "#ec4899",
}

def main():
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    train["family"] = train["model"].map(FAMILY_MAP)

    # Basic integrity checks
    missing = train.isnull().sum().to_dict()
    dup_ids = int(train["id"].duplicated().sum())
    dup_texts = int(train["text"].duplicated().sum())
    n_prompts = int(train["prompt_id"].nunique())
    prompt_sizes = train.groupby("prompt_id").size()
    incomplete_prompts = prompt_sizes[prompt_sizes < 18].to_dict()

    # Core surface & typographic forensic metrics
    s = train["text"].fillna("")
    train["n_chars"] = s.str.len()
    train["n_words"] = s.str.split().str.len()
    train["n_sents"] = s.apply(lambda t: max(1, len(re.findall(r"[.!?]+(?:\s|$)", t))))
    train["avg_word_len"] = s.apply(lambda t: np.mean([len(w) for w in re.findall(r"[A-Za-z]+", t)]) if re.findall(r"[A-Za-z]+", t) else 0.0)
    train["avg_sent_len"] = train["n_words"] / train["n_sents"]
    train["sent_len_std"] = s.apply(
        lambda t: float(np.std([len(x.split()) for x in re.split(r"[.!?]+", t) if x.strip()]))
        if len([x for x in re.split(r"[.!?]+", t) if x.strip()]) > 1 else 0.0
    )
    train["ttr"] = s.apply(lambda t: len(set(re.findall(r"[a-z]+", t.lower()))) / max(1, len(re.findall(r"[a-z]+", t.lower()))))

    # Within-prompt centered length residuals
    train["words_vs_prompt"] = train["n_words"] - train.groupby("prompt_id")["n_words"].transform("mean")
    train["chars_vs_prompt"] = train["n_chars"] - train.groupby("prompt_id")["n_chars"].transform("mean")

    # Typographic & Unicode features per 1,000 characters
    k = train["n_chars"].clip(lower=1) / 1000.0
    typo_cols = {}
    typo_specs = {
        "em_dash_total": lambda t: t.count("\u2014"),
        "em_dash_spaced": lambda t: len(re.findall(r"\s\u2014\s", t)),
        "em_dash_tight": lambda t: len(re.findall(r"\S\u2014\S", t)),
        "en_dash": lambda t: t.count("\u2013"),
        "hyphen_word": lambda t: len(re.findall(r"[A-Za-z]-[A-Za-z]", t)),
        "curly_dquote": lambda t: t.count("\u201c") + t.count("\u201d"),
        "straight_dquote": lambda t: t.count('"'),
        "curly_apos": lambda t: t.count("\u2019") + t.count("\u2018"),
        "straight_apos": lambda t: t.count("'"),
        "semicolon": lambda t: t.count(";"),
        "colon": lambda t: t.count(":"),
        "parens": lambda t: t.count("("),
        "comma": lambda t: t.count(","),
        "non_ascii": lambda t: sum(1 for c in t if ord(c) > 127),
        "digits": lambda t: sum(1 for c in t if c.isdigit()),
        "uppercase": lambda t: sum(1 for c in t if c.isupper()),
        "newlines": lambda t: t.count("\n"),
        "markdown_star": lambda t: t.count("*"),
    }
    for name, fn in typo_specs.items():
        train[name] = s.apply(fn) / k
        typo_cols[name] = name

    # Lexical / Discourse markers per 1,000 words
    kw = train["n_words"].clip(lower=1) / 1000.0
    discourse_words = [
        "we", "our", "rather", "yet", "however", "notably", "crucially",
        "ultimately", "essentially", "indeed", "moreover", "furthermore",
        "thus", "therefore", "particularly", "perhaps", "simply", "actually",
        "meanwhile", "specifically", "fundamentally", "because", "while", "though"
    ]
    for w in discourse_words:
        pat = re.compile(rf"\b{w}\b", re.IGNORECASE)
        train[f"kw_{w}"] = s.apply(lambda t, p=pat: len(p.findall(t))) / kw

    # ---- Figure 1: Class & Family Distribution + Length Overview ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.3, 1.0]})
    counts = train["model"].value_counts().reindex(MODEL_ORDER)
    colors = [FAMILY_PALETTE[FAMILY_MAP[m]] for m in MODEL_ORDER]
    axes[0].barh(MODEL_ORDER[::-1], counts.values[::-1], color=colors[::-1], edgecolor="white")
    axes[0].set_title("18 个候选大模型训练样本分布（按厂商家族分组）", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("样本数量 (Passages)")
    axes[0].set_xlim(0, 175)
    for idx, (m, v) in enumerate(zip(MODEL_ORDER[::-1], counts.values[::-1])):
        axes[0].text(v + 2, idx, str(v), va="center", fontsize=8.5)
    # Legend for families
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, label=f) for f, c in FAMILY_PALETTE.items()]
    axes[0].legend(handles=handles, title="模型家族", loc="lower right", fontsize=8.5)

    # Right panel: word length distribution histogram + KDE
    sns.histplot(train["n_words"], bins=35, kde=True, color="#2563eb", ax=axes[1], alpha=0.65)
    axes[1].axvline(train["n_words"].mean(), color="#dc2626", linestyle="--", lw=1.8,
                    label=f"均值 = {train['n_words'].mean():.1f} 词")
    axes[1].axvline(train["n_words"].median(), color="#059669", linestyle=":", lw=1.8,
                    label=f"中位数 = {train['n_words'].median():.1f} 词")
    axes[1].set_title("训练集文本词数分布（40–250 词短段落）", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("单段落词数 (Word Count)")
    axes[1].set_ylabel("样本频数")
    axes[1].legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig01_class_and_length_overview.png"), bbox_inches="tight")
    plt.close()

    # ---- Figure 2: Raw Length vs Prompt-Centered Length Residual ----
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    order_by_resid = train.groupby("model")["words_vs_prompt"].mean().reindex(MODEL_ORDER).index.tolist()
    pal = {m: FAMILY_PALETTE[FAMILY_MAP[m]] for m in MODEL_ORDER}

    sns.boxplot(data=train, y="model", x="n_words", order=MODEL_ORDER, palette=pal,
                ax=axes[0], fliersize=2, linewidth=0.9)
    axes[0].axvline(train["n_words"].mean(), color="black", linestyle="--", alpha=0.5)
    axes[0].set_title("各模型原始文本词数分布", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("词数 (Word Count)")
    axes[0].set_ylabel("目标大模型")

    resid_mean = train.groupby("model")["words_vs_prompt"].agg(["mean", "sem"]).reindex(MODEL_ORDER)
    y_pos = np.arange(len(MODEL_ORDER))
    bar_colors = [FAMILY_PALETTE[FAMILY_MAP[m]] for m in MODEL_ORDER]
    axes[1].barh(y_pos, resid_mean["mean"].values, xerr=1.96 * resid_mean["sem"].values,
                 color=bar_colors, alpha=0.88, capsize=3, edgecolor="white")
    axes[1].axvline(0, color="black", linewidth=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(MODEL_ORDER)
    axes[1].set_title("同 Prompt 控制下的词数残差（均值 ± 95% CI）", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("相对同题平均词数的偏差 (Words vs Prompt Mean)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig02_length_prompt_centered.png"), bbox_inches="tight")
    plt.close()

    # ---- Figure 3: Typographic & Unicode Fingerprint Heatmap (Z-scores) ----
    hm_cols = [
        "em_dash_spaced", "em_dash_tight", "en_dash", "hyphen_word",
        "curly_dquote", "straight_dquote", "curly_apos", "straight_apos",
        "semicolon", "colon", "parens", "comma", "non_ascii", "avg_sent_len", "ttr"
    ]
    hm_labels = [
        "空格长破折号( — )", "紧凑长破折号(—)", "短破折号(–)", "词内连字符(-)",
        "弯双引号(“”)", "直双引号(\")", "弯撇号(’)", "直撇号(')",
        "分号(;)", "冒号(:)", "括号(())", "逗号(,)", "非ASCII字符", "平均句长", "词汇丰富度TTR"
    ]
    grp = train.groupby("model")[hm_cols].mean().reindex(MODEL_ORDER)
    z_df = (grp - grp.mean(axis=0)) / grp.std(axis=0).replace(0, 1.0)
    z_df.columns = hm_labels

    fig, ax = plt.subplots(figsize=(14.5, 7.2))
    sns.heatmap(z_df, cmap="RdBu_r", center=0, vmin=-2.5, vmax=2.5, annot=True, fmt=".1f",
                annot_kws={"size": 7.5}, linewidths=0.4, ax=ax, cbar_kws={"label": "跨模型标准化 Z-Score"})
    ax.set_title("18 个大模型的排版、标点与句法法证指纹热力图（Z-Score 标准化）", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("目标大模型（按厂商家族分组）")
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig03_typographic_fingerprints_heatmap.png"), bbox_inches="tight")
    plt.close()

    # ---- Figure 4: Key Typographic Binary Separators + Discourse Markers ----
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    # Left: Curly vs Straight Apostrophe & Em-dash spacing rate (%)
    sep_df = pd.DataFrame({
        "含弯撇号/引号比例(%)": train.groupby("model").apply(lambda g: 100 * ((g["curly_apos"] + g["curly_dquote"]) > 0).mean()).reindex(MODEL_ORDER),
        "含紧凑破折号比例(%)": train.groupby("model").apply(lambda g: 100 * (g["em_dash_tight"] > 0).mean()).reindex(MODEL_ORDER),
        "含空格破折号比例(%)": train.groupby("model").apply(lambda g: 100 * (g["em_dash_spaced"] > 0).mean()).reindex(MODEL_ORDER),
    })
    sep_df.plot(kind="barh", ax=axes[0], width=0.78, color=["#7c3aed", "#d97757", "#10a37f"])
    axes[0].invert_yaxis()
    axes[0].set_title("核心排版不变量触发率对比（各模型样本占比 %）", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("触发该排版特征的段落占比 (%)")
    axes[0].set_xlim(0, 108)
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Right: Top discriminative discourse markers heatmap by family
    top_kw = ["kw_we", "kw_rather", "kw_yet", "kw_however", "kw_notably", "kw_crucially",
              "kw_essentially", "kw_ultimately", "kw_indeed", "kw_thus", "kw_because", "kw_while"]
    fam_kw = train.groupby("family")[top_kw].mean()
    fam_kw_z = (fam_kw - fam_kw.mean(axis=0)) / fam_kw.std(axis=0).replace(0, 1.0)
    fam_kw_z.columns = [c.replace("kw_", "") for c in top_kw]
    sns.heatmap(fam_kw_z, cmap="YlGnBu", annot=True, fmt=".2f", linewidths=0.5, ax=axes[1],
                cbar_kws={"label": "家族间偏好 Z-Score"})
    axes[1].set_title("六大厂商家族的话语标志词偏好（每千词频次 Z-Score）", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("模型厂商家族")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig04_typography_and_discourse_signatures.png"), bbox_inches="tight")
    plt.close()

    # ---- Figure 5: Competition Public Leaderboard Distribution ----
    lb_path = os.path.join(META_DIR, "public_leaderboard.csv")
    if os.path.exists(lb_path):
        lb = pd.read_csv(lb_path).sort_values("Score", ascending=False).reset_index(drop=True)
        n_teams = len(lb)
        cut10 = lb.Score.iloc[int(n_teams * 0.10) - 1]
        cut20 = lb.Score.iloc[int(n_teams * 0.20) - 1]
        cut30 = lb.Score.iloc[int(n_teams * 0.30) - 1]
        cut01 = lb.Score.iloc[int(n_teams * 0.01) - 1]

        fig, ax = plt.subplots(figsize=(11, 4.8))
        valid_scores = lb["Score"][lb["Score"] >= 0.20]
        sns.histplot(valid_scores, bins=70, color="#3b82f6", alpha=0.65, ax=ax)
        ax.axvline(cut30, color="#64748b", linestyle="--", lw=1.6, label=f"Top 30% = {cut30:.3f} (85–90分线)")
        ax.axvline(cut20, color="#f59e0b", linestyle="--", lw=1.8, label=f"Top 20% = {cut20:.3f} (90–95分线)")
        ax.axvline(cut10, color="#ef4444", linestyle="-", lw=2.2, label=f"Top 10% = {cut10:.3f} (95–100分满分线)")
        ax.axvline(cut01, color="#10b981", linestyle="-.", lw=2.0, label=f"Top 1% = {cut01:.3f} (金牌/冲刺线)")
        ax.set_title(f"Name That LLM 线上排行榜得分分布（共 {n_teams:,} 支队伍，2026-12-07）", fontsize=12.5, fontweight="bold")
        ax.set_xlabel("Public LB Balanced Accuracy")
        ax.set_ylabel("队伍数量")
        ax.legend(loc="upper left", fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "fig05_leaderboard_landscape.png"), bbox_inches="tight")
        plt.close()

    # Save rich JSON summary for report & PPT
    summary = {
        "n_train": int(len(train)),
        "n_test_sample": int(len(test)),
        "n_classes": int(train["model"].nunique()),
        "n_prompts": n_prompts,
        "incomplete_prompts": {str(k_): int(v_) for k_, v_ in incomplete_prompts.items()},
        "missing_values": missing,
        "duplicate_ids": dup_ids,
        "duplicate_texts": dup_texts,
        "word_count_stats": {
            "min": int(train["n_words"].min()),
            "p25": float(train["n_words"].quantile(0.25)),
            "median": float(train["n_words"].median()),
            "mean": float(train["n_words"].mean()),
            "p75": float(train["n_words"].quantile(0.75)),
            "max": int(train["n_words"].max()),
        },
        "char_count_stats": {
            "min": int(train["n_chars"].min()),
            "median": float(train["n_chars"].median()),
            "mean": float(train["n_chars"].mean()),
            "max": int(train["n_chars"].max()),
        },
        "model_word_means": train.groupby("model")["n_words"].mean().reindex(MODEL_ORDER).round(2).to_dict(),
        "model_prompt_resid": train.groupby("model")["words_vs_prompt"].mean().reindex(MODEL_ORDER).round(2).to_dict(),
        "typographic_triggers_pct": sep_df.round(1).to_dict(),
    }
    with open(os.path.join(OOF_DIR, "eda_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("EDA COMPLETED SUCCESSFULLY!")
    print(f"Train shape: {train.shape}, Prompts: {n_prompts}, Missing: {missing}, Dup texts: {dup_texts}")
    print("\n--- Typographic Trigger Rates (%) ---")
    print(sep_df.round(1).to_string())
    print("\n--- Prompt-Centered Word Length Residual ---")
    for m in MODEL_ORDER:
        print(f"  {m:24s} ({FAMILY_MAP[m]:11s}): mean={summary['model_word_means'][m]:6.1f}, resid={summary['model_prompt_resid'][m]:+6.1f}")

if __name__ == "__main__":
    main()
