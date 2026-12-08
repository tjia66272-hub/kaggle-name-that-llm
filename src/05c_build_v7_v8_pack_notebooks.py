import ast
import copy
import json
import os

SRC_NB = r"D:\kaggle_name_that_llm\references\nb_0730_v1\0-730-qwen3-8-27b-pb115-54-feature-glm-vote.ipynb"
SRC_META = r"D:\kaggle_name_that_llm\references\nb_0730_v1\kernel-metadata.json"

base_nb = json.load(open(SRC_NB, encoding="utf-8"))
base_meta = json.load(open(SRC_META, encoding="utf-8"))


def build_variant(out_dir, slug, title, curly_free=False):
    os.makedirs(out_dir, exist_ok=True)
    nb = copy.deepcopy(base_nb)

    # 1. Clear stale outputs
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    # 2. Header markdown
    if not curly_free:
        nb["cells"][0]["source"] = [
            "# Name That LLM — V7 SOTA (`#1 0.730 Base` + `V1_PACK=True` 0-Corruption +42% Speedup)\n",
            "\n",
            "Built on the proven `#1 scoreDescending` `0.730` architecture (`lightningv08`: Qwen3.8-27B + PB115 + 54-Feature Conditional GLM Vote, `--sinkhorn 0.30`, clean `jinghengwu/*` segments), upgraded with:\n",
            "- **`V1_PACK = True` (`--pack`)**: Eliminates the Dual-T4 `llama.cpp b12247` GPU→GPU stream overwrite bug (`0 rows differ` on 2×T4, specifically recovering `-0.010` to `-0.012` on the 54-feature GLM vote head!) while running **~42% faster** (`~1,280` vs `~900 rows/s`) to achieve full 40% GLM coverage without shrinking.\n",
        ]
    else:
        nb["cells"][0]["source"] = [
            "# Name That LLM — V8 SOTA (`#1 0.730 Base` + `V1_PACK=True` + Forensic Curly-Free GLM Queue)\n",
            "\n",
            "Combines V7 (`#1 0.730` base + `--pack` 0-corruption +42% throughput speedup) with our Chapter-1 Forensic EDA invariant:\n",
            "- **Curly-Free GLM Queue**: Forensic EDA proved `0.0%` of `glm-5.3` and `glm-5.3-flash` passages contain curly quotes/apostrophes (`‘’“”`). Deprioritizing curly-quote passages (`mass = -1.0`) prevents Stage 2 from wasting GPU likelihood budget on impossible candidates, concentrating 100% of the `--pack` 40% coverage budget on genuinely ambiguous non-curly GLM candidates.\n",
        ]

    # 3. Surgical Upgrade #1: Enable V1_PACK = True in Cell 27 (keep V1_SEQ_BATCH = 8)
    c27 = "".join(nb["cells"][27]["source"])
    target_line = "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False"
    assert target_line in c27, "Expected V1_PACK line not found in Cell 27"
    c27_new = c27.replace(
        target_line,
        "# Topic #765688 optimal fix: --pack gives 0 corrupted rows AND +42% throughput (~1280 vs ~900 rows/s)\n"
        "    V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = True, 1, 8, False",
    )
    nb["cells"][27]["source"] = [ln + "\n" for ln in c27_new.splitlines()]

    # 4. Surgical Upgrade #2 (V8 only): Curly-Free GLM Queue in Cell 28 (prefix_variant_stage.py)
    c28 = "".join(nb["cells"][28]["source"])
    if curly_free:
        anchor = "    mass = np.exp(zl[:, [labels.index(c) for c in sel_cls]]).sum(1)\n    order = np.argsort(-mass, kind='stable')"
        assert anchor in c28, "Expected mass/order anchor not found in Cell 28"
        replacement = (
            "    mass = np.exp(zl[:, [labels.index(c) for c in sel_cls]]).sum(1)\n"
            "    # Forensic EDA Invariant (Curly-Free GLM Queue): 0.0% of GLM-5.3/Flash contain curly quotes\n"
            "    _has_curly = frame['text'].fillna('').astype(str).apply(lambda s: any(ch in s for ch in ('\\u2018', '\\u2019', '\\u201c', '\\u201d'))).to_numpy()\n"
            "    mass = np.where(_has_curly, -1.0, mass)\n"
            "    order = np.argsort(-mass, kind='stable')"
        )
        c28 = c28.replace(anchor, replacement)
        nb["cells"][28]["source"] = [ln + "\n" for ln in c28.splitlines()]

    # Verify AST syntax of prefix_variant_stage.py (Cell 28) & Cell 27
    stage_code = "\n".join("".join(nb["cells"][28]["source"]).splitlines()[1:])
    ast.parse(stage_code)
    ast.parse("".join(nb["cells"][27]["source"]))

    nb_filename = f"{slug}.ipynb"
    out_nb_path = os.path.join(out_dir, nb_filename)
    with open(out_nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)

    meta = {
        "id": f"jiat220/{slug}",
        "title": title,
        "code_file": nb_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "false",
        "competition_sources": ["name-that-llm"],
        "dataset_sources": [d for d in base_meta.get("dataset_sources", []) if d],
        "kernel_sources": [k for k in base_meta.get("kernel_sources", []) if k],
        "model_sources": [m for m in base_meta.get("model_sources", []) if m],
    }
    with open(os.path.join(out_dir, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(
        f"[OK] Built {slug}: AST verified, V1_PACK=True, curly_free={curly_free}, "
        f"sources={len(meta['dataset_sources'])}+{len(meta['kernel_sources'])}+{len(meta['model_sources'])}"
    )


build_variant(
    r"D:\kaggle_name_that_llm\notebooks\v7_pack_glmvote",
    "ntl-v7-pack-glmvote",
    "NTL V7 Pack GLMVote",
    curly_free=False,
)
build_variant(
    r"D:\kaggle_name_that_llm\notebooks\v8_pack_curlyfree_glmvote",
    "ntl-v8-pack-curlyfree-glmvote",
    "NTL V8 Pack CurlyFree GLMVote",
    curly_free=True,
)
