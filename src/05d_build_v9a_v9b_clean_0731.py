"""
Build V9a & V9b clean 0.731+ Kaggle GPU notebooks directly on D drive from audited
zero-regression bases (k3rn3l 0.731 control & frogness 0.731+ bagged/tanh4/qmask5).

Root-cause fixes verified vs V5/V7 (0.723):
  1. Strictly V1_PACK = False, V1_SEQ_BATCH = 8 -> keeps run_pipeline.py `can_shrink = True`
     (avoiding BudgetExceeded exit code 3 -> silent `fallback_s10` = 0.723).
  2. Strictly NO `family_update.py` (which regressed lightningv08 V25/V26/V34 to 0.723-0.725).
  3. All 47 sources intact (1 comp + 27 datasets incl. jinghengwu GLM 6+19 segs + 10 kernels + 9 models).
  4. For V9b, intentionally keeps frogness's pure queue order (NOT injecting curly-free queue
     reordering, which frogness's Native OOF ablation showed loses -0.0004 by shifting the
     30-40% tanh(/4) tail-ramp boundary, while Stage-3 curly invariants remain fully active).
"""

import ast
import copy
import json
import os
from pathlib import Path

STEPS_DIR = Path(
    os.environ.get(
        "NTL_STEPS_DIR",
        r"C:\Users\220\.gemini\antigravity\brain\7d0622be-91cc-4533-b3ba-a91027caf3d2\.system_generated\steps",
    )
)
OUT_ROOT = Path(r"D:\kaggle_name_that_llm\notebooks")

V9A_DIR = OUT_ROOT / "v9a_clean_0731_quotemask"
V9B_DIR = OUT_ROOT / "v9b_bagged_tanh4_qmask5"

V9A_CELL0 = """# Name That LLM — V9a Clean 0.731 Control (`V1_PACK=False`, `seq-batch=8`, Train-Audited Quote Masks)

**Purpose:** Clean, zero-regression `0.731` control run built directly on `k3rn3l/ntl-0731-quote-mask-queue-ramp-fork` (`mathleteutd` V8 `0.730` + `jinghengwu` active GLM 6+19 segments + train-audited `quote_masks.py`).

### Root-Cause Fixes vs V5 / V7 (`0.723`)
1. **`V1_PACK = False, V1_SEQ_BATCH = 8` (`can_shrink = True`):** Preserves `run_pipeline.py:353` shrink fallback instead of triggering `BudgetExceeded` (exit code `3` -> silent `fallback_s10` Stage-1-only `0.723`).
2. **Zero `family_update.py`:** Removes blind mutual-neighbor collision (`lightningv08` V34 regression to `0.723–0.725`).
3. **Commit-time Guardrails:** Verifies all 47 Kaggle sources, 6+19 GLM segments, PB-115 spec, and `quote_masks.py` zero-violation train audit (`2,699` rows) before submission.
"""

V9B_CELL0 = """# Name That LLM — V9b Upgraded 0.731+ (`Bagged PB-115` + `tanh(/4)` Damping + `Residual 0.18` + 5-Ban Quote Masks)

**Purpose:** Controlled A/B upgrade over V9a built cleanly on `frogness/ntl-731-upgrade-fork` with all 4 CV-verified improvements and strict `V1_PACK = False, V1_SEQ_BATCH = 8` (`can_shrink = True`).

### Four Surgical Upgrades vs V9a
1. **Bagged PB-115 Stage-2 Head (`prefix_variant_stage.py`):** Multi-C LR bag (`0.25*C=0.015 + 0.50*C=0.025 + 0.25*C=0.050`) + 5-seed LightGBM (`42..4042`) reducing 3-class and 18-class GroupKFold log-loss.
2. **`tanh(/4)` Tail-Ramp Disagreement Damping (`30–40%` cover):** Tapers the `+0.10` tail ramp when 18-class PB-115 and 3-way marginal GLM log-odds disagree on GLM-vs-other sign.
3. **Tuned Within-Family Residual (`pngy_residual.py`, `strength=0.18`):** Upgrades 52-feature stylometric mass-preserving residual from `0.10` to `0.18`.
4. **Expanded Train-Audited 5-Ban `straight_dq` (`quote_masks.py`):** Adds zero-violation bans for `gemini-3.7-flash` and `qwen3.8-max` on ASCII `"`, runtime-audited on all 2,699 `train.csv` rows.

> **Audit Note:** Curly-free GLM queue reordering is deliberately excluded here per `frogness`'s OOF ablation (`-0.0004` Native OOF due to shifting the `30–40%` tail-ramp boundary), while Stage-3 curly-quote hard invariants remain 100% active.
"""


def load_step_payload(step_num: int):
    raw = (STEPS_DIR / str(step_num) / "output.txt").read_text(encoding="utf-8")
    obj = json.loads(raw)
    meta = obj["metadata"]
    nb = json.loads(obj["blob"]["source"])
    return meta, nb


def clear_outputs_and_verify(nb: dict, label: str, expected_checks: dict):
    found_pack_false = False
    found_family_update = False
    code_cells_checked = 0
    writefiles_checked = 0

    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            src = (
                "".join(cell.get("source", []))
                if isinstance(cell.get("source"), list)
                else str(cell.get("source", ""))
            )
            if "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False" in src:
                found_pack_false = True
            if "family_update" in src:
                found_family_update = True

            lines = src.splitlines()
            if lines and lines[0].startswith("%%writefile"):
                body = "\n".join(lines[1:])
                ast.parse(body, filename=f"{label}:cell_{idx}({lines[0]})")
                writefiles_checked += 1
            elif not any(l.lstrip().startswith(("!", "%")) for l in lines):
                ast.parse(src, filename=f"{label}:cell_{idx}")
                code_cells_checked += 1

    assert found_pack_false, f"{label}: missing exact V1_PACK=False, V1_SEQ_BATCH=8 line!"
    assert not found_family_update, f"{label}: unexpected family_update reference found!"

    full_text = "\n".join(
        "".join(c.get("source", [])) if isinstance(c.get("source"), list) else str(c.get("source", ""))
        for c in nb["cells"]
    )
    for snippet, should_exist in expected_checks.items():
        present = snippet in full_text
        assert present == should_exist, (
            f"{label}: check failed for {snippet!r} (expected={should_exist}, got={present})"
        )

    print(
        f"[{label}] AST verified OK: {code_cells_checked} inline code cells + "
        f"{writefiles_checked} %%writefile modules | V1_PACK=False/seq8=OK | family_update=ABSENT"
    )


def build_metadata(src_meta: dict, slug: str, title: str, code_file: str) -> dict:
    ds = [x for x in src_meta["dataset_data_sources"] if x and x.strip()]
    ks = [x for x in src_meta["kernel_data_sources"] if x and x.strip()]
    ms = [x for x in src_meta["model_data_sources"] if x and x.strip()]
    cs = [x for x in src_meta["competition_data_sources"] if x and x.strip()]

    assert len(cs) == 1 and cs[0] == "name-that-llm", f"Bad competition sources: {cs}"
    assert len(ds) == 27, f"Expected 27 datasets, got {len(ds)}"
    assert len(ks) == 10, f"Expected 10 kernels, got {len(ks)}"
    assert len(ms) == 9, f"Expected 9 models, got {len(ms)}"
    assert len(ds) + len(ks) + len(ms) == 46 <= 50
    for req in (
        "jinghengwu/ntl-flash-iq3xxs-segs",
        "jinghengwu/ntl-glm53-iq3xxs-segs-a",
        "jinghengwu/ntl-glm53-iq3xxs-segs-b",
        "lumibee/ntl-prefixb-full-115",
    ):
        assert req in ds, f"Missing required dataset {req}"

    return {
        "id": f"jiat220/{slug}",
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "false",
        "competition_sources": cs,
        "dataset_sources": ds,
        "kernel_sources": ks,
        "model_sources": ms,
    }


def write_bundle(out_dir: Path, slug: str, title: str, src_step: int, cell0_md: str, expected_checks: dict, proof_tag: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    src_meta, src_nb = load_step_payload(src_step)
    nb = copy.deepcopy(src_nb)

    assert nb["cells"][0]["cell_type"] == "markdown"
    nb["cells"][0]["source"] = [line + "\n" for line in cell0_md.splitlines()]

    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            s = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
            if "variant-proof.json" in s:
                for old_tag in ("v50-quote-masks", "dec03-slot2-bagpb-tanh4-res18-qmask5"):
                    if old_tag in s:
                        s = s.replace(old_tag, proof_tag)
                cell["source"] = [line + "\n" for line in s.splitlines()]

    clear_outputs_and_verify(nb, slug, expected_checks)

    code_file = f"{slug}.ipynb"
    nb_path = out_dir / code_file
    meta_path = out_dir / "kernel-metadata.json"

    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = build_metadata(src_meta, slug, title, code_file)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    reloaded = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(reloaded["cells"]) == len(nb["cells"])
    print(
        f"[{slug}] Wrote {nb_path} ({nb_path.stat().st_size:,} bytes, {len(reloaded['cells'])} cells) "
        f"& {meta_path} (46 non-comp sources)"
    )


def main():
    write_bundle(
        out_dir=V9A_DIR,
        slug="ntl-v9a-clean-0731-quotemask",
        title="NTL V9a Clean 0731 QuoteMask",
        src_step=788,
        cell0_md=V9A_CELL0,
        expected_checks={
            "def refine(log_probability, evidence, families, strength=0.10):": True,
            "('straight_dq', ('gpt-5.6-luna', 'gpt-5.6-terra', 'gpt-6-astra')),": True,
            "weaker_margin = np.tanh": False,
        },
        proof_tag="jiat220-v9a-clean-0731-quotemask",
    )
    write_bundle(
        out_dir=V9B_DIR,
        slug="ntl-v9b-bagged-tanh4-qmask5",
        title="NTL V9b Bagged Tanh4 QMask5",
        src_step=771,
        cell0_md=V9B_CELL0,
        expected_checks={
            "def refine(log_probability, evidence, families, strength=0.18):": True,
            "('straight_dq', ('gpt-5.6-luna', 'gpt-5.6-terra', 'gpt-6-astra', 'gemini-3.7-flash', 'qwen3.8-max')),": True,
            "weaker_margin = np.tanh(np.minimum(np.abs(fine_odds), np.abs(coarse_odds)) / 4.0)": True,
            "for _c_lr, _w_lr in ((0.015, 0.25), (0.025, 0.50), (0.050, 0.25)):": True,
            "for sd in (42, 1042, 2042, 3042, 4042):": True,
        },
        proof_tag="jiat220-v9b-bagged-tanh4-qmask5",
    )
    print("ALL V9A & V9B BUILDS + AST + SOURCE CHECKS PASSED!")


if __name__ == "__main__":
    main()
