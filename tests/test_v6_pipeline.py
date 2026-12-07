"""Tests for v6 dataset builders, GRPO reward functions, and Kaggle notebooks."""

from __future__ import annotations

import ast
import json
import random
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_identity_sft  # noqa: E402
import build_v6_dataset  # noqa: E402
from cement_llm_trainer.sft_generator import SYSTEM_PROMPT as V5_SYSTEM_PROMPT  # noqa: E402


def _load_grpo_reward_namespace() -> dict[str, Any]:
    """Execute only the pure-Python reward definitions from Stage 2 GRPO notebook."""
    nb_path = ROOT / "notebooks" / "train_kaggle_v6_grpo_gguf.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell = next(c for c in nb["cells"] if c["id"] == "v6-stage2-grpo")
    src = "".join(cell["source"])
    # Stop right before the GPU/TRL training imports
    reward_src = src.split("\nimport gc, inspect, shutil", 1)[0]
    ns: dict[str, Any] = {}
    exec(compile(reward_src, str(nb_path), "exec"), ns)
    return ns


def test_identity_records_clean_and_balanced():
    records = build_identity_sft.build_records()
    assert len(records) == 22
    with_sys = [r for r in records if r["messages"][0]["role"] == "system"]
    no_sys = [r for r in records if r["messages"][0]["role"] == "user"]
    assert len(with_sys) == len(no_sys) == 11
    for r in records:
        ans = r["messages"][-1]["content"]
        assert "physics.py" not in ans
        assert "cement_router.py" not in ans


def test_maybe_drop_system_preserves_special_system_prompts():
    rng = random.Random(0)
    json_rec = {
        "id": "tool_1",
        "messages": [
            {"role": "system", "content": "Extract the oxide percentages from the user's request as JSON..."},
            {"role": "user", "content": "CaO 65%"},
            {"role": "assistant", "content": '{"CaO": 65.0}'},
        ],
    }
    rag_rec = {
        "id": "rag_1",
        "messages": [
            {"role": "system", "content": "You are a senior cement plant chemist. Answer strictly from context."},
            {"role": "user", "content": "Excerpts..."},
            {"role": "assistant", "content": "Not found in sources."},
        ],
    }
    default_rec = {
        "id": "default_1",
        "messages": [
            {"role": "system", "content": V5_SYSTEM_PROMPT},
            {"role": "user", "content": "What is LSF?"},
            {"role": "assistant", "content": "Lime Saturation Factor."},
        ],
    }

    # Even with drop_prob=1.0, special prompts must NEVER be stripped
    assert build_v6_dataset._maybe_drop_system(json_rec, rng, 1.0)["messages"][0]["role"] == "system"
    assert build_v6_dataset._maybe_drop_system(rag_rec, rng, 1.0)["messages"][0]["role"] == "system"
    # Default V5_SYSTEM_PROMPT is stripped when drop_prob=1.0
    assert build_v6_dataset._maybe_drop_system(default_rec, rng, 1.0)["messages"][0]["role"] == "user"


def test_math_cot_decouples_four_vs_eight_oxide_and_system_prompt():
    sft_rows, _ = build_v6_dataset.build_math_cot_examples(40, seed=42, prefix="test_train")
    _, grpo_rows = build_v6_dataset.build_math_cot_examples(40, seed=244, prefix="unseen")

    c4s = sum(1 for r in sft_rows if r["messages"][0]["role"] == "system" and "MgO" not in r["messages"][1]["content"])
    c4n = sum(1 for r in sft_rows if r["messages"][0]["role"] == "user" and "MgO" not in r["messages"][0]["content"])
    c8s = sum(1 for r in sft_rows if r["messages"][0]["role"] == "system" and "MgO" in r["messages"][1]["content"])
    c8n = sum(1 for r in sft_rows if r["messages"][0]["role"] == "user" and "MgO" in r["messages"][0]["content"])
    assert (c4s, c4n, c8s, c8n) == (10, 10, 10, 10)

    # Independent GRPO seed has zero prompt overlap with SFT
    sft_prompts = {next(m["content"] for m in r["messages"] if m["role"] == "user") for r in sft_rows}
    grpo_prompts = {r["prompt"][0]["content"] for r in grpo_rows}
    assert not (sft_prompts & grpo_prompts)

    # 4-oxide rows have liquid_content=None; 8-oxide rows have numeric liquid_content
    for r in grpo_rows:
        has_mgo = "MgO" in r["prompt"][0]["content"]
        if has_mgo:
            assert isinstance(r["ground_truth"]["liquid_content"], float)
        else:
            assert r["ground_truth"]["liquid_content"] is None


def test_grpo_rewards_accurate_with_and_without_summary():
    ns = _load_grpo_reward_namespace()
    extract = ns["_extract_metric"]
    acc_reward = ns["accuracy_reward"]
    unit_reward = ns["unit_and_phase_reward"]

    sft_rows, _ = build_v6_dataset.build_math_cot_examples(20, seed=42, prefix="reward_test")
    for r in sft_rows:
        ans = r["messages"][-1]["content"]
        gt = r["ground_truth"]
        expected_metrics = 8 if gt["liquid_content"] is not None else 7

        # Full answer WITH Summary gets full score
        assert acc_reward([""], [ans], [gt])[0] == pytest.approx(float(expected_metrics))
        assert unit_reward([""], [ans])[0] == pytest.approx(0.75)

        # Answer WITHOUT Summary (e.g., model skips Summary) must still extract all metrics cleanly
        ans_no_sum = ans.rsplit("**Summary:**", 1)[0]
        assert acc_reward([""], [ans_no_sum], [gt])[0] == pytest.approx(float(expected_metrics))

    # Missing metrics must be penalized (no reward-hacking by emitting bare phase names)
    gt4 = sft_rows[0]["ground_truth"]
    hack_comp = "C3S C2S C3A C4AF"
    assert acc_reward([""], [hack_comp], [gt4])[0] == pytest.approx(-3.5)

    # English "I am 95% confident" must NOT match AM or trigger SM/AM % penalty
    prose = "AM = 1.667. I am 95% confident in this result."
    assert extract(prose, "AM") == pytest.approx(1.667)
    assert unit_reward([""], [prose])[0] == pytest.approx(0.0)

    # Actual SM/AM % error and C2AS hallucination must be penalized
    bad = "SM = 2.625%, AM = 1.667%, phases C3S, C2S, C3A, C4AF, C2AS"
    assert unit_reward([""], [bad])[0] == pytest.approx(-2.0)


@pytest.mark.parametrize(
    "nb_name",
    [
        "train_kaggle_v6_qwen3_8b.ipynb",
        "train_kaggle_v6_qwen25_7b.ipynb",
        "train_kaggle_v6_grpo_gguf.ipynb",
    ],
)
def test_v6_notebooks_valid_json_syntax_and_kaggle_guards(nb_name: str):
    nb_path = ROOT / "notebooks" / nb_name
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    all_code = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        raw = "".join(cell["source"])
        # Strip IPython magics (! and %) for AST syntax verification
        py_lines = [line for line in raw.splitlines() if not line.lstrip().startswith(("!", "%"))]
        ast.parse("\n".join(py_lines), filename=f"{nb_name}:{cell['id']}")
        all_code.append(raw)

    joined = "\n".join(all_code)
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"' in joined
    assert "PARAMETER stop" in joined
    assert "TEMPLATE" in joined
    assert "save_total_limit=1" in joined


def test_v6_colab_notebook_valid_json_syntax_and_guards():
    nb_path = ROOT / "notebooks" / "train_colab_v6_qwen25_7b.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    all_code = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        raw = "".join(cell["source"])
        py_lines = [line for line in raw.splitlines() if not line.lstrip().startswith(("!", "%"))]
        ast.parse("\n".join(py_lines), filename=f"train_colab_v6_qwen25_7b.ipynb:{cell['id']}")
        all_code.append(raw)

    joined = "\n".join(all_code)
    assert "unsloth/Qwen2.5-7B-Instruct-bnb-4bit" in joined
    assert "PatchFastRL" in joined
    assert "PARAMETER stop" in joined
    assert "TEMPLATE" in joined
    assert "save_total_limit=1" in joined
