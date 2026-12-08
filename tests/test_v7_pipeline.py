"""Unit tests for the v7 multi-task SFT + GRPO dataset, rewards, and Kaggle notebooks."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_v7_dataset import (  # noqa: E402
    build_lab_qc_v7_examples,
    build_rag_grounded_v7_examples,
    build_rawmix_json_v7_examples,
)
from v7_grpo_rewards import (  # noqa: E402
    score_clinker_math,
    score_lab_qc_audit,
    score_rag_grounded,
    v7_multitask_reward,
)


def test_v7_clinker_math_reward_penalizes_bogue_slips():
    gt = {
        "LSF": 97.52,
        "SM": 2.625,
        "AM": 1.667,
        "C3S": 66.91,
        "C2S": 9.71,
        "C3A": 8.17,
        "C4AF": 9.13,
        "liquid_content": None,
    }
    good = (
        "C3S = 4.071*65 - 7.600*21 - 6.718*5 - 1.430*3 = 66.91%\n"
        "C2S = 2.867*21 - 0.7544*66.91 = 9.71%\n"
        "C3A = 2.650*5 - 1.692*3 = 8.17%\n"
        "C4AF = 3.043*3 = 9.13%\n"
        "**Summary:** LSF = 97.52%, SM = 2.625, AM = 1.667; "
        "C3S = 66.91%, C2S = 9.71%, C3A = 8.17%, C4AF = 9.13%."
    )
    bad_c3a_swap = (
        "C3A = 1.692*5 - 1.379*3 = 4.32%\n"
        "C2S = 2.867*21 = 60.21%\n"
        "**Summary:** LSF = 97.52%, SM = 2.625, AM = 1.667; "
        "C3S = 66.91%, C2S = 60.21%, C3A = 4.32%, C4AF = 9.13%."
    )
    assert score_clinker_math(good, gt) > 7.5
    assert score_clinker_math(bad_c3a_swap, gt) < score_clinker_math(good, gt) - 4.0


def test_v7_lab_qc_reward_heavily_penalizes_false_positives():
    gt_clean = {"verdict": "VALID", "expected_keywords": []}
    gt_anom = {"verdict": "ANOMALY", "expected_keywords": ["strength", "inversion"]}

    assert score_lab_qc_audit("**Verdict: VALID** — all checks pass.", gt_clean) == 2.5
    assert score_lab_qc_audit("**Verdict: ANOMALY** — possible drift.", gt_clean) == -3.0
    assert score_lab_qc_audit("**Verdict: ANOMALY** — strength inversion (2D > 28D).", gt_anom) == 2.75
    assert score_lab_qc_audit("**Verdict: VALID** — looks fine.", gt_anom) == -2.0


def test_v7_rag_grounded_reward_citations_and_abstention():
    gt_cite = {
        "is_abstention": False,
        "num_excerpts": 4,
        "expected_citations": [2],
        "must_contain": ["105", "gypsum", "hemihydrate"],
    }
    gt_abs = {
        "is_abstention": True,
        "num_excerpts": 4,
        "expected_citations": [],
        "must_contain": [],
    }

    assert score_rag_grounded("Gypsum dehydrates to hemihydrate around 105 C [2].", gt_cite) >= 3.0
    assert score_rag_grounded("Gypsum dehydrates around 105 C.", gt_cite) < 1.0
    assert score_rag_grounded("See excerpt [9].", gt_cite) < 0.0
    assert score_rag_grounded("The provided excerpts do not contain this information.", gt_abs) == 2.5
    assert score_rag_grounded("The kiln temperature is 1450 C [1].", gt_abs) == -2.5


def test_v7_multitask_reward_dispatch_and_think_penalty():
    rewards = v7_multitask_reward(
        prompts=[[], []],
        completions=["**Verdict: VALID**", "<think>hmm</think>**Verdict: VALID**"],
        task_type=["lab_qc_audit", "lab_qc_audit"],
        ground_truth=[{"verdict": "VALID"}, {"verdict": "VALID"}],
    )
    assert rewards[0] == 2.5
    assert rewards[1] == 1.0


def test_v7_dataset_generators():
    lab_sft, lab_grpo = build_lab_qc_v7_examples(10, seed=1, prefix="t_lab")
    assert len(lab_sft) == 10 and len(lab_grpo) == 10
    valid_cnt = sum(1 for r in lab_sft if r["ground_truth"]["verdict"] == "VALID")
    assert valid_cnt == 6

    raw_sft = build_rawmix_json_v7_examples(6, seed=2, prefix="t_raw")
    assert len(raw_sft) == 6
    for r in raw_sft:
        ans = r["messages"][-1]["content"]
        assert "\n" not in ans
        obj = json.loads(ans)
        assert {"cement_type", "targets", "hfo", "materials"} <= set(obj.keys())
        assert len(obj["materials"]) == 4

    fake_kb = [
        {
            "source": f"book_{i}.pdf",
            "messages": [
                {"role": "user", "content": f"What happens at stage {i}?"},
                {
                    "role": "assistant",
                    "content": f"At stage {i}, clinker calcination reaches {850 + i} C with rapid decarbonation of limestone.",
                },
            ],
        }
        for i in range(6)
    ]
    fake_chunks = [
        {"source": f"other_{i}.pdf", "text": "Unrelated cement mill grinding parameter text " * 10}
        for i in range(8)
    ]
    rag_sft, rag_grpo = build_rag_grounded_v7_examples(fake_kb, fake_chunks, 5, seed=3, prefix="t_rag")
    assert len(rag_sft) == 5 and len(rag_grpo) == 5
    assert any(r["ground_truth"]["is_abstention"] for r in rag_sft)
    assert any(not r["ground_truth"]["is_abstention"] for r in rag_sft)


def test_v7_kaggle_notebooks_valid_syntax():
    nb1_path = REPO_ROOT / "notebooks" / "train_kaggle_v7_qwen3_8b.ipynb"
    nb2_path = REPO_ROOT / "notebooks" / "train_kaggle_v7_grpo_gguf.ipynb"
    for path, expected_token in [
        (nb1_path, "sft_v7_train.jsonl"),
        (nb2_path, "v7_multitask_reward"),
    ]:
        nb = json.loads(path.read_text(encoding="utf-8"))
        full_src = []
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            code = "".join(cell["source"])
            full_src.append(code)
            cleaned = "\n".join(
                line for line in code.splitlines() if not line.lstrip().startswith(("!", "%"))
            )
            ast.parse(cleaned)
        joined = "\n".join(full_src)
        assert expected_token in joined
