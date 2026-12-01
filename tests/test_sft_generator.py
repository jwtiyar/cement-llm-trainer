"""Unit tests for deterministic SFT and held-out eval benchmark generation."""

from __future__ import annotations

import json
import re
from pathlib import Path

from cement_llm_trainer.sft_generator import generate_sft_and_eval_datasets


def test_sft_and_eval_generation_determinism_and_disjointness(tmp_path: Path):
    counts = {
        "clinker_chemistry_calc": 20,
        "rawmix_solve": 16,
        "rawmix_recipe_eval": 12,
        "lab_qc_single_sample": 20,
        "lab_qc_series_audit": 12,
        "domain_concepts_and_standards": 20,
        "conversational_and_general": 20,
    }
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    sum_a = generate_sft_and_eval_datasets(output_dir=dir_a, kb_dir=None, seed=42, eval_seed=9999, counts=counts)
    sum_b = generate_sft_and_eval_datasets(output_dir=dir_b, kb_dir=None, seed=42, eval_seed=9999, counts=counts)

    assert sum_a["train_count"] == sum_b["train_count"]
    assert sum_a["val_count"] == sum_b["val_count"]
    assert sum_a["eval_count"] == 60

    # Strict byte-level determinism for fixed seeds
    assert (dir_a / "sft_train.jsonl").read_text(encoding="utf-8") == (dir_b / "sft_train.jsonl").read_text(encoding="utf-8")
    assert (dir_a / "eval_benchmark.jsonl").read_text(encoding="utf-8") == (dir_b / "eval_benchmark.jsonl").read_text(encoding="utf-8")

    train_rows = [json.loads(l) for l in (dir_a / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()]
    val_rows = [json.loads(l) for l in (dir_a / "sft_val.jsonl").read_text(encoding="utf-8").splitlines()]
    eval_rows = [json.loads(l) for l in (dir_a / "eval_benchmark.jsonl").read_text(encoding="utf-8").splitlines()]

    # Every category present in both train and val, and zero web-scrape artifacts
    for cat in counts:
        assert any(r["category"] == cat for r in train_rows)
        assert any(r["category"] == cat for r in val_rows)

    for row in train_rows + val_rows:
        combined = " ".join(m["content"] for m in row["messages"]).lower()
        assert "back to top" not in combined
        assert "answer updated" not in combined

    # Zero prompt overlap across train, val, and eval
    train_p = {r["messages"][1]["content"] for r in train_rows}
    val_p = {r["messages"][1]["content"] for r in val_rows}
    eval_p = {r["messages"][1]["content"] for r in eval_rows}
    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(eval_p)
    assert val_p.isdisjoint(eval_p)

    # Verify ChatML roles and math consistency in eval ground truth
    for row in eval_rows:
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
        gt = row["ground_truth"]
        ans = row["messages"][2]["content"]
        if row["category"] == "clinker_chemistry_calc":
            m_lsf = re.search(r"\*\*LSF\*\*:\s*([0-9.]+)%", ans)
            assert m_lsf and abs(float(m_lsf.group(1)) - gt["LSF"]) < 0.02
        elif row["category"] in ("lab_qc_single_sample", "lab_qc_series_audit"):
            expected_word = "FLAGGED" if gt["is_anomalous"] else "PASS"
            assert expected_word in ans


def test_v3_kb_sft_merge(tmp_path: Path):
    kb_sft = tmp_path / "kb_sft.jsonl"
    kb_rows = [
        {
            "id": f"kb_0_{i}",
            "category": "kb_qa_and_diagnosis",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": f"What causes kiln sulfur ring {i}?"},
                {"role": "assistant", "content": f"Volatile sulfur-alkali cycles {i}."},
            ],
        }
        for i in range(10)
    ]
    kb_sft.write_text("\n".join(json.dumps(r) for r in kb_rows) + "\n", encoding="utf-8")

    out = generate_sft_and_eval_datasets(
        output_dir=tmp_path / "v3",
        kb_dir=None,
        kb_sft_path=kb_sft,
        train_filename="sft_v3_train.jsonl",
        val_filename="sft_v3_val.jsonl",
        counts={"clinker_chemistry_calc": 10, "rawmix_solve": 10, "rawmix_recipe_eval": 10, "lab_qc_single_sample": 10, "lab_qc_series_audit": 10, "domain_concepts_and_standards": 10, "conversational_and_general": 10},
    )
    assert out["categories"]["kb_qa_and_diagnosis"]["train"] == 9
    assert out["categories"]["kb_qa_and_diagnosis"]["val"] == 1
    assert (tmp_path / "v3" / "sft_v3_train.jsonl").exists()
