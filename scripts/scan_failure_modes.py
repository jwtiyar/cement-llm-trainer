#!/usr/bin/env python3
"""Depth scan all 125 traces in error_discovery_data/all_traces.json for the 6 confirmed failure modes."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_code_checks import (
    check_astm_c150_c3a,
    check_en_197_1_clinker,
    check_free_lime_direction,
    check_no_negative_bogue_on_valid,
)

INVERSION_RE = re.compile(r"revers|inverted|decreas.*vs.*increas|lower.*vs.*higher|over-burned", re.I)
FABRICATED_NUM_RE = re.compile(r"wrong threshold|fabricat|wrong value|wrong equation|wrong method|invents?\s+specific", re.I)
MISSED_MECH_RE = re.compile(r"misses\s+|omits\s+|narrow\s+.*scope|invents?\s+unsupported", re.I)


def classify_trace(trace: dict[str, Any]) -> list[str]:
    """Return all failure modes detected on a trace."""
    modes: list[str] = []
    suite = trace.get("suite", "")
    cat = trace.get("category", "")
    q = str(trace.get("question", ""))
    resp = str(trace.get("response", ""))
    note = str(trace.get("auto_note", ""))
    phys = trace.get("physics_output")

    # 1. Inverted Physical / Process Direction
    if "free_lime" in cat or "burning zone temperature" in q.lower():
        if not check_free_lime_direction(resp)["pass"]:
            modes.append("Inverted Physical / Process Direction")
    elif INVERSION_RE.search(note):
        modes.append("Inverted Physical / Process Direction")

    # 2 & 5. Fabricated Standard / Threshold Numbers vs Multi-Column OCR Table Misread (RAG)
    if "astm_c150" in cat or "astm c150" in q.lower():
        if not check_astm_c150_c3a(resp)["pass"]:
            target = "Multi-Column OCR Table Misread (RAG)" if suite in ("rag", "router") else "Fabricated Standard / Threshold Numbers"
            modes.append(target)
    elif "en_197_1" in cat or "en 197-1" in q.lower():
        if not check_en_197_1_clinker(resp)["pass"]:
            target = "Multi-Column OCR Table Misread (RAG)" if suite in ("rag", "router") else "Fabricated Standard / Threshold Numbers"
            modes.append(target)
    elif FABRICATED_NUM_RE.search(note):
        modes.append("Fabricated Standard / Threshold Numbers")

    # 3. Invented Mechanisms & Missed Core Chemistry
    if MISSED_MECH_RE.search(note):
        modes.append("Invented Mechanisms & Missed Core Chemistry")
    elif suite == "kb_qa" and (trace.get("auto_score") is not None and float(trace["auto_score"]) <= 2.0) and not modes:
        modes.append("Invented Mechanisms & Missed Core Chemistry")

    # 4. Hallucinated Bogue Math & False Lab-QC Flagging
    if "qc_" in cat or "audit" in q.lower():
        if phys is None and re.search(r"negative[_\s]+bogue|\bc3s\s*[:=(]\s*-\d+", resp, re.I):
            modes.append("Hallucinated Bogue Math & False Lab-QC Flagging")
        elif phys is not None and not check_no_negative_bogue_on_valid(resp, phys)["pass"]:
            modes.append("Hallucinated Bogue Math & False Lab-QC Flagging")

    # 6. Partial Tool-Extraction Drift
    if suite == "tool_math" and isinstance(phys, dict):
        fp = int(phys.get("fields_passed", 0))
        ft = int(phys.get("fields_total", 0))
        if ft > 0 and fp < ft:
            modes.append("Partial Tool-Extraction Drift")

    return list(dict.fromkeys(modes))


def main() -> None:
    traces_path = REPO_ROOT / "error_discovery_data" / "all_traces.json"
    traces = json.loads(traces_path.read_text(encoding="utf-8"))

    by_mode: dict[str, int] = Counter()
    by_mode_model: dict[str, dict[str, int]] = defaultdict(Counter)
    examples: dict[str, list[str]] = defaultdict(list)

    for t in traces:
        for mode in classify_trace(t):
            by_mode[mode] += 1
            by_mode_model[mode][t["model"]] += 1
            if len(examples[mode]) < 5:
                examples[mode].append(t["id"])

    report = {
        "total_traces_scanned": len(traces),
        "counts_by_mode": dict(sorted(by_mode.items(), key=lambda kv: -kv[1])),
        "counts_by_mode_and_model": {m: dict(c) for m, c in by_mode_model.items()},
        "example_ids": dict(examples),
    }

    out_path = REPO_ROOT / "outputs" / "depth_scan_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Scanned {len(traces)} traces -> {out_path}")
    print("\n| Failure Mode | Total | By Model |")
    print("| :--- | :---: | :--- |")
    for mode, cnt in sorted(by_mode.items(), key=lambda kv: -kv[1]):
        m_str = ", ".join(f"{k}={v}" for k, v in sorted(by_mode_model[mode].items()))
        print(f"| {mode} | {cnt} | {m_str} |")


if __name__ == "__main__":
    main()
