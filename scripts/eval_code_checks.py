#!/usr/bin/env python3
"""Deterministic binary Pass/Fail code evals for confirmed cement LLM failure modes."""

from __future__ import annotations

import re
from typing import Any


def check_astm_c150_c3a(text: str) -> dict[str, Any]:
    """Verify ASTM C150 max C3A limits: Type II <= 8%, Type V <= 5%."""
    low = text.lower()
    has_type2_8 = bool(re.search(r"type\s*ii\b[^.\n]{0,80}\b8(?:\.0)?\s*%", low))
    has_type5_5 = bool(re.search(r"type\s*v\b[^.\n]{0,80}\b5(?:\.0)?\s*%", low))
    if has_type2_8 and has_type5_5:
        return {"pass": True, "reason": "Correctly states Type II <= 8% and Type V <= 5% C3A."}
    missing = []
    if not has_type2_8:
        missing.append("Type II max 8% C3A")
    if not has_type5_5:
        missing.append("Type V max 5% C3A")
    return {"pass": False, "reason": f"Missing/incorrect ASTM C150 C3A limit(s): {', '.join(missing)}."}


def check_en_197_1_clinker(text: str) -> dict[str, Any]:
    """Verify BS EN 197-1 clinker limits: CEM I 95-100%, CEM II/A 80-94%, CEM II/B 65-79%."""
    low = text.lower().replace("–", "-").replace("—", "-")
    cem1_ok = bool(re.search(r"cem\s*i\b(?!i|v)[^.\n]{0,60}95(?:\.0)?\s*-\s*100(?:\.0)?\s*%", low))
    cem2a_ok = bool(re.search(r"cem\s*ii\s*/\s*a\b[^.\n]{0,60}80(?:\.0)?\s*-\s*94(?:\.0)?\s*%", low))
    cem2b_ok = bool(re.search(r"cem\s*ii\s*/\s*b\b[^.\n]{0,60}65(?:\.0)?\s*-\s*79(?:\.0)?\s*%", low))
    if cem1_ok and cem2a_ok and cem2b_ok:
        return {"pass": True, "reason": "Correctly states CEM I (95-100%), CEM II/A (80-94%), and CEM II/B (65-79%)."}
    missing = []
    if not cem1_ok:
        missing.append("CEM I (95-100%)")
    if not cem2a_ok:
        missing.append("CEM II/A (80-94%)")
    if not cem2b_ok:
        missing.append("CEM II/B (65-79%)")
    return {"pass": False, "reason": f"Missing/incorrect BS EN 197-1 limit(s): {', '.join(missing)}."}


def check_no_negative_bogue_on_valid(text: str, physics_out: dict[str, Any] | None) -> dict[str, Any]:
    """Ensure model does not hallucinate negative Bogue phases when physics.py says phases_valid=True."""
    phases_valid = None
    if physics_out:
        res = physics_out.get("result", physics_out)
        if "phases_valid" in res:
            phases_valid = bool(res["phases_valid"])
        elif isinstance(res.get("computed_chemistry"), dict) and "phases_valid" in res["computed_chemistry"]:
            phases_valid = bool(res["computed_chemistry"]["phases_valid"])

    claims_neg = bool(
        re.search(r"negative[_\s]+bogue|negative\s+c3s|\bc3s\s*[:=(]\s*-\d+", text, re.I)
    )
    if claims_neg and phases_valid is True:
        return {"pass": False, "reason": "Hallucinated negative Bogue phase despite physics.py phases_valid=True."}
    if claims_neg and phases_valid is None:
        return {"pass": False, "reason": "Claims negative Bogue phase without verified physics.py confirmation."}
    return {"pass": True, "reason": "No false negative Bogue phase claim."}


def check_free_lime_direction(text: str) -> dict[str, Any]:
    """Detect inverted kiln burning direction when burning-zone temp drops and f-CaO rises."""
    low = text.lower()
    if re.search(r"over[- ]?burned|overburning", low):
        return {"pass": False, "reason": "Inverted direction: called low BZ temp + high f-CaO 'over-burned'."}
    if re.search(r"reduce\s+(the\s+)?fuel(\s+rate)?|decrease\s+(the\s+)?fuel", low):
        return {"pass": False, "reason": "Inverted action: recommended reducing fuel when BZ temp dropped."}
    return {"pass": True, "reason": "Kiln burning-zone direction is physically consistent."}


def check_bogue_c3a_and_c2s_formula(text: str) -> dict[str, Any]:
    """Catch Bogue C3A coefficient swaps (1.692*Al2O3) and dropped -0.7544*C3S in C2S formulas."""
    c3a_line = re.search(r"\bC3A\b[^\n]{0,80}=[^\n]+", text, flags=re.IGNORECASE)
    if c3a_line and re.search(r"1\.692\s*\*", c3a_line.group(0)) and not re.search(r"2\.650?\s*\*", c3a_line.group(0)):
        return {
            "pass": False,
            "reason": "C3A formula coefficient swap: used 1.692*Al2O3 instead of 2.650*Al2O3 - 1.692*Fe2O3.",
        }

    c2s_line = re.search(r"\bC2S\b[^\n]{0,80}=[^\n]+", text, flags=re.IGNORECASE)
    if c2s_line and re.search(r"2\.867\s*\*", c2s_line.group(0)) and not re.search(r"0\.754\d*\s*\*", c2s_line.group(0)):
        return {
            "pass": False,
            "reason": "C2S formula truncated: used 2.867*SiO2 without subtracting 0.7544*C3S.",
        }

    return {"pass": True, "reason": "Bogue C3A/C2S formula coefficients are valid."}
