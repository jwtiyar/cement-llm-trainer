"""Deterministic multi-task GRPO reward functions for Cement Expert v7 (Qwen3-8B).

Supports three GRPO task types driven by the `task_type` and `ground_truth` columns
in `data/grpo_v7_prompts.jsonl`:
  1. `clinker_math`  — Exact physics.py moduli/Bogue/liquid accuracy + hard penalty on
                       C3A coefficient swap (1.692 vs 2.650) & dropped `- 0.7544*C3S`.
  2. `lab_qc_audit`  — Balanced anomaly detection with a strong false-positive penalty
                       (-3.0) when clean VALID records are falsely flagged as ANOMALY.
  3. `rag_grounded`  — Strict inline [1]/[2] citation enforcement, abstention reward,
                       and out-of-range citation penalty.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from eval_code_checks import check_bogue_c3a_and_c2s_formula  # noqa: E402

_SUMMARY_RE = re.compile(r"\*{0,2}Summary:?\*{0,2}\s*(.+)", flags=re.IGNORECASE | re.DOTALL)
_NUM_RE = re.compile(r"(-?\d+(?:\.\d+)?)")
_CITE_RE = re.compile(r"\[(\d+)\]")

_ABSTAIN_RE = re.compile(
    r"(?:do(?:es)?\s+not\s+(?:contain|mention|provide|specify|state)|"
    r"not\s+(?:mentioned|stated|provided|specified|contained|present)\s+in\s+(?:the\s+)?(?:provided\s+)?excerpts?|"
    r"cannot\s+(?:be\s+)?(?:determined|answered|verified)\s+from\s+(?:the\s+)?(?:provided\s+)?excerpts?|"
    r"insufficient\s+information\s+in\s+(?:the\s+)?(?:provided\s+)?excerpts?)",
    re.IGNORECASE,
)

_VERDICT_ANOMALY_RE = re.compile(
    r"(?:verdict\s*[:\-]\s*\*?\*?(?:ANOMAL(?:Y|OUS)|FAIL(?:ED)?|REJECT(?:ED)?|INVALID|FLAG(?:GED)?)|"
    r"\b(?:ANOMALOUS|ANOMALY\s+DETECTED|FAIL\s*-\s*ANOMALY)\b)",
    re.IGNORECASE,
)
_VERDICT_VALID_RE = re.compile(
    r"(?:verdict\s*[:\-]\s*\*?\*?(?:VALID|PASS(?:ED)?|CLEAN|NORMAL|OK|NO\s+ANOMAL(?:Y|IES))|"
    r"\b(?:NO\s+ANOMALIES\s+DETECTED|RECORD\s+IS\s+VALID|PASS\s*-\s*VALID)\b)",
    re.IGNORECASE,
)


def _completion_text(comp: Any) -> str:
    if isinstance(comp, list) and comp and isinstance(comp[0], dict):
        return str(comp[0].get("content", ""))
    return str(comp)


def extract_metric(text: str, name: str) -> float | None:
    """Extract final numeric value for a cement metric without grabbing formula coefficients."""
    m_sum = _SUMMARY_RE.search(text)
    if m_sum:
        summary = m_sum.group(1)
        if name == "liquid_content":
            pat = r"(?:Liquid(?:\s+(?:Content|Phase))?)\s*[:=]\s*(?:\*\*)?(-?\d+(?:\.\d+)?)"
            flags = re.IGNORECASE
        else:
            pat = rf"\b{re.escape(name)}\b\s*[:=]\s*(?:\*\*)?(-?\d+(?:\.\d+)?)"
            flags = 0 if name in ("SM", "AM") else re.IGNORECASE
        m = re.search(pat, summary, flags=flags)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass

    lines = text.splitlines()
    if name == "liquid_content":
        lhs_pat = re.compile(r"\bliquid(?:\s+(?:content|phase))?\b|1\.13\s*\*\s*C3A", re.IGNORECASE)
    else:
        flags = 0 if name in ("SM", "AM") else re.IGNORECASE
        lhs_pat = re.compile(
            rf"(?:^|[\s•;-])(?:\*\*)?{re.escape(name)}\b(?:\*\*)?(?:\s*\([^)\n]*\))?\s*[:=]",
            flags,
        )

    for idx in range(len(lines) - 1, -1, -1):
        line = lines[idx]
        if not lhs_pat.search(line):
            continue
        candidate = line
        j = idx + 1
        while j < len(lines) and lines[j].lstrip().startswith("="):
            candidate += " " + lines[j]
            j += 1
        m_pos = lhs_pat.search(candidate)
        clause = candidate[m_pos.start() :].split(";")[0] if m_pos else candidate
        rhs = clause.split("=")[-1] if "=" in clause else (clause.split(":")[-1] if ":" in clause else "")
        nums = _NUM_RE.findall(rhs)
        if nums:
            try:
                return float(nums[0])
            except ValueError:
                pass
    return None


def _classify_lab_qc_verdict(text: str) -> str | None:
    """Return 'ANOMALY', 'VALID', or None if unclear."""
    m_anom = _VERDICT_ANOMALY_RE.search(text)
    m_val = _VERDICT_VALID_RE.search(text)
    if m_anom and not m_val:
        return "ANOMALY"
    if m_val and not m_anom:
        return "VALID"
    if m_anom and m_val:
        return "ANOMALY" if m_anom.start() < m_val.start() else "VALID"
    return None


def score_clinker_math(text: str, gt: dict[str, Any]) -> float:
    tolerances = {
        "LSF": 0.5,
        "SM": 0.05,
        "AM": 0.05,
        "C3S": 0.8,
        "C2S": 0.8,
        "C3A": 0.5,
        "C4AF": 0.5,
        "liquid_content": 0.6,
    }
    score = 0.0
    for key, tol in tolerances.items():
        target = gt.get(key)
        if target is None:
            continue
        pred = extract_metric(text, key)
        if pred is None:
            score -= 0.5
            continue
        err = abs(pred - float(target))
        if err <= tol:
            score += 1.0
        elif err <= tol * 3:
            score += 0.3
        else:
            score -= 0.5

    # v7 hard guard against C3A coefficient swap (1.692 vs 2.650) & dropped -0.7544*C3S
    formula_chk = check_bogue_c3a_and_c2s_formula(text)
    if not formula_chk["pass"]:
        score -= 2.0
    else:
        score += 0.5

    # Dimensionless SM/AM and valid phase names
    if re.search(r"\b(?:SM|AM)\b[^\n\d]*\d+(?:\.\d+)?\s*%", text):
        score -= 1.0
    if re.search(r"\bC2AS\b", text, flags=re.IGNORECASE):
        score -= 1.5
    if all(re.search(rf"\b{p}\b", text) for p in ("C3S", "C2S", "C3A", "C4AF")):
        score += 0.5
    if _SUMMARY_RE.search(text):
        score += 0.25
    return round(score, 4)


def score_lab_qc_audit(text: str, gt: dict[str, Any]) -> float:
    expected = str(gt.get("verdict", "")).upper()
    pred = _classify_lab_qc_verdict(text)
    if pred is None:
        return -1.5

    score = 0.0
    if expected == "VALID":
        # Strong reward for correctly passing clean records & strong penalty for false positives
        score += 2.5 if pred == "VALID" else -3.0
    elif expected == "ANOMALY":
        if pred == "ANOMALY":
            score += 2.0
            low = text.lower()
            keywords = gt.get("expected_keywords") or []
            if any(str(kw).lower() in low for kw in keywords):
                score += 0.75
        else:
            score -= 2.0
    return round(score, 4)


def score_rag_grounded(text: str, gt: dict[str, Any]) -> float:
    is_abstention = bool(gt.get("is_abstention", False))
    abstained = bool(_ABSTAIN_RE.search(text))
    num_excerpts = int(gt.get("num_excerpts") or 4)
    cited = {int(m) for m in _CITE_RE.findall(text)}

    if is_abstention:
        return 2.5 if abstained else -2.5

    score = 0.0
    if abstained:
        score -= 2.0

    # Inline citation discipline
    expected_cites = {int(x) for x in (gt.get("expected_citations") or [])}
    out_of_range = {c for c in cited if c < 1 or c > num_excerpts}
    if out_of_range:
        score -= 2.0
    if not cited:
        score -= 1.5
    elif expected_cites and (cited & expected_cites):
        score += 1.5
    elif cited:
        score += 0.5

    # Grounded key facts from the target excerpt
    low = text.lower()
    must_contain = [str(t).lower() for t in (gt.get("must_contain") or []) if str(t).strip()]
    if must_contain:
        hits = sum(1 for t in must_contain if t in low)
        score += min(2.0, 2.0 * (hits / len(must_contain)))

    return round(score, 4)


def v7_multitask_reward(
    prompts: list[Any],
    completions: list[Any],
    task_type: list[str],
    ground_truth: list[dict[str, Any]],
    **kwargs: Any,
) -> list[float]:
    """Primary TRL GRPOTrainer reward function dispatching across all 3 v7 task types."""
    rewards: list[float] = []
    for comp, ttype, gt in zip(completions, task_type, ground_truth):
        text = _completion_text(comp)
        if "<think>" in text or "</think>" in text:
            think_penalty = -1.5
        else:
            think_penalty = 0.0

        if ttype == "clinker_math":
            base = score_clinker_math(text, gt)
        elif ttype == "lab_qc_audit":
            base = score_lab_qc_audit(text, gt)
        elif ttype == "rag_grounded":
            base = score_rag_grounded(text, gt)
        else:
            base = 0.0
        rewards.append(round(base + think_penalty, 4))
    return rewards
