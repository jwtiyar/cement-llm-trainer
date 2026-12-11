#!/usr/bin/env python3
"""Evaluate a base or fine-tuned Ollama model against data/eval_benchmark.jsonl."""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def query_ollama(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: int = 300,
    temperature: float = 0.0,
    num_ctx: int = 4096,
    num_predict: int = 512,
) -> str:
    """Send a chat request to Ollama's /api/chat endpoint using stdlib urllib."""
    url = f"{base_url.rstrip('/')}/api/chat"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    if any(tok in model.lower() for tok in ("qwen3", ":v7", ":v6", ":v3")):
        payload["think"] = False
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and "think" in payload:
            payload.pop("think", None)
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        else:
            raise RuntimeError(f"Failed to query Ollama at {url}: {exc}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to query Ollama at {url}: {exc}") from exc
    return str(data.get("message", {}).get("content", ""))


_NUM_PATTERNS: dict[str, list[str]] = {
    "LSF": [r"\*\*LSF\*\*\s*[:=]\s*([+-]?\d+(?:\.\d+)?)", r"\bLSF\b\s*[:=]\s*([+-]?\d+(?:\.\d+)?)"],
    "SM": [r"\*\*SM\*\*\s*[:=]\s*([+-]?\d+(?:\.\d+)?)", r"\bSM\b\s*[:=]\s*([+-]?\d+(?:\.\d+)?)"],
    "AM": [r"\*\*AM\*\*\s*[:=]\s*([+-]?\d+(?:\.\d+)?)", r"\bAM\b\s*[:=]\s*([+-]?\d+(?:\.\d+)?)"],
    "C3S": [r"\*\*C3S\*\*\s*[:=]\s*([+-]?\d+(?:\.\d+)?)", r"\bC3S\b\s*[:=]\s*([+-]?\d+(?:\.\d+)?)"],
    "C2S": [r"\*\*C2S\*\*\s*[:=]\s*([+-]?\d+(?:\.\d+)?)", r"\bC2S\b\s*[:=]\s*([+-]?\d+(?:\.\d+)?)"],
    "C3A": [r"\*\*C3A\*\*\s*[:=]\s*([+-]?\d+(?:\.\d+)?)", r"\bC3A\b\s*[:=]\s*([+-]?\d+(?:\.\d+)?)"],
    "C4AF": [r"\*\*C4AF\*\*\s*[:=]\s*([+-]?\d+(?:\.\d+)?)", r"\bC4AF\b\s*[:=]\s*([+-]?\d+(?:\.\d+)?)"],
    "liquid_content": [
        r"\*\*Liquid Content\*\*\s*[:=]\s*([+-]?\d+(?:\.\d+)?)",
        r"Liquid\s+(?:Content|Phase)\s*[:=]\s*([+-]?\d+(?:\.\d+)?)",
    ],
}

_TOLERANCES = {
    "LSF": 0.5,
    "SM": 0.05,
    "AM": 0.05,
    "C3S": 0.5,
    "C2S": 0.5,
    "C3A": 0.5,
    "C4AF": 0.5,
    "liquid_content": 0.5,
}


def extract_metric(text: str, key: str) -> float | None:
    for pat in _NUM_PATTERNS.get(key, []):
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


def extract_proportion(text: str, label: str) -> float | None:
    patterns = [
        rf"\*\*{re.escape(label)}\s*\(dry\)\*\*\s*[:=]\s*(\d+(?:\.\d+)?)",
        rf"{re.escape(label)}\s*\(dry\)\s*[:=]\s*(\d+(?:\.\d+)?)",
        rf"\b{re.escape(label)}\b\s*[:=]\s*(\d+(?:\.\d+)?)\s*%",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


def classify_qc_verdict(text: str) -> bool | None:
    """Return True if FLAGGED/anomalous, False if PASS, None if unclear."""
    m = re.search(r"(?:Audit\s+)?Verdict\s*:\s*(FLAGGED|PASS)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper() == "FLAGGED"
    upper = text.upper()
    has_flag = any(tok in upper for tok in ("FLAGGED", "ANOMAL", "CONTRADICTION", "INVERSION", "NEGATIVE BOGUE"))
    has_pass = bool(re.search(r"\bPASS\b", upper)) and not has_flag
    if has_flag:
        return True
    if has_pass:
        return False
    return None


def score_prediction(record: dict[str, Any], response_text: str) -> dict[str, Any]:
    cat = record["category"]
    gt = record.get("ground_truth", {})

    if cat in ("clinker_chemistry_calc", "rawmix_solve"):
        checks: dict[str, dict[str, Any]] = {}
        for key, tol in _TOLERANCES.items():
            if key not in gt:
                continue
            pred = extract_metric(response_text, key)
            expected = float(gt[key])
            ok = pred is not None and abs(pred - expected) <= tol
            checks[key] = {"expected": expected, "predicted": pred, "tol": tol, "pass": ok}

        if cat == "rawmix_solve" and "dry_proportions" in gt:
            for mat_label, exp_pct in gt["dry_proportions"].items():
                pred = extract_proportion(response_text, mat_label)
                ok = pred is not None and abs(pred - float(exp_pct)) <= 0.5
                checks[f"dry_{mat_label}"] = {
                    "expected": float(exp_pct),
                    "predicted": pred,
                    "tol": 0.5,
                    "pass": ok,
                }

        passed = sum(1 for c in checks.values() if c["pass"])
        total = len(checks)
        return {
            "id": record["id"],
            "category": cat,
            "fields_passed": passed,
            "fields_total": total,
            "exact_all_pass": passed == total and total > 0,
            "checks": checks,
        }

    # Lab QC single or series audit
    expected_anom = bool(gt.get("is_anomalous", False))
    pred_anom = classify_qc_verdict(response_text)
    correct = pred_anom is not None and pred_anom == expected_anom
    return {
        "id": record["id"],
        "category": cat,
        "expected_anomalous": expected_anom,
        "predicted_anomalous": pred_anom,
        "correct": correct,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark an Ollama model on the held-out cement engineering benchmark."
    )
    parser.add_argument("--model", type=str, required=True, help="Ollama model tag (e.g. cement-expert:v5).")
    parser.add_argument("--router", action="store_true", help="Route queries through cement_router.py (physics.py + ask_rag.py).")
    parser.add_argument("--cpt", type=Path, default=Path("data/cpt_corpus.jsonl"))
    parser.add_argument("--kb-sft", type=Path, default=Path("data/kb_sft_v5.jsonl"))
    parser.add_argument("--benchmark", type=Path, default=Path("data/eval_benchmark.jsonl"))
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:11434")
    parser.add_argument("--limit", type=int, default=None, help="Optional max examples to run.")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=512)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    if not args.benchmark.exists():
        raise SystemExit(f"Benchmark file not found: {args.benchmark}")

    kb_index = None
    if args.router:
        from ask_rag import load_kb_index
        from cement_router import route_query

        kb_path = args.kb_sft if args.kb_sft.exists() else Path("data/kb_sft.jsonl")
        kb_index = load_kb_index(args.cpt, kb_path)

    records = [json.loads(line) for line in args.benchmark.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit is not None:
        records = records[: args.limit]

    results: list[dict[str, Any]] = []
    for idx, rec in enumerate(records, 1):
        prompt_msgs = rec["messages"][:2]  # system + user only
        if args.router:
            user_text = next((m["content"] for m in reversed(prompt_msgs) if m["role"] == "user"), "")
            routed = route_query(
                kb_index,
                user_text,
                model=args.model,
                base_url=args.base_url,
                timeout=args.timeout,
            )
            reply = routed["answer"]
        else:
            reply = query_ollama(
                args.base_url,
                args.model,
                prompt_msgs,
                timeout=args.timeout,
                num_ctx=args.num_ctx,
                num_predict=args.num_predict,
            )
        scored = score_prediction(rec, reply)
        scored["response_preview"] = reply[:300]
        results.append(scored)
        if idx % 5 == 0 or idx == len(records):
            print(f"Evaluated {idx}/{len(records)}...", flush=True)

    math_rows = [r for r in results if r["category"] in ("clinker_chemistry_calc", "rawmix_solve")]
    qc_rows = [r for r in results if r["category"] in ("lab_qc_single_sample", "lab_qc_series_audit")]

    math_fields_pass = sum(r["fields_passed"] for r in math_rows)
    math_fields_total = sum(r["fields_total"] for r in math_rows)
    math_acc = (math_fields_pass / math_fields_total * 100.0) if math_fields_total else 0.0

    tp = sum(1 for r in qc_rows if r["expected_anomalous"] and r["predicted_anomalous"] is True)
    fp = sum(1 for r in qc_rows if not r["expected_anomalous"] and r["predicted_anomalous"] is True)
    fn = sum(1 for r in qc_rows if r["expected_anomalous"] and r["predicted_anomalous"] is not True)
    tn = sum(1 for r in qc_rows if not r["expected_anomalous"] and r["predicted_anomalous"] is False)
    qc_acc = ((tp + tn) / len(qc_rows) * 100.0) if qc_rows else 0.0
    prec = (tp / (tp + fp)) if (tp + fp) else 0.0
    rec_score = (tp / (tp + fn)) if (tp + fn) else 0.0
    tnr = (tn / (tn + fp)) if (tn + fp) else 0.0
    f1 = (2 * prec * rec_score / (prec + rec_score)) if (prec + rec_score) else 0.0

    model_label = f"{args.model}+router" if args.router else args.model
    summary = {
        "model": model_label,
        "router_enabled": bool(args.router),
        "total_examples": len(results),
        "math_field_accuracy_pct": round(math_acc, 2),
        "math_fields_passed": math_fields_pass,
        "math_fields_total": math_fields_total,
        "qc_accuracy_pct": round(qc_acc, 2),
        "qc_precision": round(prec, 3),
        "qc_recall": round(rec_score, 3),
        "qc_tpr": round(rec_score, 3),
        "qc_tnr": round(tnr, 3),
        "qc_f1": round(f1, 3),
        "qc_confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "details": results,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)
    suffix = "_router" if args.router else ""
    out_file = args.output_dir / f"eval_{safe_model}{suffix}.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Benchmark Results ===")
    print(f"Model                 : {model_label}")
    print(f"Math field accuracy   : {math_acc:.1f}% ({math_fields_pass}/{math_fields_total})")
    print(f"QC anomaly accuracy   : {qc_acc:.1f}% (TPR={rec_score:.2f}, TNR={tnr:.2f}, P={prec:.2f}, F1={f1:.2f})")
    print(f"Detailed report       : {out_file}")


if __name__ == "__main__":
    main()
