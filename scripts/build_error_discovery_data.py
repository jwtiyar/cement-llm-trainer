#!/usr/bin/env python3
"""Prepare normalized traces, 2D PCA cluster map, and diverse initial samples for error discovery."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "error_discovery_data"


TRACE_MODELS = ("v6_cement_8b", "v6_router", "v5_cement_7b", "v5_router", "v4_cement_7b", "v3_cement_4b")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def collect_traces() -> list[dict[str, Any]]:
    traces: list[dict[str, Any]] = []

    # 1. Suite 1: KB Q&A & Diagnosis (v3 and v4 fine-tuned models)
    s1 = _load_json(REPO_ROOT / "outputs/comprehensive_eval/suite1_kb_qa.json")
    if s1:
        items_by_id = {it["id"]: it for it in s1["items"]}
        for model_key in TRACE_MODELS:
            resps = s1["responses"].get(model_key, {})
            judges = s1["judgments"].get(model_key, {})
            for qid, it in items_by_id.items():
                r = resps.get(qid)
                if not r:
                    continue
                j = judges.get(qid, {})
                reply = str(r.get("reply", ""))
                traces.append({
                    "id": f"s1__{model_key}__{qid}",
                    "title": f"[{it['topic_type']}] {it['question'][:78]}",
                    "suite": "kb_qa",
                    "model": model_key,
                    "category": it["topic_type"],
                    "source": it["source"],
                    "question": it["question"],
                    "context": None,
                    "physics_output": None,
                    "response": reply,
                    "reference": it.get("reference"),
                    "latency_s": float(r.get("latency_s", 0.0) or 0.0),
                    "word_count": len(reply.split()),
                    "has_citation": False,
                    "auto_note": j.get("weakness") if j.get("weakness") and j.get("weakness") != "none" else "",
                    "auto_score": (5 if j["pass"] else 1) if "pass" in j else j.get("overall"),
                })

    # 2. Suite 2: RAG Faithfulness & Abstention Traps (v3 and v4)
    s2 = _load_json(REPO_ROOT / "outputs/comprehensive_eval/suite2_rag.json")
    if s2:
        for model_key in TRACE_MODELS:
            resps = s2["responses"].get(model_key, {})
            judges = s2["judgments"].get(model_key, {})
            for qid, ctx in s2["contexts"].items():
                r = resps.get(qid)
                if not r:
                    continue
                j = judges.get(qid, {})
                reply = str(r.get("reply", ""))
                is_grounded = bool(ctx.get("is_grounded", True))
                cat = ctx.get("category", "rag") if is_grounded else "abstention_trap"
                traces.append({
                    "id": f"s2__{model_key}__{qid}",
                    "title": f"[RAG:{cat}] {ctx['question'][:72]}",
                    "suite": "rag",
                    "model": model_key,
                    "category": cat,
                    "source": ", ".join(dict.fromkeys(ctx.get("sources", [])))[:80],
                    "question": ctx["question"],
                    "context": ctx.get("context_text", ""),
                    "physics_output": None,
                    "response": reply,
                    "reference": None,
                    "latency_s": float(r.get("latency_s", 0.0) or 0.0),
                    "word_count": len(reply.split()),
                    "has_citation": bool(r.get("has_citation", False)),
                    "auto_note": str(j.get("reason", "")) if not is_grounded else "",
                    "auto_score": (
                        (5 if j.get("pass") else 1) if "pass" in j else j.get("faithfulness")
                    ) if is_grounded else (5 if j.get("abstained_correctly") else 1),
                })

    # 3. Suite 3: Tool-Augmented Math (v3 and v4)
    s3 = _load_json(REPO_ROOT / "outputs/comprehensive_eval/suite3_tool_math.json")
    if s3:
        for model_key in TRACE_MODELS:
            for qid, r in s3["results"].get(model_key, {}).items():
                parsed = r.get("parsed")
                resp_text = json.dumps(parsed, indent=2, ensure_ascii=False) if parsed else str(r.get("error", ""))
                fp, ft = int(r.get("fields_passed", 0)), int(r.get("fields_total", 0))
                traces.append({
                    "id": f"s3__{model_key}__{qid}",
                    "title": f"[Tool:{r.get('category', 'math')}] {qid} ({fp}/{ft} fields)",
                    "suite": "tool_math",
                    "model": model_key,
                    "category": str(r.get("category", "math")),
                    "source": "physics.py",
                    "question": f"Tool extraction & physics verification for benchmark case `{qid}` ({r.get('category')}).",
                    "context": None,
                    "physics_output": {
                        "json_valid": r.get("json_valid"),
                        "tool_ok": r.get("tool_ok"),
                        "fields_passed": fp,
                        "fields_total": ft,
                        "exact_all_pass": r.get("exact_all_pass"),
                        "error": r.get("error"),
                    },
                    "response": resp_text,
                    "reference": None,
                    "latency_s": float(r.get("latency_s", 0.0) or 0.0),
                    "word_count": len(resp_text.split()),
                    "has_citation": False,
                    "auto_note": f"{fp}/{ft} exact fields" if fp < ft else "",
                    "auto_score": 5 if r.get("exact_all_pass") else (3 if fp > 0 else 1),
                })

    # 4. v4 vs v5 closed-book spot-check
    spot = _load_json(REPO_ROOT / "outputs/v4_vs_v5_spotcheck.json")
    if spot:
        for row in spot:
            for model_key in ("cement-expert:v4", "cement-expert:v5"):
                m = row.get(model_key)
                if not m:
                    continue
                reply = str(m.get("response", ""))
                tag = "v5_cement_7b" if "v5" in model_key else "v4_cement_7b"
                traces.append({
                    "id": f"spot__{tag}__{row['id']}",
                    "title": f"[Spot:{row['id']}] {row['prompt'][:72]}",
                    "suite": "spotcheck",
                    "model": tag,
                    "category": row["id"],
                    "source": "closed_book_v4_vs_v5",
                    "question": row["prompt"],
                    "context": None,
                    "physics_output": None,
                    "response": reply,
                    "reference": None,
                    "latency_s": float(m.get("latency_s", 0.0) or 0.0),
                    "word_count": len(reply.split()),
                    "has_citation": False,
                    "auto_note": "",
                    "auto_score": None,
                })

    # 5. Live cement_router.py (v5 + physics.py + ask_rag.py)
    router_live = _load_json(REPO_ROOT / "outputs/router_live_test.json")
    if router_live:
        for row in router_live:
            reply = str(row.get("answer", ""))
            srcs = [s["source"] for s in row.get("sources", [])]
            traces.append({
                "id": f"router__v5__{row['case']}",
                "title": f"[Router:{row['case']}] {row['question'][:70]}",
                "suite": "router",
                "model": "v5_router",
                "category": row["case"],
                "source": ", ".join(dict.fromkeys(srcs))[:80],
                "question": row["question"],
                "context": "Retrieved sources: " + ", ".join(f"[{s['index']}] {s['source']} (score={s['score']})" for s in row.get("sources", [])),
                "physics_output": row.get("physics"),
                "response": reply,
                "reference": None,
                "latency_s": float(row.get("latency_s", 0.0) or 0.0),
                "word_count": len(reply.split()),
                "has_citation": "[" in reply and "]" in reply,
                "auto_note": "",
                "auto_score": None,
            })

    return traces


def compute_outlier_flags(traces: list[dict[str, Any]]) -> None:
    words = sorted(t["word_count"] for t in traces)
    lats = sorted(t["latency_s"] for t in traces if t["latency_s"] > 0)
    n_w = max(len(words), 1)
    n_l = max(len(lats), 1)
    for t in traces:
        flags: list[str] = []
        w_rank = sum(1 for w in words if w < t["word_count"]) / n_w
        if w_rank >= 0.90:
            flags.append(f"{t['word_count']} words (longer than {int(w_rank*100)}%)")
        elif w_rank <= 0.10 and t["word_count"] > 0:
            flags.append(f"{t['word_count']} words (shorter than {int((1-w_rank)*100)}%)")
        if t["latency_s"] > 0:
            l_rank = sum(1 for x in lats if x < t["latency_s"]) / n_l
            if l_rank >= 0.90:
                flags.append(f"{t['latency_s']:.0f}s latency (slower than {int(l_rank*100)}%)")
        t["outlier_flags"] = flags[:2]


def cluster_and_project(traces: list[dict[str, Any]], k: int = 8, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    suites = sorted({t["suite"] for t in traces})
    models = sorted({t["model"] for t in traces})
    cats = sorted({t["category"] for t in traces})

    rows = []
    for t in traces:
        feat = [
            math.log1p(max(t["word_count"], 0)),
            math.log1p(max(t["latency_s"], 0.0)),
            1.0 if t["context"] else 0.0,
            1.0 if t["physics_output"] else 0.0,
            1.0 if t["has_citation"] else 0.0,
            float(t["auto_score"] if t["auto_score"] is not None else 3.0) / 5.0,
        ]
        feat.extend(1.0 if t["suite"] == s else 0.0 for s in suites)
        feat.extend(0.7 if t["model"] == m else 0.0 for m in models)
        feat.extend(0.6 if t["category"] == c else 0.0 for c in cats)
        rows.append(feat)

    X = np.array(rows, dtype=np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-8] = 1.0
    Xn = (X - mean) / std

    # 2D PCA via SVD
    U, S, _ = np.linalg.svd(Xn, full_matrices=False)
    coords = U[:, :2] * S[:2]

    # Deterministic KMeans (Lloyd's with k-means++ style init)
    rng = np.random.default_rng(seed)
    k = min(k, len(traces))
    centroids = [Xn[int(rng.integers(0, len(traces)))]]
    for _ in range(1, k):
        dists = np.min([np.sum((Xn - c) ** 2, axis=1) for c in centroids], axis=0)
        probs = dists / max(dists.sum(), 1e-12)
        centroids.append(Xn[int(rng.choice(len(traces), p=probs))])
    centroids_arr = np.array(centroids)

    labels = np.zeros(len(traces), dtype=int)
    for _ in range(40):
        dmat = np.sum((Xn[:, None, :] - centroids_arr[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dmat, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                centroids_arr[ci] = Xn[mask].mean(axis=0)

    return coords, labels


def select_initial_samples(
    traces: list[dict[str, Any]], coords: np.ndarray, labels: np.ndarray, target_size: int = 22, seed: int = 42
) -> list[str]:
    rng = random.Random(seed)
    selected: list[str] = []
    seen: set[str] = set()

    # Always include the 3 live router traces + 2 v5 spotcheck traces so latest pipeline is covered
    for t in traces:
        if t["suite"] == "router" or (t["suite"] == "spotcheck" and t["model"] == "v5_cement_7b" and t["category"] in ("free_lime_diag", "qc_anom_1")):
            if t["id"] not in seen:
                seen.add(t["id"])
                selected.append(t["id"])

    # Cluster representatives (~60-70%): 1-2 closest to each centroid
    unique_clusters = sorted(set(int(x) for x in labels))
    for ci in unique_clusters:
        idxs = [i for i, l in enumerate(labels) if int(l) == ci]
        if not idxs:
            continue
        centroid = coords[idxs].mean(axis=0)
        idxs.sort(key=lambda i: float(np.sum((coords[i] - centroid) ** 2)))
        picked = 0
        for i in idxs:
            tid = traces[i]["id"]
            if tid not in seen:
                seen.add(tid)
                selected.append(tid)
                picked += 1
            if picked >= 2 or len(selected) >= int(target_size * 0.72):
                break

    # Random diverse fill (~30-40%)
    remaining = [t["id"] for t in traces if t["id"] not in seen]
    rng.shuffle(remaining)
    for tid in remaining:
        if len(selected) >= target_size:
            break
        seen.add(tid)
        selected.append(tid)

    return selected


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    traces = collect_traces()
    compute_outlier_flags(traces)
    coords, labels = cluster_and_project(traces, k=8, seed=42)
    sample_ids = select_initial_samples(traces, coords, labels, target_size=22, seed=42)
    sample_set = set(sample_ids)

    # Save all traces + sampled subset
    by_id = {t["id"]: t for t in traces}
    samples = [by_id[tid] for tid in sample_ids]
    (OUT_DIR / "all_traces.json").write_text(json.dumps(traces, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save 2D graph projection for Map view
    graph_nodes = []
    for i, t in enumerate(traces):
        graph_nodes.append({
            "id": t["id"],
            "title": t["title"],
            "suite": t["suite"],
            "model": t["model"],
            "category": t["category"],
            "cluster": int(labels[i]),
            "x": round(float(coords[i, 0]), 4),
            "y": round(float(coords[i, 1]), 4),
            "in_sample": t["id"] in sample_set,
        })
    (OUT_DIR / "graph.json").write_text(json.dumps({"nodes": graph_nodes}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Initialize empty annotations, patterns, suggestions if absent
    for fname, default in (
        ("annotations.json", []),
        ("patterns.json", []),
        ("suggestions.json", []),
    ):
        p = OUT_DIR / fname
        if not p.exists():
            p.write_text(json.dumps(default, indent=2), encoding="utf-8")

    print(f"Prepared {len(traces)} total traces across 8 clusters; selected {len(samples)} initial samples -> {OUT_DIR}")


if __name__ == "__main__":
    main()
