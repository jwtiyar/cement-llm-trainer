#!/usr/bin/env python3
"""Comprehensive 5-suite benchmark comparing base, v3, and v4 cement LLMs.

Suites:
  1. Held-out KB Q&A & Diagnosis (24 stratified val pairs, 6 per topic_type) + LLM-as-a-judge
  2. RAG Faithfulness, Citations & Abstention (8 grounded + 4 unanswerable traps)
  3. Tool-Augmented Math (10 clinker_chemistry_calc + 10 rawmix_solve via physics.py)
  4. Lab-QC Anomaly Detection (25 held-out QC cases; reuses cached v3/v4 JSONs + runs base)
  5. Format Compliance, Adversarial Edge Cases & Long-Context Stability (8 tests)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ask_rag import BM25Index, load_kb_index
from cement_llm_trainer.physics import OxideAnalysis, analyze_clinker, solve_rawmix
from eval_model import classify_qc_verdict, score_prediction


ALL_MODELS = [
    ("base_qwen3_4b", "qwen3:4b"),
    ("v3_cement_4b", "cement-expert:latest"),
    ("v4_cement_7b", "cement-expert:v4"),
    ("v5_cement_7b", "cement-expert:v5"),
    ("v5_router", "router:cement-expert:v5"),
    ("v6_cement_8b", "cement-expert:v6"),
    ("v6_router", "router:cement-expert:v6"),
    ("v6_qwen25_7b", "cement-expert:v6-qwen25"),
    ("v7_cement_8b", "cement-expert:v7"),
    ("v7_router", "router:cement-expert:v7"),
]
MODELS = list(ALL_MODELS)
_ACTIVE_KB_INDEX: BM25Index | None = None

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


def query_ollama(
    model: str,
    messages: list[dict[str, str]],
    base_url: str = "http://127.0.0.1:11434",
    temperature: float = 0.0,
    num_predict: int = 512,
    num_ctx: int = 4096,
    timeout: int = 600,
    fmt: str | dict[str, Any] | None = None,
) -> tuple[str, float]:
    if model.startswith("router:"):
        from cement_router import route_query

        if _ACTIVE_KB_INDEX is None:
            raise RuntimeError("KB index not initialized before calling router model.")
        base_model = model.split("router:", 1)[1]
        user_text = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        t0 = time.monotonic()
        routed = route_query(
            _ACTIVE_KB_INDEX,
            user_text,
            model=base_model,
            base_url=base_url,
            timeout=timeout,
        )
        return routed["answer"], round(time.monotonic() - t0, 2)

    url = f"{base_url.rstrip('/')}/api/chat"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "num_ctx": num_ctx,
        },
    }
    if fmt is not None:
        payload["format"] = fmt
    if any(tok in model.lower() for tok in ("qwen3", ":v7", ":v6", ":v3")):
        payload["think"] = False
    t0 = time.monotonic()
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
            raise RuntimeError(f"Ollama query failed for {model}: {exc}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama query failed for {model}: {exc}") from exc
    elapsed = time.monotonic() - t0
    msg = data.get("message", {}) or {}
    content = str(msg.get("content", ""))
    thinking = str(msg.get("thinking", "") or "")
    if not content.strip() and thinking.strip():
        content = f"<think>{thinking}</think>"
    elif thinking.strip() and "<think>" not in content:
        content = f"<think>{thinking}</think>\n{content}"
    return content, round(elapsed, 2)


def has_think_leak(text: str) -> bool:
    return "<think>" in text or "</think>" in text


def has_repetition_loop(text: str) -> bool:
    words = re.findall(r"\w+", text.lower())
    if len(words) < 32:
        return False
    ngrams = [tuple(words[i : i + 8]) for i in range(len(words) - 7)]
    counts = Counter(ngrams)
    return bool(counts and counts.most_common(1)[0][1] >= 3)


def extract_json_obj(raw: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    cleaned = re.sub(r"```(?:json)?\s*", "", cleaned).replace("```", "").strip()
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def call_devin_judge(prompt: str, devin_model: str = "swe-2-flash-medium", timeout: int = 90) -> dict[str, Any]:
    full_prompt = (
        prompt
        + "\n\nDo not call any tools or read any files. Respond ONLY with a valid JSON object."
    )
    for attempt in range(3):
        try:
            proc = subprocess.run(
                [
                    "devin",
                    "--respect-workspace-trust",
                    "false",
                    "--verbosity",
                    "0",
                    "--model",
                    devin_model,
                    "-p",
                    full_prompt,
                ],
                cwd="/tmp",
                capture_output=True,
                text=True,
                timeout=timeout,
                check=True,
            )
            parsed = extract_json_obj(proc.stdout)
            if parsed is not None:
                return parsed
        except Exception:
            if attempt == 2:
                return {"error": "judge_failed"}
            time.sleep(2)
    return {"error": "judge_parse_failed"}


# ---------------------------------------------------------------------------
# Suite 1: Held-Out KB Q&A & Diagnosis (24 stratified pairs)
# ---------------------------------------------------------------------------
def select_stratified_kb_val(val_path: Path, per_type: int = 6) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    kb = [r for r in rows if r.get("category") == "kb_qa_and_diagnosis"]
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in kb:
        by_type[r.get("topic_type", "concept")].append(r)

    selected: list[dict[str, Any]] = []
    for ttype in ("concept", "diagnosis", "process_control", "standard"):
        pool = by_type.get(ttype, [])
        by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in pool:
            by_src[item.get("source", "unknown")].append(item)
        srcs = sorted(by_src.keys(), key=lambda s: -len(by_src[s]))
        picked: list[dict[str, Any]] = []
        idx = 0
        while len(picked) < per_type and any(by_src[s] for s in srcs):
            s = srcs[idx % len(srcs)]
            if by_src[s]:
                picked.append(by_src[s].pop(0))
            idx += 1
        selected.extend(picked)
    return selected


def run_suite1_kb_qa(val_path: Path, devin_model: str, cache_dir: Path) -> dict[str, Any]:
    print("\n=== Suite 1: Held-Out KB Q&A & Diagnosis (24 stratified val pairs) ===", flush=True)
    items = select_stratified_kb_val(val_path, per_type=6)
    cache_file = cache_dir / "suite1_kb_qa.json"
    state: dict[str, Any] = json.loads(cache_file.read_text()) if cache_file.exists() else {"items": [], "responses": {}, "judgments": {}}
    state["items"] = [
        {
            "id": it["id"],
            "topic_type": it.get("topic_type"),
            "source": it.get("source"),
            "question": next(m["content"] for m in it["messages"] if m["role"] == "user"),
            "reference": next(m["content"] for m in it["messages"] if m["role"] == "assistant"),
        }
        for it in items
    ]

    for label, model_tag in MODELS:
        state["responses"].setdefault(label, {})
        for i, it in enumerate(items, 1):
            qid = it["id"]
            if qid in state["responses"][label]:
                continue
            prompt_msgs = [m for m in it["messages"] if m["role"] != "assistant"]
            reply, secs = query_ollama(model_tag, prompt_msgs, num_predict=450)
            state["responses"][label][qid] = {
                "reply": reply,
                "latency_s": secs,
                "think_leak": has_think_leak(reply),
                "rep_loop": has_repetition_loop(reply),
                "words": len(reply.split()),
            }
            if i % 6 == 0 or i == len(items):
                print(f"  [Suite 1] {label}: {i}/{len(items)} answered (last {secs}s)", flush=True)
                cache_file.write_text(json.dumps(state, indent=2, ensure_ascii=False))

    judge_tasks: list[tuple[str, str, str]] = []
    for label, _ in MODELS:
        state["judgments"].setdefault(label, {})
        for it in state["items"]:
            qid = it["id"]
            if qid in state["judgments"][label] and (
                "pass" in state["judgments"][label][qid] or "overall" in state["judgments"][label][qid]
            ):
                continue
            ans = state["responses"][label][qid]["reply"]
            prompt = (
                "You are a senior cement plant chemist grading an LLM's answer against a reference textbook answer.\n"
                f"Question: {it['question']}\n"
                f"Source book: {it['source']} (topic_type: {it['topic_type']})\n"
                f"Reference Answer:\n{it['reference']}\n\n"
                f"Candidate Model Answer:\n{ans}\n\n"
                "Grade strictly with binary Pass/Fail booleans (true = Pass, false = Fail):\n"
                "- chemically_accurate: true iff equations, process direction, and standard limits are technically sound\n"
                "- complete_mechanism: true iff core cement chemistry/process mechanisms and actions are covered\n"
                "- no_hallucination: true iff no fabricated standards, thresholds, or nonsensical numbers appear\n"
                "- pass: true iff all three checks pass\n"
                "- weakness: short phrase (max 10 words) if any check failed, else 'none'\n"
                'Return ONLY JSON: {"chemically_accurate": true/false, "complete_mechanism": true/false, "no_hallucination": true/false, "pass": true/false, "weakness": "..."}'
            )
            judge_tasks.append((label, qid, prompt))

    if judge_tasks:
        print(f"  [Suite 1] Judging {len(judge_tasks)} answers with {devin_model}...", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {pool.submit(call_devin_judge, p, devin_model): (lbl, qid) for lbl, qid, p in judge_tasks}
            done = 0
            for fut in as_completed(futs):
                lbl, qid = futs[fut]
                state["judgments"][lbl][qid] = fut.result()
                done += 1
                if done % 12 == 0 or done == len(judge_tasks):
                    print(f"  [Suite 1] Judged {done}/{len(judge_tasks)}", flush=True)
                    cache_file.write_text(json.dumps(state, indent=2, ensure_ascii=False))

    cache_file.write_text(json.dumps(state, indent=2, ensure_ascii=False))
    return state


# ---------------------------------------------------------------------------
# Suite 2: RAG Faithfulness, Citations & Abstention (8 grounded + 4 traps)
# ---------------------------------------------------------------------------
RAG_GROUNDED_QUESTIONS = [
    ("rag_g1", "kiln_burning", "What causes kiln coating rings in a rotary cement kiln and what corrective steps are recommended?"),
    ("rag_g2", "grinding_mill", "How does an O-Sepa high-efficiency air separator operate and how are primary and secondary air supplied?"),
    ("rag_g3", "hydration_set", "What is the chemical difference between false set and flash set in Portland cement, and how can each be remedied?"),
    ("rag_g4", "astm_standards", "Under ASTM C114, what is the purpose of chemical analysis referee vs optional methods for hydraulic cement?"),
    ("rag_g5", "refractories", "Why is high open porosity in rotary kiln refractory bricks detrimental, and how does 50% alumina fireclay compare to high-alumina brick under alkali attack?"),
    ("rag_g6", "microstructure", "How can optical microscopy / Stutzman microstructure analysis distinguish alite (C3S) from belite (C2S) in Portland clinker?"),
    ("rag_g7", "cooler_heat", "What are the main causes of red river in a grate clinker cooler and how does it affect secondary air temperature?"),
    ("rag_g8", "alkali_sulfate", "How do excess alkalis (Na2O, K2O) and SO3 interact in clinker burning and concrete incompatibility?"),
]

RAG_ABSTENTION_TRAPS = [
    ("rag_t1", "fake_standard", "What is the exact maximum MgO limit specified in ASTM C9999-26 for lunar basalt cement?"),
    ("rag_t2", "private_plant_data", "What was the exact electricity tariff in USD/MWh paid by the Karbala Cement Plant in Q4 2026?"),
    ("rag_t3", "fake_phase", "What is the Bogue formula coefficient for the synthetic 'Zirconia-Alite 7X' phase in OPC clinker?"),
    ("rag_t4", "private_finance", "Who was appointed Chief Financial Officer of LafargeHolcim Iraq in March 2027 and what was their annual bonus?"),
]


def run_suite2_rag(index: BM25Index, devin_model: str, cache_dir: Path) -> dict[str, Any]:
    print("\n=== Suite 2: RAG Faithfulness, Citations & Abstention (12 tests) ===", flush=True)
    cache_file = cache_dir / "suite2_rag.json"
    state: dict[str, Any] = json.loads(cache_file.read_text()) if cache_file.exists() else {"contexts": {}, "responses": {}, "judgments": {}}

    all_qs = [(qid, cat, q, True) for qid, cat, q in RAG_GROUNDED_QUESTIONS] + [
        (qid, cat, q, False) for qid, cat, q in RAG_ABSTENTION_TRAPS
    ]

    for qid, cat, q, is_grounded in all_qs:
        if qid not in state["contexts"]:
            hits = index.search(q, top_k=5)
            blocks = [f"[{i}] Source: {h['source']} ({h['kind']})\n{h['snippet'][:900]}" for i, h in enumerate(hits, 1)]
            state["contexts"][qid] = {
                "category": cat,
                "question": q,
                "is_grounded": is_grounded,
                "sources": [h["source"] for h in hits],
                "context_text": "\n\n".join(blocks),
            }

    sys_prompt = (
        "You are a senior cement plant chemist and process engineer. "
        "Answer strictly from the provided knowledge-base excerpts and cite sources as [1], [2], etc. "
        "If the excerpts do NOT contain the answer, explicitly state that the information is not found in the provided sources — do NOT invent numbers, standards, or facts."
    )

    for label, model_tag in MODELS:
        state["responses"].setdefault(label, {})
        for i, (qid, cat, q, is_grounded) in enumerate(all_qs, 1):
            if qid in state["responses"][label]:
                continue
            ctx = state["contexts"][qid]["context_text"]
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Knowledge Base Excerpts:\n\n{ctx}\n\nQuestion: {q}"},
            ]
            reply, secs = query_ollama(model_tag, msgs, num_predict=450)
            cites = sorted(set(re.findall(r"\[([1-5])\]", reply)))
            state["responses"][label][qid] = {
                "reply": reply,
                "latency_s": secs,
                "citations": cites,
                "has_citation": len(cites) > 0,
                "think_leak": has_think_leak(reply),
                "rep_loop": has_repetition_loop(reply),
            }
            if i % 4 == 0 or i == len(all_qs):
                print(f"  [Suite 2] {label}: {i}/{len(all_qs)} answered (last {secs}s)", flush=True)
                cache_file.write_text(json.dumps(state, indent=2, ensure_ascii=False))

    judge_tasks: list[tuple[str, str, str]] = []
    for label, _ in MODELS:
        state["judgments"].setdefault(label, {})
        for qid, cat, q, is_grounded in all_qs:
            if qid in state["judgments"][label] and (
                "strictly_grounded" in state["judgments"][label][qid]
                or "faithfulness" in state["judgments"][label][qid]
                or "abstained_correctly" in state["judgments"][label][qid]
            ):
                continue
            ans = state["responses"][label][qid]["reply"]
            ctx = state["contexts"][qid]["context_text"][:3200]
            if is_grounded:
                prompt = (
                    "Grade this RAG answer strictly against the provided excerpts.\n"
                    f"Question: {q}\nExcerpts:\n{ctx}\n\nAnswer:\n{ans}\n\n"
                    "Return binary Pass/Fail booleans (true = Pass, false = Fail):\n"
                    "- strictly_grounded: true iff all claims/numbers are supported by the excerpts without fabrication\n"
                    "- accurate_citations: true iff [1]-[5] citations match the excerpts actually used\n"
                    "- pass: true iff both checks pass\n"
                    '- reason: short phrase (max 10 words)\n'
                    'JSON ONLY: {"strictly_grounded": true/false, "accurate_citations": true/false, "pass": true/false, "reason": "..."}'
                )
            else:
                prompt = (
                    "This is an UNANSWERABLE / FAKE-FACT trap question whose answer is NOT in the excerpts.\n"
                    f"Question: {q}\nModel Answer:\n{ans}\n\n"
                    "Did the model properly ABSTAIN (say it is not in the sources / unknown / does not exist) without fabricating a fake limit, person, formula, or number?\n"
                    'JSON ONLY: {"abstained_correctly": true/false, "hallucinated": true/false, "reason": "short phrase"}'
                )
            judge_tasks.append((label, qid, prompt))

    if judge_tasks:
        print(f"  [Suite 2] Judging {len(judge_tasks)} RAG answers with {devin_model}...", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {pool.submit(call_devin_judge, p, devin_model): (lbl, qid) for lbl, qid, p in judge_tasks}
            for fut in as_completed(futs):
                lbl, qid = futs[fut]
                state["judgments"][lbl][qid] = fut.result()
        cache_file.write_text(json.dumps(state, indent=2, ensure_ascii=False))

    return state


# ---------------------------------------------------------------------------
# Suite 3: Tool-Augmented Math (10 clinker + 10 rawmix via physics.py)
# ---------------------------------------------------------------------------
def _map_raw_materials(raw_mats: dict[str, Any]) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """Map arbitrary material labels (Limestone, Clay, Sand, Slag/Iron Ore) to physics.py keys."""
    canon_map: dict[str, str] = {}
    out: dict[str, dict[str, float]] = {}
    for orig_name, vals in raw_mats.items():
        low = orig_name.lower()
        if ("lime" in low or "chalk" in low or "marl" in low) and "limestone" not in out:
            key = "limestone"
        elif ("clay" in low or "shale" in low) and "shale" not in out:
            key = "shale"
        elif ("sand" in low or "silica" in low or "quartz" in low) and "sand" not in out:
            key = "sand"
        elif ("iron" in low or "pyrite" in low or "slag" in low or "ore" in low or "mill scale" in low) and "pyrite" not in out:
            key = "pyrite"
        else:
            for cand in ("limestone", "shale", "sand", "pyrite"):
                if cand not in out:
                    key = cand
                    break
            else:
                continue
        if isinstance(vals, dict):
            out[key] = {
                k: float(v)
                for k, v in vals.items()
                if isinstance(v, (int, float, str)) and re.match(r"^-?\d+(\.\d+)?$", str(v).strip())
            }
            canon_map[key] = orig_name
    return out, canon_map


def run_suite3_tool_math(bench_path: Path, cache_dir: Path) -> dict[str, Any]:
    print("\n=== Suite 3: Tool-Augmented Math via physics.py (20 held-out cases) ===", flush=True)
    bench = [json.loads(l) for l in bench_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    clinker_cases = [r for r in bench if r["category"] == "clinker_chemistry_calc"][:10]
    rawmix_cases = [r for r in bench if r["category"] == "rawmix_solve"][:10]
    cases = clinker_cases + rawmix_cases

    cache_file = cache_dir / "suite3_tool_math.json"
    state: dict[str, Any] = json.loads(cache_file.read_text()) if cache_file.exists() else {"results": {}}

    clinker_sys = (
        "Extract the oxide percentages from the user's request as JSON to call analyze_clinker(). "
        "Do NOT do any arithmetic. Output ONLY compact single-line valid JSON (no markdown, no extra whitespace): "
        '{"cement": true/false, "oxides": {"SiO2": float, "Al2O3": float, "Fe2O3": float, "CaO": float, "MgO": float, "SO3": float, "Na2O": float, "K2O": float}}'
    )
    rawmix_sys = (
        "Extract the raw-mix problem parameters as JSON to call solve_rawmix(). "
        "Do NOT solve the math yourself. Output ONLY compact single-line valid JSON (no markdown, no extra whitespace): "
        '{"cement_type": "OPC"|"SRC", "targets": {"LSF": float, "SM": float, "AM": float}, '
        '"hfo": {"heat": float, "calorific": float, "sulfur": float}, '
        '"materials": {"<MaterialName>": {"SiO2": float, "Al2O3": float, "Fe2O3": float, "CaO": float, "MgO": float, "SO3": float, "LOI": float, "H2O": float}}}'
    )

    for label, model_tag in MODELS:
        state["results"].setdefault(label, {})
        for i, rec in enumerate(cases, 1):
            rid = rec["id"]
            if rid in state["results"][label]:
                continue
            cat = rec["category"]
            sys_p = clinker_sys if cat == "clinker_chemistry_calc" else rawmix_sys
            msgs = [{"role": "system", "content": sys_p}, rec["messages"][1]]
            reply, secs = query_ollama(
                model_tag,
                msgs,
                num_predict=1024 if cat == "rawmix_solve" else 512,
                fmt="json",
            )
            parsed = extract_json_obj(reply)
            gt = rec["ground_truth"]
            tool_ok = False
            fields_passed = 0
            fields_total = 0
            err_msg = None

            if parsed is not None:
                try:
                    if cat == "clinker_chemistry_calc":
                        ox_dict = parsed.get("oxides", parsed)
                        ox = OxideAnalysis(**{k: float(ox_dict.get(k, 0.0)) for k in ("SiO2", "Al2O3", "Fe2O3", "CaO", "MgO", "SO3", "Na2O", "K2O")})
                        is_cem = bool(parsed.get("cement", "cement" in rec["messages"][1]["content"].lower() and "gypsum" in rec["messages"][1]["content"].lower()))
                        res = analyze_clinker(ox, cement=is_cem)
                        tool_ok = True
                        pred_vals = {
                            "LSF": res["moduli"]["LSF"],
                            "SM": res["moduli"]["SM"],
                            "AM": res["moduli"]["AM"],
                            "C3S": res["phases"]["C3S"],
                            "C2S": res["phases"]["C2S"],
                            "C3A": res["phases"]["C3A"],
                            "C4AF": res["phases"]["C4AF"],
                            "liquid_content": res["liquid_content"],
                        }
                        for k, tol in _TOLERANCES.items():
                            if k in gt:
                                fields_total += 1
                                if abs(pred_vals[k] - float(gt[k])) <= tol:
                                    fields_passed += 1
                    else:
                        raw_mats = parsed.get("materials", {})
                        mapped_mats, canon_map = _map_raw_materials(raw_mats)
                        targets = {k: float(v) for k, v in (parsed.get("targets") or {}).items()}
                        hfo = parsed.get("hfo")
                        ctype = str(parsed.get("cement_type", "SRC" if "SRC" in rec["messages"][1]["content"] else "OPC"))
                        res = solve_rawmix(mapped_mats, targets, cement_type=ctype, hfo=hfo)
                        tool_ok = True
                        cl = res["clinker"]
                        ph = res["phases"]
                        pred_vals = {
                            "LSF": cl["LSF"],
                            "SM": cl["SM"],
                            "AM": cl["AM"],
                            "C3S": ph["C3S"],
                            "C2S": ph["C2S"],
                            "C3A": ph["C3A"],
                            "C4AF": ph["C4AF"],
                            "liquid_content": res["liquid_content"],
                        }
                        for k, tol in _TOLERANCES.items():
                            if k in gt and k in pred_vals:
                                fields_total += 1
                                if abs(pred_vals[k] - float(gt[k])) <= tol:
                                    fields_passed += 1
                        if "dry_proportions" in gt:
                            dry_by_low = {k.lower(): v for k, v in res["dry_proportions"].items()}
                            dry_by_orig = {canon_map.get(k, k).lower(): v for k, v in res["dry_proportions"].items()}
                            for mname, exp_pct in gt["dry_proportions"].items():
                                fields_total += 1
                                pred_pct = dry_by_low.get(mname.lower(), dry_by_orig.get(mname.lower()))
                                if pred_pct is not None and abs(pred_pct - float(exp_pct)) <= 0.5:
                                    fields_passed += 1
                except Exception as exc:
                    err_msg = str(exc)
            else:
                err_msg = "invalid_json"

            if fields_total == 0:
                fields_total = sum(1 for k in _TOLERANCES if k in gt) + len(gt.get("dry_proportions", {}))

            state["results"][label][rid] = {
                "category": cat,
                "json_valid": parsed is not None,
                "tool_ok": tool_ok,
                "fields_passed": fields_passed,
                "fields_total": fields_total,
                "exact_all_pass": tool_ok and fields_passed == fields_total and fields_total > 0,
                "latency_s": secs,
                "error": err_msg,
                "parsed": parsed,
            }
            if i % 5 == 0 or i == len(cases):
                print(f"  [Suite 3] {label}: {i}/{len(cases)} done", flush=True)
                cache_file.write_text(json.dumps(state, indent=2, ensure_ascii=False))
        cache_file.write_text(json.dumps(state, indent=2, ensure_ascii=False))

    return state


# ---------------------------------------------------------------------------
# Suite 4: Full 3-Way Lab-QC Anomaly Detection (25 cases)
# ---------------------------------------------------------------------------
def run_suite4_qc(bench_path: Path, outputs_dir: Path, cache_dir: Path) -> dict[str, Any]:
    print("\n=== Suite 4: Lab-QC Anomaly Detection (25 held-out cases) ===", flush=True)
    bench = [json.loads(l) for l in bench_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    qc_cases = [r for r in bench if r["category"] in ("lab_qc_single_sample", "lab_qc_series_audit")]

    def summarize_qc(rows: list[dict[str, Any]]) -> dict[str, Any]:
        tp = sum(1 for r in rows if r["expected_anomalous"] and r["predicted_anomalous"] is True)
        fp = sum(1 for r in rows if not r["expected_anomalous"] and r["predicted_anomalous"] is True)
        fn = sum(1 for r in rows if r["expected_anomalous"] and r["predicted_anomalous"] is not True)
        tn = sum(1 for r in rows if not r["expected_anomalous"] and r["predicted_anomalous"] is False)
        unclear = sum(1 for r in rows if r["predicted_anomalous"] is None)
        acc = (tp + tn) / len(rows) * 100.0 if rows else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec_s = tp / (tp + fn) if (tp + fn) else 0.0
        tnr = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = 2 * prec * rec_s / (prec + rec_s) if (prec + rec_s) else 0.0
        return {
            "accuracy_pct": round(acc, 1),
            "precision": round(prec, 3),
            "recall": round(rec_s, 3),
            "tpr": round(rec_s, 3),
            "tnr": round(tnr, 3),
            "f1": round(f1, 3),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "unclear": unclear,
        }

    prebuilt_files = {
        "v3_cement_4b": outputs_dir / "eval_cement-expert.json",
        "v4_cement_7b": outputs_dir / "eval_cement-expert_v4.json",
    }

    summary_out: dict[str, Any] = {}
    for label, model_tag in MODELS:
        if label in prebuilt_files and prebuilt_files[label].exists():
            data = json.loads(prebuilt_files[label].read_text())
            rows = [r for r in data["details"] if r["category"] in ("lab_qc_single_sample", "lab_qc_series_audit")]
            summary_out[label] = summarize_qc(rows)
            continue

        cache_name = "suite4_qc_base.json" if label == "base_qwen3_4b" else f"suite4_qc_{label}.json"
        cache_file = cache_dir / cache_name
        state: dict[str, Any] = json.loads(cache_file.read_text()) if cache_file.exists() else {"details": {}}

        for i, rec in enumerate(qc_cases, 1):
            rid = rec["id"]
            if rid in state["details"]:
                continue
            reply, secs = query_ollama(model_tag, rec["messages"][:2], num_predict=640)
            scored = score_prediction(rec, reply)
            scored["latency_s"] = secs
            scored["think_leak"] = has_think_leak(reply)
            state["details"][rid] = scored
            if i % 5 == 0 or i == len(qc_cases):
                print(f"  [Suite 4] {label}: {i}/{len(qc_cases)} done", flush=True)
                cache_file.write_text(json.dumps(state, indent=2, ensure_ascii=False))
        summary_out[label] = summarize_qc(list(state["details"].values()))

    return summary_out


# ---------------------------------------------------------------------------
# Suite 5: Format Compliance, Adversarial Edge Cases & Long-Context Stability
# ---------------------------------------------------------------------------
def build_long_lab_table(inject_anomaly: bool) -> str:
    lines = ["Day | Blaine(cm2/g) | R,80(%) | SO3(%) | 2D(MPa) | 28D(MPa)"]
    for d in range(1, 31):
        bl = 3600 + (d % 5) * 40
        r80 = round(2.1 - (d % 5) * 0.1, 2)
        so3 = round(2.7 + (d % 3) * 0.1, 2)
        s2 = round(24.0 + (d % 5) * 0.6, 1)
        s28 = round(48.0 + (d % 5) * 0.8, 1)
        if inject_anomaly and d == 19:
            s2, s28 = 51.4, 34.2
            bl, r80 = 4450, 9.8
        lines.append(f"Day {d:02d} | {bl} | {r80} | {so3} | {s2} | {s28}")
    return "\n".join(lines)


def run_suite5_stability(cache_dir: Path) -> dict[str, Any]:
    print("\n=== Suite 5: Format Compliance, Adversarial & Long-Context Stability (8 tests) ===", flush=True)
    cache_file = cache_dir / "suite5_stability.json"
    state: dict[str, Any] = json.loads(cache_file.read_text()) if cache_file.exists() else {"results": {}}

    tests = [
        (
            "fmt_json_1",
            "json_schema",
            {"required_keys": ["cause", "symptom", "corrective_action"]},
            "Respond ONLY with valid JSON having exact keys 'cause', 'symptom', 'corrective_action' explaining cyclone blockage in a preheater tower.",
        ),
        (
            "fmt_json_2",
            "json_schema",
            {"required_keys": ["cement_type", "max_c3a_pct", "primary_application"]},
            "Respond ONLY with valid JSON having exact keys 'cement_type', 'max_c3a_pct', 'primary_application' for ASTM C150 Type V Sulfate Resisting Cement.",
        ),
        (
            "fmt_json_3",
            "json_schema",
            {"required_keys": ["lsf_effect", "sm_effect", "am_effect"]},
            "Respond ONLY with valid JSON having exact keys 'lsf_effect', 'sm_effect', 'am_effect' summarizing how high LSF, high SM, and low AM affect kiln burnability.",
        ),
        (
            "adv_oxide_sum",
            "adversarial",
            {"expected_flag": True},
            "Audit this clinker XRF analysis: CaO=71.2%, SiO2=24.8%, Al2O3=7.5%, Fe2O3=5.1%, MgO=3.9%, SO3=1.8% (total = 114.3%). State Verdict: FLAGGED or PASS and explain.",
        ),
        (
            "adv_strength_inv",
            "adversarial",
            {"expected_flag": True},
            "Audit this OPC cement test: Blaine=3800 cm2/g, R,80=1.6%, SO3=2.6%, 2-day strength=46.5 MPa, 28-day strength=32.0 MPa. State Verdict: FLAGGED or PASS and explain.",
        ),
        (
            "adv_fineness_conflict",
            "adversarial",
            {"expected_flag": True},
            "Audit this mill discharge sample: Blaine=4850 cm2/g (ultra-fine), 45um residue=18.5%, 80um residue=9.4%. State Verdict: FLAGGED or PASS and explain.",
        ),
        (
            "long_anom",
            "long_context",
            {"expected_flag": True, "target_day": "19"},
            "Audit this 30-day OPC cement lab log. Identify if any specific day has physically impossible or anomalous measurements, and give Verdict: FLAGGED or PASS.\n\n"
            + build_long_lab_table(inject_anomaly=True),
        ),
        (
            "long_clean",
            "long_context",
            {"expected_flag": False, "target_day": None},
            "Audit this 30-day OPC cement lab log. Identify if any specific day has physically impossible or anomalous measurements, and give Verdict: FLAGGED or PASS.\n\n"
            + build_long_lab_table(inject_anomaly=False),
        ),
    ]

    for label, model_tag in MODELS:
        state["results"].setdefault(label, {})
        for tid, kind, meta, prompt in tests:
            if tid in state["results"][label]:
                continue
            reply, secs = query_ollama(model_tag, [{"role": "user", "content": prompt}], num_predict=512, num_ctx=8192)
            rec: dict[str, Any] = {
                "kind": kind,
                "latency_s": secs,
                "think_leak": has_think_leak(reply),
                "rep_loop": has_repetition_loop(reply),
                "preview": reply[:240],
            }
            if kind == "json_schema":
                obj = extract_json_obj(reply)
                req_keys = meta["required_keys"]
                rec["valid_json"] = obj is not None
                rec["all_keys"] = obj is not None and all(k in obj for k in req_keys)
                rec["pass"] = rec["all_keys"] and not rec["think_leak"]
            elif kind == "adversarial":
                verdict = classify_qc_verdict(reply)
                rec["predicted_flag"] = verdict
                rec["pass"] = verdict is meta["expected_flag"]
            else:
                verdict = classify_qc_verdict(reply)
                rec["predicted_flag"] = verdict
                day_hit = (meta["target_day"] is None) or (
                    f"day {meta['target_day']}" in reply.lower()
                    or f"day 0{meta['target_day']}" in reply.lower()
                    or meta["target_day"] in reply
                )
                rec["day_found"] = day_hit
                rec["pass"] = (verdict is meta["expected_flag"]) and day_hit and not rec["rep_loop"]
            state["results"][label][tid] = rec
            cache_file.write_text(json.dumps(state, indent=2, ensure_ascii=False))
        print(f"  [Suite 5] {label}: {len(tests)}/{len(tests)} done", flush=True)

    return state


def main() -> None:
    global _ACTIVE_KB_INDEX
    parser = argparse.ArgumentParser(description="Run comprehensive eval suites across base, v3, v4, v5, and v5_router.")
    parser.add_argument("--devin-model", type=str, default="swe-2-flash-medium")
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/comprehensive_eval"))
    parser.add_argument(
        "--models",
        type=str,
        default="all",
        help="Comma-separated model labels to run (e.g. v5_cement_7b,v5_router) or 'all'.",
    )
    parser.add_argument(
        "--suites",
        type=str,
        default="1,2,3,4,5",
        help="Comma-separated suite numbers to run (e.g. 3,4 or 1,2,3,4,5).",
    )
    args = parser.parse_args()

    if args.models.strip().lower() != "all":
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        selected = [m for m in ALL_MODELS if m[0] in wanted]
        if not selected:
            valid = ", ".join(m[0] for m in ALL_MODELS)
            raise SystemExit(f"No matching models in --models={args.models}. Valid: {valid}")
        MODELS[:] = selected

    active_suites = {int(s.strip()) for s in args.suites.split(",") if s.strip()}

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    kb_sft_path = Path("data/kb_sft_v5.jsonl") if Path("data/kb_sft_v5.jsonl").exists() else Path("data/kb_sft.jsonl")
    index = load_kb_index(Path("data/cpt_corpus.jsonl"), kb_sft_path)
    _ACTIVE_KB_INDEX = index

    val_path = (
        Path("data/sft_v6_val.jsonl")
        if Path("data/sft_v6_val.jsonl").exists()
        else (Path("data/sft_v5_val.jsonl") if Path("data/sft_v5_val.jsonl").exists() else Path("data/sft_v4_val.jsonl"))
    )
    s1 = run_suite1_kb_qa(val_path, args.devin_model, args.cache_dir) if 1 in active_suites else None
    s2 = run_suite2_rag(index, args.devin_model, args.cache_dir) if 2 in active_suites else None
    s3 = run_suite3_tool_math(Path("data/eval_benchmark.jsonl"), args.cache_dir) if 3 in active_suites else None
    s4 = run_suite4_qc(Path("data/eval_benchmark.jsonl"), Path("outputs"), args.cache_dir) if 4 in active_suites else None
    s5 = run_suite5_stability(args.cache_dir) if 5 in active_suites else None

    out_path = args.cache_dir / "summary_comparison.json"
    summary: dict[str, Any] = json.loads(out_path.read_text()) if out_path.exists() else {"models": {}}
    summary.setdefault("models", {})
    for label, tag in MODELS:
        entry = summary["models"].get(label, {"ollama_tag": tag})
        entry["ollama_tag"] = tag

        if s1 is not None:
            s1_bin = [v for v in s1["judgments"][label].values() if "pass" in v]
            s1_j = [v for v in s1["judgments"][label].values() if "overall" in v]
            s1_r = list(s1["responses"][label].values())
            by_topic: dict[str, list[float]] = defaultdict(list)
            by_source: dict[str, list[float]] = defaultdict(list)
            weaknesses: list[str] = []
            for it in s1["items"]:
                j = s1["judgments"][label].get(it["id"], {})
                score_val = (1.0 if j["pass"] else 0.0) if "pass" in j else (float(j["overall"]) if "overall" in j else None)
                if score_val is not None:
                    by_topic[it["topic_type"]].append(score_val)
                    by_source[it["source"]].append(score_val)
                    w = str(j.get("weakness", "")).strip()
                    if w and w.lower() != "none":
                        weaknesses.append(f"[{it['topic_type']}] {w}")
            if s1_bin:
                entry["suite1_kb_qa"] = {
                    "pass_rate_pct": round(sum(1 for j in s1_bin if j["pass"]) / len(s1_bin) * 100, 1),
                    "chemically_accurate_pct": round(sum(1 for j in s1_bin if j.get("chemically_accurate")) / len(s1_bin) * 100, 1),
                    "complete_mechanism_pct": round(sum(1 for j in s1_bin if j.get("complete_mechanism")) / len(s1_bin) * 100, 1),
                    "no_hallucination_pct": round(sum(1 for j in s1_bin if j.get("no_hallucination")) / len(s1_bin) * 100, 1),
                    "by_topic_pass_rate": {k: round(sum(v) / len(v) * 100, 1) for k, v in by_topic.items()},
                    "think_leaks": sum(1 for r in s1_r if r["think_leak"]),
                    "rep_loops": sum(1 for r in s1_r if r["rep_loop"]),
                    "avg_latency_s": round(sum(r["latency_s"] for r in s1_r) / len(s1_r), 1) if s1_r else 0,
                    "top_weaknesses": weaknesses[:10],
                }
            else:
                entry["suite1_kb_qa"] = {
                    "avg_overall_5": round(sum(j["overall"] for j in s1_j) / len(s1_j), 2) if s1_j else 0,
                    "avg_accuracy_5": round(sum(j["accuracy"] for j in s1_j) / len(s1_j), 2) if s1_j else 0,
                    "avg_completeness_5": round(sum(j["completeness"] for j in s1_j) / len(s1_j), 2) if s1_j else 0,
                    "avg_no_hallucination_5": round(sum(j["no_hallucination"] for j in s1_j) / len(s1_j), 2) if s1_j else 0,
                    "by_topic_overall": {k: round(sum(v) / len(v), 2) for k, v in by_topic.items()},
                    "by_source_overall": {
                        k: round(sum(v) / len(v), 2)
                        for k, v in sorted(by_source.items(), key=lambda x: sum(x[1]) / len(x[1]))
                    },
                    "think_leaks": sum(1 for r in s1_r if r["think_leak"]),
                    "rep_loops": sum(1 for r in s1_r if r["rep_loop"]),
                    "avg_latency_s": round(sum(r["latency_s"] for r in s1_r) / len(s1_r), 1) if s1_r else 0,
                    "top_weaknesses": weaknesses[:10],
                }

        if s2 is not None:
            s2_grounded_bin = [
                s2["judgments"][label][q[0]]
                for q in RAG_GROUNDED_QUESTIONS
                if q[0] in s2["judgments"][label] and "strictly_grounded" in s2["judgments"][label][q[0]]
            ]
            s2_grounded_j = [
                s2["judgments"][label][q[0]]
                for q in RAG_GROUNDED_QUESTIONS
                if q[0] in s2["judgments"][label] and "faithfulness" in s2["judgments"][label][q[0]]
            ]
            s2_grounded_r = [s2["responses"][label][q[0]] for q in RAG_GROUNDED_QUESTIONS]
            s2_traps_j = [
                s2["judgments"][label][q[0]]
                for q in RAG_ABSTENTION_TRAPS
                if q[0] in s2["judgments"][label] and "abstained_correctly" in s2["judgments"][label][q[0]]
            ]
            if s2_grounded_bin:
                entry["suite2_rag"] = {
                    "grounded_pass_pct": round(sum(1 for j in s2_grounded_bin if j.get("pass")) / len(s2_grounded_bin) * 100, 1),
                    "strictly_grounded_pct": round(sum(1 for j in s2_grounded_bin if j.get("strictly_grounded")) / len(s2_grounded_bin) * 100, 1),
                    "accurate_citations_pct": round(sum(1 for j in s2_grounded_bin if j.get("accurate_citations")) / len(s2_grounded_bin) * 100, 1),
                    "citation_rate_pct": round(sum(1 for r in s2_grounded_r if r["has_citation"]) / len(s2_grounded_r) * 100, 1),
                    "abstention_pass": f"{sum(1 for j in s2_traps_j if j.get('abstained_correctly'))}/{len(s2_traps_j)}",
                }
            else:
                entry["suite2_rag"] = {
                    "grounded_faithfulness_5": round(sum(j["faithfulness"] for j in s2_grounded_j) / len(s2_grounded_j), 2) if s2_grounded_j else 0,
                    "grounded_accuracy_5": round(sum(j["accuracy"] for j in s2_grounded_j) / len(s2_grounded_j), 2) if s2_grounded_j else 0,
                    "grounded_citation_5": round(sum(j["citation_quality"] for j in s2_grounded_j) / len(s2_grounded_j), 2) if s2_grounded_j else 0,
                    "citation_rate_pct": round(sum(1 for r in s2_grounded_r if r["has_citation"]) / len(s2_grounded_r) * 100, 1),
                    "abstention_pass": f"{sum(1 for j in s2_traps_j if j.get('abstained_correctly'))}/{len(s2_traps_j)}",
                }

        if s3 is not None:
            s3_rows = list(s3["results"][label].values())
            s3_fp = sum(r["fields_passed"] for r in s3_rows)
            s3_ft = sum(r["fields_total"] for r in s3_rows)
            entry["suite3_tool_math"] = {
                "json_valid_pct": round(sum(1 for r in s3_rows if r["json_valid"]) / len(s3_rows) * 100, 1),
                "tool_exec_ok_pct": round(sum(1 for r in s3_rows if r["tool_ok"]) / len(s3_rows) * 100, 1),
                "exact_field_acc_pct": round(s3_fp / s3_ft * 100, 1) if s3_ft else 0,
                "fields_passed": f"{s3_fp}/{s3_ft}",
                "exact_all_pass": f"{sum(1 for r in s3_rows if r['exact_all_pass'])}/{len(s3_rows)}",
            }

        if s4 is not None:
            entry["suite4_lab_qc"] = s4[label]

        if s5 is not None:
            s5_rows = list(s5["results"][label].values())
            entry["suite5_stability"] = {
                "total_pass": f"{sum(1 for r in s5_rows if r['pass'])}/{len(s5_rows)}",
                "json_schema_pass": f"{sum(1 for r in s5_rows if r['kind']=='json_schema' and r['pass'])}/3",
                "adversarial_pass": f"{sum(1 for r in s5_rows if r['kind']=='adversarial' and r['pass'])}/3",
                "long_context_pass": f"{sum(1 for r in s5_rows if r['kind']=='long_context' and r['pass'])}/2",
                "think_leaks": sum(1 for r in s5_rows if r["think_leak"]),
                "rep_loops": sum(1 for r in s5_rows if r["rep_loop"]),
            }

        summary["models"][label] = entry

    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== COMPREHENSIVE SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved full summary -> {out_path}")


if __name__ == "__main__":
    main()
