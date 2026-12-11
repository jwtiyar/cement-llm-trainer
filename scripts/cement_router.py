#!/usr/bin/env python3
"""Automated Cement Engineering Router: physics.py + ask_rag.py + cement-expert (Ollama).

For any user question:
1. Detects oxide/lab-QC parameters and runs exact calculations via `physics.py`
   (`analyze_clinker` or `audit_lab_sample`, plus optional LLM JSON extraction for `solve_rawmix`).
2. Retrieves the top matching handbook/ASTM/BS EN excerpts via `ask_rag.py` (`load_kb_index`).
3. Feeds both verified physics results and retrieved excerpts to `cement-expert` in Ollama
   so answers never rely on raw LLM mental math or memorized standard limits.
"""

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
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ask_rag import BM25Index, load_kb_index
from cement_llm_trainer.physics import OxideAnalysis, analyze_clinker, audit_lab_sample, solve_rawmix

_NUM = r"([+-]?\d+(?:\.\d+)?)"
_FIELD_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("CaO", re.compile(rf"\bCaO\s*[:=]\s*{_NUM}\s*%?", re.I)),
    ("SiO2", re.compile(rf"\bSiO2\s*[:=]\s*{_NUM}\s*%?", re.I)),
    ("Al2O3", re.compile(rf"\bAl2O3\s*[:=]\s*{_NUM}\s*%?", re.I)),
    ("Fe2O3", re.compile(rf"\bFe2O3\s*[:=]\s*{_NUM}\s*%?", re.I)),
    ("MgO", re.compile(rf"\bMgO\s*[:=]\s*{_NUM}\s*%?", re.I)),
    ("SO3", re.compile(rf"\bSO3\s*[:=]\s*{_NUM}\s*%?", re.I)),
    ("Na2O", re.compile(rf"\bNa2O\s*[:=]\s*{_NUM}\s*%?", re.I)),
    ("K2O", re.compile(rf"\bK2O\s*[:=]\s*{_NUM}\s*%?", re.I)),
    ("LOI", re.compile(rf"\bLOI\s*[:=]\s*{_NUM}\s*%?", re.I)),
    ("Blaine", re.compile(rf"\bBlaine\s*[:=]\s*{_NUM}", re.I)),
    ("R80", re.compile(rf"(?:%?\s*R\s*,?\s*80|R80)\s*[:=]\s*{_NUM}\s*%?", re.I)),
    ("Strength_2D", re.compile(rf"\b(?:2D|2[- ]day(?:\s+strength)?)\s*[:=]\s*{_NUM}", re.I)),
    ("Strength_28D", re.compile(rf"\b(?:28D|28[- ]day(?:\s+strength)?)\s*[:=]\s*{_NUM}", re.I)),
]


def extract_lab_fields(text: str) -> dict[str, float]:
    """Extract oxide percentages and physical/strength lab values from free text."""
    extracted: dict[str, float] = {}
    for key, pat in _FIELD_PATTERNS:
        m = pat.search(text)
        if m:
            extracted[key] = float(m.group(1))
    return extracted


def _is_rawmix_request(text: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in ("raw mix", "rawmix", "raw meal", "proportion")) and any(
        tok in low for tok in ("limestone", "clay", "sand", "iron")
    )


def _ollama_chat(
    messages: list[dict[str, str]],
    *,
    model: str = "cement-expert:v5",
    base_url: str = "http://127.0.0.1:11434",
    temperature: float = 0.1,
    num_predict: int = 1024,
    num_ctx: int = 8192,
    timeout: int = 600,
    fmt: str | dict[str, Any] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "repeat_penalty": 1.15,
            "num_predict": num_predict,
            "num_ctx": num_ctx,
        },
    }
    if fmt is not None:
        payload["format"] = fmt
    if any(tok in model.lower() for tok in ("qwen3", ":v7", ":v6", ":v3")):
        payload["think"] = False
    url = f"{base_url.rstrip('/')}/api/chat"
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
    return str(data.get("message", {}).get("content", "")).strip()


def run_physics_for_query(
    question: str,
    *,
    model: str = "cement-expert:v5",
    base_url: str = "http://127.0.0.1:11434",
    timeout: int = 600,
) -> dict[str, Any] | None:
    """Run exact `physics.py` calculations when oxides, lab QC fields, or raw-mix inputs exist."""
    fields = extract_lab_fields(question)
    has_4_oxides = all(k in fields for k in ("CaO", "SiO2", "Al2O3", "Fe2O3"))
    is_audit = any(k in fields for k in ("Blaine", "R80", "Strength_2D", "Strength_28D", "LOI")) or (
        "audit" in question.lower()
    )

    if has_4_oxides and is_audit:
        sample: dict[str, Any] = dict(fields)
        low = question.lower()
        sample["is_cement"] = ("clinker" not in low) or ("cement" in low) or ("opc" in low)
        if "src" in low:
            sample["Cement_Type"] = "SRC"
        return {"tool": "audit_lab_sample", "input": sample, "result": audit_lab_sample(sample)}

    if has_4_oxides:
        ox = OxideAnalysis(
            SiO2=fields["SiO2"],
            Al2O3=fields["Al2O3"],
            Fe2O3=fields["Fe2O3"],
            CaO=fields["CaO"],
            MgO=fields.get("MgO", 0.0),
            SO3=fields.get("SO3", 0.0),
            Na2O=fields.get("Na2O", 0.0),
            K2O=fields.get("K2O", 0.0),
        )
        low = question.lower()
        is_cement = ("cement" in low) and ("clinker" not in low)
        return {
            "tool": "analyze_clinker",
            "input": {**fields, "cement": is_cement},
            "result": analyze_clinker(ox, cement=is_cement),
        }

    if _is_rawmix_request(question):
        extract_prompt = (
            "Extract ONLY a compact single-line JSON object (no prose, no markdown) for `solve_rawmix` with keys:\n"
            '  "materials": {name: {"CaO":..,"SiO2":..,"Al2O3":..,"Fe2O3":..,"LOI":..}},\n'
            '  "targets": {"LSF":..,"SM":..,"AM":..}\n'
            f"Text:\n{question}"
        )
        raw = _ollama_chat(
            [{"role": "user", "content": extract_prompt}],
            model=model,
            base_url=base_url,
            temperature=0.0,
            num_predict=1024,
            num_ctx=4096,
            timeout=timeout,
            fmt="json",
        )
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                args = json.loads(m.group(0))
                res = solve_rawmix(args["materials"], args.get("targets", {}))
                return {"tool": "solve_rawmix", "input": args, "result": res}
            except Exception as exc:
                return {"tool": "solve_rawmix", "error": str(exc)}

    return None


STANDARDS_TABLE: dict[str, dict[str, Any]] = {
    "ASTM C150": {
        "title": "ASTM C150 Standard Specification for Portland Cement",
        "types": {
            "Type I": {"description": "General purpose", "MgO_max_pct": 6.0, "LOI_max_pct": 3.0, "IR_max_pct": 0.75, "SO3_max_pct_C3A_le_8": 3.0, "SO3_max_pct_C3A_gt_8": 3.5},
            "Type II": {"description": "Moderate sulfate resistance / moderate heat", "C3A_max_pct": 8.0, "Al2O3_max_pct": 6.0, "Fe2O3_max_pct": 6.0, "MgO_max_pct": 6.0, "LOI_max_pct": 3.0, "SO3_max_pct": 3.0},
            "Type III": {"description": "High early strength", "C3A_max_pct": 15.0, "MgO_max_pct": 6.0, "LOI_max_pct": 3.0, "SO3_max_pct_C3A_le_8": 3.5, "SO3_max_pct_C3A_gt_8": 4.5},
            "Type IV": {"description": "Low heat of hydration", "C3S_max_pct": 35.0, "C2S_min_pct": 40.0, "C3A_max_pct": 7.0, "MgO_max_pct": 6.0, "LOI_max_pct": 2.5, "SO3_max_pct": 2.3},
            "Type V": {"description": "High sulfate resistance", "C3A_max_pct": 5.0, "C4AF_plus_2C3A_max_pct": 25.0, "MgO_max_pct": 6.0, "LOI_max_pct": 3.0, "SO3_max_pct": 2.3},
        },
        "optional_low_alkali_Na2Oeq_max_pct": 0.60,
    },
    "BS EN 197-1": {
        "title": "BS EN 197-1 Common Cements (Table 1 Composition by Mass of Main Constituents)",
        "clinker_limits_pct": {
            "CEM I": "95-100% Portland cement clinker (0-5% minor additional constituents)",
            "CEM II/A": "80-94% clinker (6-20% secondary constituent; exception CEM II/A-D silica fume is 90-94% clinker, 6-10% D)",
            "CEM II/B": "65-79% clinker (21-35% secondary constituent)",
            "CEM III/A": "35-64% clinker (36-65% blastfurnace slag S)",
            "CEM III/B": "20-34% clinker (66-80% blastfurnace slag S)",
            "CEM III/C": "5-19% clinker (81-95% blastfurnace slag S)",
            "CEM IV/A": "65-89% clinker (11-35% pozzolanic D/P/Q/V/W)",
            "CEM IV/B": "45-64% clinker (36-55% pozzolanic D/P/Q/V/W)",
            "CEM V/A": "40-64% clinker (18-30% S + 18-30% P/Q/V)",
            "CEM V/B": "20-38% clinker (31-49% S + 31-49% P/Q/V)",
        },
        "chemical_limits_pct": {
            "LOI_max_CEM_I_III": 5.0,
            "IR_max_CEM_I_III": 5.0,
            "SO3_max_32.5_42.5N": 3.5,
            "SO3_max_42.5R_52.5": 4.0,
            "SO3_max_CEM_IIB_T_IIIC": 4.5,
            "Cl_max": 0.10,
        },
    },
    "ASTM C595": {
        "title": "ASTM C595 Blended Hydraulic Cements",
        "types": {
            "Type IS": "Portland blast-furnace slag cement (slag up to 95%, designated IS(<X>))",
            "Type IP": "Portland-pozzolan cement (pozzolan up to 40%, designated IP(<X>))",
            "Type IL": "Portland-limestone cement (5% to 15% limestone, designated IL(<X>))",
            "Type IT": "Ternary blended cement (two SCMs/limestone)",
        },
    },
    "ASTM C1157": {
        "title": "ASTM C1157 Performance Specification for Hydraulic Cement",
        "types": {
            "GU": "General Use",
            "HE": "High Early-Strength",
            "MS": "Moderate Sulfate Resistance",
            "HS": "High Sulfate Resistance",
            "MH": "Moderate Heat of Hydration",
            "LH": "Low Heat of Hydration",
        },
    },
}

_SYNTHETIC_RAG_SOURCES = {"physics_tool_extract", "lab_qc_series_strict_format"}


def lookup_standards_for_query(question: str) -> dict[str, Any] | None:
    """Return verified structured standard tables when a query asks about ASTM/EN cement standards."""
    low = question.lower()
    matched: dict[str, Any] = {}
    if any(k in low for k in ("c150", "c 150", "type ii", "type v", "type i ", "type iii", "type iv", "sulfate resistance")):
        matched["ASTM C150"] = STANDARDS_TABLE["ASTM C150"]
    if any(k in low for k in ("en 197", "en197", "cem i", "cem ii", "cem iii", "cem iv", "cem v")):
        matched["BS EN 197-1"] = STANDARDS_TABLE["BS EN 197-1"]
    if any(k in low for k in ("c595", "c 595", "type il", "type ip", "type is")):
        matched["ASTM C595"] = STANDARDS_TABLE["ASTM C595"]
    if any(k in low for k in ("c1157", "c 1157")):
        matched["ASTM C1157"] = STANDARDS_TABLE["ASTM C1157"]
    return matched or None


def _has_inline_excerpts(question: str) -> bool:
    """Return True if the user already supplied numbered reference excerpts ([1], [2], ...)."""
    return bool(re.search(r"(?m)^\s*\[1\]\s+", question) and re.search(r"(?m)^\s*\[2\]\s+", question))


def route_query(
    index: BM25Index,
    question: str,
    *,
    model: str = "cement-expert:v5",
    base_url: str = "http://127.0.0.1:11434",
    top_k: int = 5,
    timeout: int = 600,
) -> dict[str, Any]:
    """Execute physics.py + verified standards lookup + BM25 RAG + cement-expert synthesis."""
    inline_excerpts = _has_inline_excerpts(question)
    physics_out = None if inline_excerpts else run_physics_for_query(question, model=model, base_url=base_url, timeout=timeout)
    standards_out = None if inline_excerpts else lookup_standards_for_query(question)

    if inline_excerpts:
        hits: list[dict[str, Any]] = []
        system_msg = (
            "You are a strict, evidence-grounded cement engineering assistant. "
            "Answer ONLY using the numbered excerpts provided in the user prompt. "
            "Cite supporting excerpt numbers inline like [1] or [2] for every factual claim. "
            "Do NOT add outside facts, numbers, mechanisms, or limits not explicitly stated in the excerpts. "
            "If the excerpts do not contain the answer, state clearly that the provided excerpts do not contain that information."
        )
        user_content = question
    else:
        raw_hits = index.search(question, top_k=top_k * 2)
        filtered_hits = [h for h in raw_hits if h.get("source") not in _SYNTHETIC_RAG_SOURCES]
        effective_top_k = min(top_k, 2) if physics_out is not None else top_k
        hits = (filtered_hits or raw_hits)[:effective_top_k]

        context_blocks = [
            f"[{i}] Source: {h['source']} ({h['kind']})\n{h['snippet']}"
            for i, h in enumerate(hits, 1)
        ]
        rag_text = "\n\n---\n\n".join(context_blocks) if context_blocks else "(No matching excerpts found.)"
        if physics_out is not None and len(rag_text) > 2000:
            rag_text = rag_text[:2000] + "\n...[truncated]"

        sections = []
        if physics_out is not None:
            sections.append(
                "VERIFIED PHYSICS TOOL OUTPUT (computed deterministically by physics.py — "
                "report these exact numbers and findings; do NOT recompute or contradict them):\n"
                + json.dumps(physics_out, indent=2, ensure_ascii=False)
            )
        if standards_out is not None:
            sections.append(
                "VERIFIED STANDARDS TABLE (exact limits from ASTM/BS EN specifications — "
                "report these exact limits verbatim; do NOT guess or confuse table columns):\n"
                + json.dumps(standards_out, indent=2, ensure_ascii=False)
            )
        sections.append(f"REFERENCE EXCERPTS FROM KNOWLEDGE BASE (cite as [1], [2], ...):\n{rag_text}")
        sections.append(f"USER QUESTION:\n{question}")

        system_msg = (
            "You are a senior cement plant chemist and process engineer. "
            "Use the VERIFIED PHYSICS TOOL OUTPUT verbatim for all numerical moduli, Bogue phases, "
            "raw-mix proportions, and Lab-QC verdicts whenever provided. "
            "Use the VERIFIED STANDARDS TABLE verbatim for ASTM/BS EN limits whenever provided. "
            "For plant diagnostics, test methods, and chemistry concepts, ground EVERY claim strictly in the "
            "REFERENCE EXCERPTS, include all relevant quantitative thresholds, apparatus, parameters, and "
            "mechanisms stated in the excerpts, and cite source indices inline like [1], [2]. "
            "Never invent numbers, mechanisms, or standard limits not present in the excerpts."
        )
        user_content = "\n\n===\n\n".join(sections)

    answer = _ollama_chat(
        [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_content},
        ],
        model=model,
        base_url=base_url,
        temperature=0.0,
        num_predict=768,
        num_ctx=8192,
        timeout=timeout,
    )

    return {
        "question": question,
        "model": model,
        "physics": physics_out,
        "standards": standards_out,
        "sources": [{"index": i, "source": h["source"], "kind": h["kind"], "score": h["score"]} for i, h in enumerate(hits, 1)],
        "answer": answer,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Cement Router (physics.py + ask_rag.py + Ollama).")
    parser.add_argument("-q", "--question", type=str, default=None, help="Single question (omit for interactive chat).")
    parser.add_argument("--model", type=str, default="cement-expert:v5")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:11434")
    parser.add_argument("--cpt", type=Path, default=REPO_ROOT / "data" / "cpt_corpus.jsonl")
    parser.add_argument("--kb-sft", type=Path, default=REPO_ROOT / "data" / "kb_sft_v5.jsonl")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--json", action="store_true", help="Print full structured JSON output.")
    args = parser.parse_args()

    kb_path = args.kb_sft if args.kb_sft.exists() else (REPO_ROOT / "data" / "kb_sft.jsonl")
    index = load_kb_index(args.cpt, kb_path)

    if args.question:
        res = route_query(
            index,
            args.question,
            model=args.model,
            base_url=args.base_url,
            top_k=args.top_k,
            timeout=args.timeout,
        )
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return
        if res["physics"]:
            print(f"[physics.py -> {res['physics']['tool']}]")
        print("\n" + res["answer"])
        print("\nSources:")
        for s in res["sources"]:
            print(f"  [{s['index']}] {s['source']} ({s['kind']}, score={s['score']})")
        return

    print(f"Unified Cement Router ({args.model}, {len(index.docs)} KB docs). Type 'exit' to quit:")
    while True:
        try:
            q = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        res = route_query(
            index,
            q,
            model=args.model,
            base_url=args.base_url,
            top_k=args.top_k,
            timeout=args.timeout,
        )
        if res["physics"]:
            print(f"\n[physics.py -> {res['physics']['tool']}]")
        print("\n" + res["answer"])
        src_str = ", ".join(dict.fromkeys(s["source"] for s in res["sources"]))
        print(f"\n[Sources: {src_str}]")


if __name__ == "__main__":
    main()
