#!/usr/bin/env python3
"""Resumable generator that turns clean KB textbook chunks into grounded Q&A and diagnosis SFT pairs."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from cement_llm_trainer.sft_generator import SYSTEM_PROMPT

DEFAULT_ENV_PATHS = [
    Path(".env"),
    Path("/home/jwty/My-projects-Vibe/Cement Data, ML and Rawmix Solver/.env"),
]


class QAPair(BaseModel):
    question: str = Field(description="Self-contained cement engineering question or plant/lab diagnosis prompt.")
    answer: str = Field(description="Accurate, clear, practical answer grounded strictly in the provided text.")
    topic_type: str = Field(description="One of: concept, diagnosis, standard, process_control")


class ChunkQAResponse(BaseModel):
    pairs: list[QAPair] = Field(default_factory=list)


_EXTRACTION_PROMPT = """You are a senior cement plant chemist and process engineer building a high-quality training dataset from cement engineering textbooks, ASTM standards, and kiln manuals.

Read the excerpt below from "{source}" and generate 3 to 5 diverse, high-value Question & Answer pairs.

Rules:
1. Make every question **completely self-contained** — NEVER say "according to the text", "in this passage", "the author states", or "above". Ask as a real plant engineer, chemist, or operator would ask.
2. Focus on **explanations, mechanisms, plant/kiln/mill troubleshooting, diagnostics, and ASTM/process limits** (e.g., causes, symptoms, corrective actions, phase chemistry, fineness, setting, burnability).
3. Keep answers clear, structured, and strictly faithful to the excerpt — do NOT invent URLs, fake standards, or unstated numbers.
4. If the excerpt is only a table of contents, bibliography, cover page, copyright notice, or unreadable noise, return an empty list `pairs: []`.

Excerpt:
{text}
"""


def _load_api_key(env_file: Path | None) -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key
    candidates = [env_file] if env_file else DEFAULT_ENV_PATHS
    for path in candidates:
        if path and path.exists():
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.split("=", 1)
                    k = k.strip()
                    if k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                        val = v.strip().strip('"').strip("'")
                        if val:
                            return val
    raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY not found in environment or .env.")


def _select_evenly(records: list[dict[str, Any]], max_chunks: int) -> list[dict[str, Any]]:
    if max_chunks >= len(records):
        return records
    step = len(records) / max_chunks
    return [records[int(i * step)] for i in range(max_chunks)]


def _extract_json_object(raw: str) -> str:
    """Extract the first JSON object from model output, stripping markdown fences if present."""
    cleaned = re.sub(r"```(?:json)?\s*", "", raw)
    cleaned = cleaned.replace("```", "").strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        return match.group(0)
    return '{"pairs": []}'


def _call_opencode(prompt: str, opencode_model: str, timeout: int) -> ChunkQAResponse:
    full_prompt = (
        prompt
        + '\n\nRespond ONLY with valid JSON matching: '
        '{"pairs": [{"question": "...", "answer": "...", "topic_type": "concept|diagnosis|standard|process_control"}]}'
    )
    proc = subprocess.run(
        ["opencode", "run", "-m", opencode_model, "--archived", full_prompt],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return ChunkQAResponse.model_validate_json(_extract_json_object(proc.stdout))


def _call_devin(prompt: str, devin_model: str, timeout: int) -> ChunkQAResponse:
    full_prompt = (
        prompt
        + '\n\nDo not call any tools or read any files. Respond ONLY with valid JSON matching: '
        '{"pairs": [{"question": "...", "answer": "...", "topic_type": "concept|diagnosis|standard|process_control"}]}'
    )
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
    return ChunkQAResponse.model_validate_json(_extract_json_object(proc.stdout))


def _process_chunk(
    client: genai.Client | None,
    rec: dict[str, Any],
    cache_dir: Path,
    model_name: str,
    thinking_level: str,
    opencode_model: str | None = None,
    devin_model: str | None = None,
    timeout: int = 90,
    max_retries: int = 3,
) -> dict[str, Any]:
    cid = rec["id"]
    cache_file = cache_dir / f"{cid}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached

    prompt = _EXTRACTION_PROMPT.format(source=rec["source"], text=rec["text"])
    config = None
    if not opencode_model and not devin_model:
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ChunkQAResponse,
            temperature=0.3,
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
        )

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            if devin_model:
                parsed = _call_devin(prompt, devin_model, timeout)
                in_tok = 0
                out_tok = 0
                thought_tok = 0
            elif opencode_model:
                parsed = _call_opencode(prompt, opencode_model, timeout)
                in_tok = 0
                out_tok = 0
                thought_tok = 0
            else:
                assert client is not None
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                parsed = resp.parsed
                if parsed is None:
                    parsed = ChunkQAResponse.model_validate_json(resp.text or '{"pairs": []}')
                usage = getattr(resp, "usage_metadata", None)
                in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                thought_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)

            clean_pairs = []
            for p in parsed.pairs:
                q = re.sub(r"\s+", " ", p.question).strip()
                a = p.answer.strip()
                low = (q + " " + a).lower()
                if len(q) < 12 or len(a) < 35:
                    continue
                if "back to top" in low or "answer updated" in low:
                    continue
                clean_pairs.append({
                    "question": q,
                    "answer": a,
                    "topic_type": p.topic_type,
                })

            payload = {
                "id": cid,
                "source": rec["source"],
                "pairs": clean_pairs,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "thought_tokens": thought_tok,
            }
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(cache_file)
            payload["from_cache"] = False
            return payload
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"  [retry {attempt + 1}/{max_retries}] {cid}: {exc}", flush=True)
            time.sleep(2.0 * (attempt + 1))

    print(f"  [skipped] {cid} failed after {max_retries} attempts: {last_err}", flush=True)
    return {
        "id": cid,
        "source": rec["source"],
        "pairs": [],
        "input_tokens": 0,
        "output_tokens": 0,
        "thought_tokens": 0,
        "from_cache": False,
        "failed": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate grounded Q&A and diagnosis SFT pairs from data/cpt_corpus.jsonl."
    )
    parser.add_argument("--input", type=Path, default=Path("data/cpt_corpus.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/kb_sft.jsonl"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/kb_sft_cache"))
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--model", type=str, default="gemini-4-hydrogen")
    parser.add_argument(
        "--opencode-model",
        type=str,
        default=None,
        help="Optional OpenCode CLI model (e.g. opencode/deepseek-v4.1-flash-free) instead of Gemini API.",
    )
    parser.add_argument(
        "--devin-model",
        type=str,
        default=None,
        help="Optional Devin CLI model (e.g. swe-2-flash-medium) instead of Gemini API.",
    )
    parser.add_argument(
        "--thinking-level",
        choices=["MINIMAL", "LOW", "MEDIUM", "HIGH"],
        default="MEDIUM",
    )
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=60, help="Per-request timeout in seconds.")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    if not args.input.exists():
        raise SystemExit(f"Input corpus not found: {args.input}")

    client: genai.Client | None = None
    if not args.opencode_model and not args.devin_model:
        api_key = _load_api_key(args.env_file)
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=args.timeout * 1000),
        )

    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_chunks is not None:
        records = _select_evenly(records, args.max_chunks)

    print(
        f"Generating KB SFT pairs for {len(records)} chunks using {args.model} "
        f"(thinking={args.thinking_level}, workers={args.workers})..."
    )

    results: list[dict[str, Any]] = []
    total_in = 0
    total_out = 0
    total_thought = 0
    new_calls = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                _process_chunk,
                client,
                rec,
                args.cache_dir,
                args.model,
                args.thinking_level,
                args.opencode_model,
                args.devin_model,
                args.timeout,
            ): rec["id"]
            for rec in records
        }
        for idx, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            results.append(res)
            if not res.get("from_cache"):
                new_calls += 1
                total_in += res.get("input_tokens", 0)
                total_out += res.get("output_tokens", 0)
                total_thought += res.get("thought_tokens", 0)
            if idx % 10 == 0 or idx == len(futures):
                print(
                    f"  progress: {idx}/{len(futures)} (new_api_calls={new_calls}, "
                    f"in={total_in:,}, out={total_out:,})",
                    flush=True,
                )

    # Write deterministic output from all cached results matching `records`
    by_id = {r["id"]: r for r in results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    seen_q: set[str] = set()
    with args.output.open("w", encoding="utf-8") as out_f:
        for rec in records:
            res = by_id.get(rec["id"], {})
            for p_idx, pair in enumerate(res.get("pairs", [])):
                q_key = pair["question"].lower()
                if q_key in seen_q:
                    continue
                seen_q.add(q_key)
                sft_row = {
                    "id": f"kb_{rec['id']}_{p_idx:02d}",
                    "category": "kb_qa_and_diagnosis",
                    "topic_type": pair.get("topic_type", "concept"),
                    "source": rec["source"],
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": pair["question"]},
                        {"role": "assistant", "content": pair["answer"]},
                    ],
                }
                out_f.write(json.dumps(sft_row, ensure_ascii=False) + "\n")
                written += 1

    print("\n=== KB SFT Generation Summary ===")
    print(f"Chunks processed : {len(records)} (new API calls: {new_calls})")
    print(f"Q&A pairs written: {written} -> {args.output}")
    print(f"New API tokens   : input={total_in:,}, output={total_out:,}, thoughts={total_thought:,}")


if __name__ == "__main__":
    main()
