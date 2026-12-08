"""Build v7 SFT + Multi-Task GRPO datasets for Cement Expert v7 (Qwen3-8B).

Extends the v6 pipeline with 4 targeted improvements addressing measured v6 gaps:
  1. Hard-negative clean Lab-QC records (60% VALID near spec boundaries, 40% ANOMALY)
     verified deterministically by `audit_lab_sample()` to cure v6's Suite 4 TNR (42.9%).
  2. Reinforced 4-oxide & 8-oxide step-by-step Bogue drills explicitly verifying
     `C3A = 2.650*Al2O3 - 1.692*Fe2O3` and `C2S = 2.867*SiO2 - 0.7544*C3S`.
  3. Grounded-context RAG SFT + GRPO examples (numbered [1]..[4] excerpts, inline
     citations, and ~20% abstention traps) built from clean non-validation textbook chunks.
  4. Compact single-line `rawmix_solve` JSON extraction SFT pairs so standalone GGUF
     outputs valid tight JSON even without `"format": "json"`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from cement_llm_trainer.physics import OxideAnalysis, analyze_clinker, audit_lab_sample
from cement_llm_trainer.sft_generator import SYSTEM_PROMPT as V5_SYSTEM_PROMPT
from cement_llm_trainer.sft_generator import _sample_valid_oxides

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from build_identity_sft import build_records as build_identity_records  # noqa: E402
from build_v6_dataset import (  # noqa: E402
    _is_conflicting_v5_persona,
    _maybe_drop_system,
    _read_jsonl,
    _write_jsonl,
    build_math_cot_examples,
)

RAWMIX_JSON_SYS = (
    "Extract the raw-mix problem parameters as JSON to call solve_rawmix(). "
    "Do NOT solve the math yourself. Output ONLY compact single-line valid JSON (no markdown, no extra whitespace): "
    '{"cement_type": "OPC"|"SRC", "targets": {"LSF": float, "SM": float, "AM": float}, '
    '"hfo": {"heat": float, "calorific": float, "sulfur": float}, '
    '"materials": {"<MaterialName>": {"SiO2": float, "Al2O3": float, "Fe2O3": float, "CaO": float, "MgO": float, "SO3": float, "LOI": float, "H2O": float}}}'
)

RAG_STRICT_SYS = (
    "You are a strict, evidence-grounded cement engineering assistant. "
    "Answer ONLY using the numbered excerpts provided in the user prompt. "
    "Cite supporting excerpt numbers inline like [1] or [2] for every factual claim. "
    "Do NOT add outside facts, numbers, mechanisms, or limits not explicitly stated in the excerpts. "
    "If the excerpts do not contain the answer, state clearly that the provided excerpts do not contain that information."
)

_SYNTHETIC_SOURCES = {"physics_tool_extract", "lab_qc_series_strict_format"}


def _sample_clean_lab_record(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample a boundary-realistic VALID cement lab record verified by audit_lab_sample()."""
    for _ in range(100):
        ctype = rng.choice(["OPC", "OPC", "SRC"])
        ox = _sample_valid_oxides(rng, ctype, is_cement=True)
        loi = round(rng.uniform(0.8, 2.7), 2)
        blaine = int(round(rng.uniform(3100, 4150), -1))
        # Realistic inverse correlation between Blaine and %R,80
        r80 = round(max(0.5, min(4.8, 7.2 - (blaine / 700.0) + rng.uniform(-0.4, 0.4))), 2)
        s2d = round(rng.uniform(18.0, 29.0), 1)
        s28d = round(s2d + rng.uniform(18.0, 28.0), 1)
        sample: dict[str, Any] = {
            "Cement_Type": ctype,
            "is_cement": True,
            "CaO": ox.CaO,
            "SiO2": ox.SiO2,
            "Al2O3": ox.Al2O3,
            "Fe2O3": ox.Fe2O3,
            "MgO": ox.MgO,
            "SO3": ox.SO3,
            "LOI": loi,
            "Blaine": blaine,
            "R80": r80,
            "Strength_2D": s2d,
            "Strength_28D": s28d,
        }
        audit = audit_lab_sample(sample)
        if not audit["is_anomalous"] and not audit["findings"]:
            return sample, audit
    raise RuntimeError("Failed to generate a clean VALID lab sample after 100 attempts.")


def _sample_anomalous_lab_record(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Mutate a valid lab record with one realistic lab/device anomaly verified by audit_lab_sample()."""
    for _ in range(100):
        sample, _ = _sample_clean_lab_record(rng)
        mode = rng.choice(["strength_inversion", "negative_bogue", "blaine_r80_conflict", "mass_balance"])
        if mode == "strength_inversion":
            sample["Strength_2D"] = round(rng.uniform(44.0, 52.0), 1)
            sample["Strength_28D"] = round(sample["Strength_2D"] - rng.uniform(3.0, 12.0), 1)
            kws = ["strength", "inversion", "2d", "28d"]
        elif mode == "negative_bogue":
            sample["Al2O3"] = round(rng.uniform(1.8, 2.5), 2)
            sample["Fe2O3"] = round(rng.uniform(5.2, 6.4), 2)
            kws = ["negative", "bogue", "c3a"]
        elif mode == "blaine_r80_conflict":
            sample["Blaine"] = int(round(rng.uniform(4350, 4800), -1))
            sample["R80"] = round(rng.uniform(7.5, 11.5), 2)
            kws = ["blaine", "r,80", "residue", "sieve", "contradict"]
        else:
            sample["CaO"] = round(sample["CaO"] + rng.uniform(10.0, 14.0), 2)
            kws = ["mass balance", "sum", "oxide"]
        audit = audit_lab_sample(sample)
        if audit["is_anomalous"] and audit["findings"]:
            return sample, audit, kws
    raise RuntimeError("Failed to generate an ANOMALOUS lab sample after 100 attempts.")


def _format_lab_qc_prompt(sample: dict[str, Any]) -> str:
    return (
        f"Audit this {sample['Cement_Type']} cement lab record for physical, chemical, or instrument anomalies: "
        f"CaO={sample['CaO']}%, SiO2={sample['SiO2']}%, Al2O3={sample['Al2O3']}%, Fe2O3={sample['Fe2O3']}%, "
        f"MgO={sample['MgO']}%, SO3={sample['SO3']}%, LOI={sample['LOI']}%, "
        f"Blaine={sample['Blaine']} cm2/g, %R,80={sample['R80']}%, "
        f"2D={sample['Strength_2D']} MPa, 28D={sample['Strength_28D']} MPa."
    )


def _format_lab_qc_answer(sample: dict[str, Any], audit: dict[str, Any]) -> str:
    chem = audit["computed_chemistry"]
    mod = chem["moduli"]
    ph = chem["phases"]
    oxide_sum = sum(sample[k] for k in ("CaO", "SiO2", "Al2O3", "Fe2O3", "MgO", "SO3", "LOI"))
    if not audit["is_anomalous"]:
        return (
            f"**Verdict: VALID** (No anomalies detected)\n\n"
            f"- **Oxide mass balance (+LOI):** `{oxide_sum:.2f}%` (within normal 92–103% range).\n"
            f"- **Computed chemistry:** LSF = `{mod['LSF']:.2f}%`, SM = `{mod['SM']:.3f}`, AM = `{mod['AM']:.3f}`; "
            f"C3S = `{ph['C3S']:.2f}%`, C2S = `{ph['C2S']:.2f}%`, C3A = `{ph['C3A']:.2f}%`, C4AF = `{ph['C4AF']:.2f}%` (all phases valid and non-negative).\n"
            f"- **Fineness & strength consistency:** Blaine `{sample['Blaine']} cm2/g` is consistent with `%R,80 = {sample['R80']}%`, "
            f"and compressive strength shows normal hydration progression (`2D = {sample['Strength_2D']} MPa` < `28D = {sample['Strength_28D']} MPa`).\n"
            f"- **Action:** Accept record — no instrument re-check required."
        )
    bullet_lines = [
        f"- **[{f['category']}]** {f['message']} *Check:* {f['recommended_check']}"
        for f in audit["findings"]
    ]
    return (
        f"**Verdict: ANOMALY**\n\n"
        f"**Detected Findings:**\n"
        + "\n".join(bullet_lines)
        + f"\n\n- **Computed chemistry:** LSF = `{mod['LSF']:.2f}%`, SM = `{mod['SM']:.3f}`, AM = `{mod['AM']:.3f}`; "
        f"C3S = `{ph['C3S']:.2f}%`, C2S = `{ph['C2S']:.2f}%`, C3A = `{ph['C3A']:.2f}%`, C4AF = `{ph['C4AF']:.2f}%`."
    )


def build_lab_qc_v7_examples(
    count: int,
    seed: int,
    prefix: str,
    valid_ratio: float = 0.60,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate hard-negative VALID (60%) + ANOMALY (40%) Lab-QC SFT and GRPO examples."""
    rng = random.Random(seed)
    sft_rows: list[dict[str, Any]] = []
    grpo_rows: list[dict[str, Any]] = []

    for i in range(count):
        want_valid = (i / max(count, 1)) < valid_ratio
        if want_valid:
            sample, audit = _sample_clean_lab_record(rng)
            verdict = "VALID"
            kws: list[str] = []
        else:
            sample, audit, kws = _sample_anomalous_lab_record(rng)
            verdict = "ANOMALY"

        user_msg = _format_lab_qc_prompt(sample)
        assistant_msg = _format_lab_qc_answer(sample, audit)
        gt = {"verdict": verdict, "expected_keywords": kws}

        messages: list[dict[str, str]] = []
        if i % 2 == 1:
            messages.append({"role": "system", "content": V5_SYSTEM_PROMPT})
        messages.extend(
            [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ]
        )

        sft_rows.append(
            {
                "id": f"{prefix}_{i:04d}",
                "category": "v7_lab_qc_balanced",
                "messages": messages,
                "ground_truth": gt,
            }
        )
        grpo_rows.append(
            {
                "id": f"grpo_{prefix}_{i:04d}",
                "task_type": "lab_qc_audit",
                "prompt": [{"role": "user", "content": user_msg}],
                "ground_truth": gt,
            }
        )
    rng.shuffle(sft_rows)
    rng.shuffle(grpo_rows)
    return sft_rows, grpo_rows


def build_rawmix_json_v7_examples(count: int, seed: int, prefix: str) -> list[dict[str, Any]]:
    """Generate compact single-line JSON extraction SFT examples for solve_rawmix()."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    clay_names = ["Clay", "Shale"]
    iron_names = ["Iron Ore", "Pyrite", "Mill Scale"]

    for i in range(count):
        ctype = "OPC" if i % 4 != 3 else "SRC"
        lsf = round(rng.uniform(93.0, 98.0), 1)
        sm = round(rng.uniform(2.2, 2.7), 2)
        am = round(rng.uniform(1.3, 1.8) if ctype == "OPC" else rng.uniform(0.65, 0.85), 2)
        hfo = {
            "heat": round(rng.uniform(730.0, 820.0), 1),
            "calorific": round(rng.uniform(9600.0, 10100.0), 1),
            "sulfur": round(rng.uniform(1.8, 3.6), 2),
        }
        clay = clay_names[i % len(clay_names)]
        iron = iron_names[i % len(iron_names)]
        materials = {
            "Limestone": {
                "SiO2": round(rng.uniform(2.0, 6.5), 2),
                "Al2O3": round(rng.uniform(0.5, 1.8), 2),
                "Fe2O3": round(rng.uniform(0.2, 0.9), 2),
                "CaO": round(rng.uniform(49.0, 53.5), 2),
                "MgO": round(rng.uniform(0.5, 1.8), 2),
                "SO3": round(rng.uniform(0.05, 0.35), 2),
                "LOI": round(rng.uniform(39.0, 42.5), 2),
                "H2O": round(rng.uniform(1.0, 4.5), 2),
            },
            clay: {
                "SiO2": round(rng.uniform(52.0, 62.0), 2),
                "Al2O3": round(rng.uniform(14.0, 20.0), 2),
                "Fe2O3": round(rng.uniform(5.0, 8.5), 2),
                "CaO": round(rng.uniform(1.5, 6.0), 2),
                "MgO": round(rng.uniform(1.2, 3.0), 2),
                "SO3": round(rng.uniform(0.1, 0.6), 2),
                "LOI": round(rng.uniform(6.0, 11.0), 2),
                "H2O": round(rng.uniform(4.0, 12.0), 2),
            },
            "Sand": {
                "SiO2": round(rng.uniform(86.0, 95.0), 2),
                "Al2O3": round(rng.uniform(1.0, 4.5), 2),
                "Fe2O3": round(rng.uniform(0.5, 2.0), 2),
                "CaO": round(rng.uniform(0.2, 1.5), 2),
                "MgO": round(rng.uniform(0.1, 0.6), 2),
                "SO3": round(rng.uniform(0.0, 0.2), 2),
                "LOI": round(rng.uniform(0.4, 2.0), 2),
                "H2O": round(rng.uniform(2.0, 6.0), 2),
            },
            iron: {
                "SiO2": round(rng.uniform(6.0, 14.0), 2),
                "Al2O3": round(rng.uniform(1.5, 4.5), 2),
                "Fe2O3": round(rng.uniform(68.0, 82.0), 2),
                "CaO": round(rng.uniform(0.5, 3.0), 2),
                "MgO": round(rng.uniform(0.2, 1.2), 2),
                "SO3": round(rng.uniform(0.1, 0.8), 2),
                "LOI": round(rng.uniform(1.0, 4.5), 2),
                "H2O": round(rng.uniform(1.5, 6.0), 2),
            },
        }
        payload = {
            "cement_type": ctype,
            "targets": {"LSF": lsf, "SM": sm, "AM": am},
            "hfo": hfo,
            "materials": materials,
        }

        mat_lines = []
        for mname, mv in materials.items():
            mat_lines.append(
                f"- {mname}: SiO2={mv['SiO2']}%, Al2O3={mv['Al2O3']}%, Fe2O3={mv['Fe2O3']}%, "
                f"CaO={mv['CaO']}%, MgO={mv['MgO']}%, SO3={mv['SO3']}%, LOI={mv['LOI']}%, H2O={mv['H2O']}%"
            )
        user_msg = (
            f"Design an {ctype} raw mix targeting LSF={lsf}, SM={sm}, AM={am}. "
            f"Kiln fuel (HFO): heat={hfo['heat']} kcal/kg clinker, calorific={hfo['calorific']} kcal/kg, sulfur={hfo['sulfur']}%.\n"
            f"Raw materials:\n" + "\n".join(mat_lines)
        )
        compact_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        rows.append(
            {
                "id": f"{prefix}_{i:04d}",
                "category": "v7_rawmix_json_compact",
                "messages": [
                    {"role": "system", "content": RAWMIX_JSON_SYS},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": compact_json},
                ],
            }
        )
    return rows


def _extract_keywords(text: str, limit: int = 4) -> list[str]:
    """Pick salient technical terms/numbers from a reference answer for GRPO grounding check."""
    nums = re.findall(r"\b\d+(?:\.\d+)?\s*(?:%|°c|mpa|cm2/g|min|mm|μm|um)?\b", text, flags=re.IGNORECASE)
    words = [
        w
        for w in re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{4,}\b", text)
        if w.lower() not in {"which", "where", "there", "their", "these", "those", "about", "because", "between", "should", "would", "could", "cement", "clinker"}
    ]
    seen: list[str] = []
    for tok in nums + words:
        low = tok.strip().lower()
        if low and low not in seen:
            seen.append(low)
        if len(seen) >= limit:
            break
    return seen


def build_rag_grounded_v7_examples(
    kb_rows: list[dict[str, Any]],
    corpus_chunks: list[dict[str, Any]],
    count: int,
    seed: int,
    prefix: str,
    abstention_ratio: float = 0.20,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build grounded [1]..[4] excerpt SFT + GRPO examples (80% cited, 20% abstention)."""
    rng = random.Random(seed)
    usable_kb = [
        r
        for r in kb_rows
        if r.get("source") not in _SYNTHETIC_SOURCES
        and len(r.get("messages", [])) >= 2
        and len(r["messages"][-1].get("content", "")) >= 60
    ]
    usable_chunks = [
        c
        for c in corpus_chunks
        if c.get("source") not in _SYNTHETIC_SOURCES and len(c.get("text", "")) >= 150
    ]
    if not usable_kb or len(usable_chunks) < 4:
        return [], []

    rng.shuffle(usable_kb)
    sft_rows: list[dict[str, Any]] = []
    grpo_rows: list[dict[str, Any]] = []

    for i in range(min(count, len(usable_kb))):
        rec = usable_kb[i]
        msgs = rec["messages"]
        q_text = next((m["content"] for m in msgs if m["role"] == "user"), "")
        a_text = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
        src_name = str(rec.get("source", "handbook"))
        if not q_text or not a_text:
            continue

        is_abstain = (i / max(count, 1)) < abstention_ratio
        # Pick 3 distractor chunks from different sources
        distractors = [c for c in rng.sample(usable_chunks, min(12, len(usable_chunks))) if c.get("source") != src_name][:3]
        if len(distractors) < 3:
            continue

        if is_abstain:
            # All 4 excerpts are distractors unrelated to the question
            extra = [c for c in rng.sample(usable_chunks, min(12, len(usable_chunks))) if c.get("source") != src_name and c not in distractors]
            excerpts = distractors + (extra[:1] if extra else distractors[:1])
            gold_idx = None
            assistant_msg = (
                "The provided excerpts do not contain information to answer this question. "
                "Please supply the relevant handbook or standard excerpt."
            )
            gt: dict[str, Any] = {
                "is_abstention": True,
                "num_excerpts": len(excerpts),
                "expected_citations": [],
                "must_contain": [],
            }
        else:
            gold_chunk = {"source": src_name, "text": a_text}
            excerpts = distractors + [gold_chunk]
            rng.shuffle(excerpts)
            gold_idx = excerpts.index(gold_chunk) + 1
            # Ensure assistant explicitly cites [gold_idx] inline
            clean_a = a_text.strip()
            if f"[{gold_idx}]" not in clean_a:
                assistant_msg = f"{clean_a} [{gold_idx}]"
            else:
                assistant_msg = clean_a
            gt = {
                "is_abstention": False,
                "num_excerpts": len(excerpts),
                "expected_citations": [gold_idx],
                "must_contain": _extract_keywords(clean_a, limit=4),
            }

        excerpt_blocks = [
            f"[{idx}] Source: {c.get('source', 'handbook')}\n{str(c.get('text', ''))[:550].strip()}"
            for idx, c in enumerate(excerpts, 1)
        ]
        user_msg = (
            "EXCERPTS:\n"
            + "\n\n".join(excerpt_blocks)
            + f"\n\nQUESTION: {q_text}\n"
            + "Answer strictly from the numbered excerpts above and cite inline as [1], [2], etc."
        )

        sft_rows.append(
            {
                "id": f"{prefix}_{i:04d}",
                "category": "v7_rag_grounded",
                "messages": [
                    {"role": "system", "content": RAG_STRICT_SYS},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ],
                "ground_truth": gt,
            }
        )
        grpo_rows.append(
            {
                "id": f"grpo_{prefix}_{i:04d}",
                "task_type": "rag_grounded",
                "prompt": [
                    {"role": "system", "content": RAG_STRICT_SYS},
                    {"role": "user", "content": user_msg},
                ],
                "ground_truth": gt,
            }
        )

    return sft_rows, grpo_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v7 SFT + Multi-Task GRPO datasets.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cot-train", type=int, default=700)
    parser.add_argument("--cot-val", type=int, default=70)
    parser.add_argument("--labqc-train", type=int, default=400)
    parser.add_argument("--labqc-val", type=int, default=40)
    parser.add_argument("--rag-train", type=int, default=450)
    parser.add_argument("--rag-val", type=int, default=45)
    parser.add_argument("--rawmix-json-train", type=int, default=300)
    parser.add_argument("--rawmix-json-val", type=int, default=30)
    parser.add_argument("--grpo-math", type=int, default=250)
    parser.add_argument("--grpo-labqc", type=int, default=150)
    parser.add_argument("--grpo-rag", type=int, default=150)
    parser.add_argument("--identity-repeat", type=int, default=4)
    parser.add_argument("--drop-system-prob", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=77)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # 1. Stepwise Bogue + moduli math CoT (train, val, unseen GRPO)
    math_train, _ = build_math_cot_examples(args.cot_train, seed=args.seed, prefix="v7_math_train")
    math_val, _ = build_math_cot_examples(args.cot_val, seed=args.seed + 101, prefix="v7_math_val")
    _, grpo_math_raw = build_math_cot_examples(args.grpo_math, seed=args.seed + 202, prefix="v7_math_unseen")
    grpo_math = [{**r, "task_type": "clinker_math"} for r in grpo_math_raw]

    # 2. Balanced Lab-QC (60% hard-negative VALID, 40% ANOMALY)
    labqc_train, _ = build_lab_qc_v7_examples(args.labqc_train, seed=args.seed + 303, prefix="v7_labqc_train")
    labqc_val, _ = build_lab_qc_v7_examples(args.labqc_val, seed=args.seed + 404, prefix="v7_labqc_val")
    _, grpo_labqc = build_lab_qc_v7_examples(args.grpo_labqc, seed=args.seed + 505, prefix="v7_labqc_unseen")

    # 3. Compact single-line rawmix_solve JSON extraction
    rawmix_train = build_rawmix_json_v7_examples(args.rawmix_json_train, seed=args.seed + 606, prefix="v7_rawmix_train")
    rawmix_val = build_rawmix_json_v7_examples(args.rawmix_json_val, seed=args.seed + 707, prefix="v7_rawmix_val")

    # 4. Identity records
    identity_records = build_identity_records()
    identity_train: list[dict[str, Any]] = []
    for rep in range(1, args.identity_repeat + 1):
        for rec in identity_records:
            copy = dict(rec)
            copy["id"] = f"{rec['id']}_r{rep}"
            identity_train.append(copy)

    # 5. Base v5 SFT split (filtered for conflicting persona, 30% system-prompt drop)
    v5_train = [
        _maybe_drop_system(r, rng, args.drop_system_prob)
        for r in _read_jsonl(args.data_dir / "sft_v5_train.jsonl")
        if not _is_conflicting_v5_persona(r)
    ]
    v5_val = [
        _maybe_drop_system(r, rng, args.drop_system_prob)
        for r in _read_jsonl(args.data_dir / "sft_v5_val.jsonl")
        if not _is_conflicting_v5_persona(r)
    ]

    # 6. Grounded RAG SFT + GRPO from clean train-only KB rows (zero leakage from v5_val)
    val_questions = {
        next((m["content"].strip().lower() for m in r.get("messages", []) if m["role"] == "user"), "")
        for r in v5_val
    }
    cpt_path = args.data_dir / "cpt_corpus.jsonl"
    corpus_chunks = _read_jsonl(cpt_path) if cpt_path.exists() else []
    kb_train_pool = [
        r
        for r in v5_train
        if next((m["content"].strip().lower() for m in r.get("messages", []) if m["role"] == "user"), "")
        not in val_questions
    ]
    rag_pool_train = kb_train_pool[: max(args.rag_train + args.grpo_rag, len(kb_train_pool) - args.rag_val)]
    rag_pool_val = kb_train_pool[len(rag_pool_train) :]

    rag_train, _ = build_rag_grounded_v7_examples(
        rag_pool_train[: args.rag_train * 2], corpus_chunks, args.rag_train, seed=args.seed + 808, prefix="v7_rag_train"
    )
    rag_val, _ = build_rag_grounded_v7_examples(
        rag_pool_val or kb_train_pool[-args.rag_val * 2 :],
        corpus_chunks,
        args.rag_val,
        seed=args.seed + 909,
        prefix="v7_rag_val",
    )
    _, grpo_rag = build_rag_grounded_v7_examples(
        rag_pool_train[args.rag_train * 2 :] or kb_train_pool,
        corpus_chunks,
        args.grpo_rag,
        seed=args.seed + 1010,
        prefix="v7_rag_unseen",
    )

    v7_train = v5_train + math_train + labqc_train + rag_train + rawmix_train + identity_train
    rng.shuffle(v7_train)
    v7_val = v5_val + math_val + labqc_val + rag_val + rawmix_val

    grpo_v7 = grpo_math + grpo_labqc + grpo_rag
    rng.shuffle(grpo_v7)

    _write_jsonl(args.data_dir / "sft_v7_train.jsonl", v7_train)
    _write_jsonl(args.data_dir / "sft_v7_val.jsonl", v7_val)
    _write_jsonl(args.data_dir / "grpo_v7_prompts.jsonl", grpo_v7)

    print(
        f"Built v7 datasets in {args.data_dir}:\n"
        f"  sft_v7_train.jsonl:   {len(v7_train)} rows "
        f"(v5={len(v5_train)}, math={len(math_train)}, labqc={len(labqc_train)}, "
        f"rag={len(rag_train)}, rawmix_json={len(rawmix_train)}, identity={len(identity_train)})\n"
        f"  sft_v7_val.jsonl:     {len(v7_val)} rows "
        f"(v5_val={len(v5_val)}, math={len(math_val)}, labqc={len(labqc_val)}, rag={len(rag_val)}, rawmix_json={len(rawmix_val)})\n"
        f"  grpo_v7_prompts.jsonl:{len(grpo_v7)} rows "
        f"(math={len(grpo_math)}, labqc={len(grpo_labqc)}, rag={len(grpo_rag)})"
    )


if __name__ == "__main__":
    main()
