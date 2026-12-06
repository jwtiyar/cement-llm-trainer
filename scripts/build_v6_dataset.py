"""Build v6 SFT + GRPO datasets for standalone Cement Expert GGUF (Qwen3-8B).

Combines:
1. Step-by-step worked clinker math examples generated deterministically via physics.py
   (both 4-oxide and 8-oxide prompts, showing all intermediate arithmetic steps and
   enforcing dimensionless SM/AM and standard C3S/C2S/C3A/C4AF Bogue phases).
2. Identity/scope pairs from scripts/build_identity_sft.py (oversampled so identity
   holds reliably even without a system prompt).
3. Existing v5 SFT split (data/sft_v5_train.jsonl & data/sft_v5_val.jsonl) with system
   prompts stripped on 30% of samples so standalone GGUF users without a system prompt
   get identical domain behavior.
4. GRPO math prompt dataset (data/grpo_math_prompts.jsonl) with physics.py ground truth.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from cement_llm_trainer.physics import OxideAnalysis, analyze_clinker
from cement_llm_trainer.sft_generator import SYSTEM_PROMPT as V5_SYSTEM_PROMPT
from cement_llm_trainer.sft_generator import _sample_valid_oxides

# Ensure sibling import works whether run as `python scripts/build_v6_dataset.py` or module
import sys

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from build_identity_sft import build_records as build_identity_records  # noqa: E402


def _format_stepwise_math_answer(ox: OxideAnalysis, include_optional: bool) -> str:
    """Format an explicit step-by-step clinker calculation with intermediate arithmetic."""
    res = analyze_clinker(ox, cement=False)
    mod = res["moduli"]
    ph = res["phases"]

    t1 = 2.8 * ox.SiO2
    t2 = 1.18 * ox.Al2O3
    t3 = 0.65 * ox.Fe2O3
    lsf_denom = t1 + t2 + t3
    lsf_pct = 100.0 * ox.CaO / lsf_denom

    sm_denom = ox.Al2O3 + ox.Fe2O3
    sm_val = ox.SiO2 / sm_denom
    am_val = ox.Al2O3 / ox.Fe2O3

    c3s_a = 4.071 * ox.CaO
    c3s_b = 7.600 * ox.SiO2
    c3s_c = 6.718 * ox.Al2O3
    c3s_d = 1.430 * ox.Fe2O3
    c3s_val = c3s_a - c3s_b - c3s_c - c3s_d

    c2s_a = 2.867 * ox.SiO2
    c2s_b = 0.7544 * c3s_val
    c2s_val = c2s_a - c2s_b

    c3a_a = 2.650 * ox.Al2O3
    c3a_b = 1.692 * ox.Fe2O3
    c3a_val = c3a_a - c3a_b

    c4af_val = 3.043 * ox.Fe2O3

    lines = [
        "### 1. Clinker Moduli (Step-by-Step)",
        "**LSF (Lime Saturation Factor, %):**",
        "- Denominator = `2.8 * SiO2 + 1.18 * Al2O3 + 0.65 * Fe2O3`",
        f"  = `2.8 * {ox.SiO2:.2f} + 1.18 * {ox.Al2O3:.2f} + 0.65 * {ox.Fe2O3:.2f}`",
        f"  = `{t1:.4f} + {t2:.4f} + {t3:.4f} = {lsf_denom:.4f}`",
        f"- **LSF** = `100 * {ox.CaO:.2f} / {lsf_denom:.4f}` = **{mod['LSF']:.2f}%**",
        "",
        "**SM (Silica Modulus — dimensionless ratio, not %):**",
        f"- `Al2O3 + Fe2O3 = {ox.Al2O3:.2f} + {ox.Fe2O3:.2f} = {sm_denom:.2f}`",
        f"- **SM** = `{ox.SiO2:.2f} / {sm_denom:.2f}` = **{sm_val:.3f}**",
        "",
        "**AM (Alumina Modulus — dimensionless ratio, not %):**",
        f"- **AM** = `{ox.Al2O3:.2f} / {ox.Fe2O3:.2f}` = **{am_val:.3f}**",
        "",
        "### 2. Bogue Phases (Portland Clinker: C3S, C2S, C3A, C4AF)",
        f"- **C3S** = `4.071*{ox.CaO:.2f} - 7.600*{ox.SiO2:.2f} - 6.718*{ox.Al2O3:.2f} - 1.430*{ox.Fe2O3:.2f}`",
        f"  = `{c3s_a:.3f} - {c3s_b:.3f} - {c3s_c:.3f} - {c3s_d:.3f}` = **{ph['C3S']:.2f}%**",
        f"- **C2S** = `2.867*{ox.SiO2:.2f} - 0.7544*{c3s_val:.3f}` = `{c2s_a:.3f} - {c2s_b:.3f}` = **{ph['C2S']:.2f}%**",
        f"- **C3A** = `2.650*{ox.Al2O3:.2f} - 1.692*{ox.Fe2O3:.2f}` = `{c3a_a:.3f} - {c3a_b:.3f}` = **{ph['C3A']:.2f}%**",
        f"- **C4AF** = `3.043*{ox.Fe2O3:.2f}` = **{c4af_val:.2f}%**",
    ]
    if include_optional:
        lc = res["liquid_content"]
        lc_c3a = 1.13 * c3a_val
        lc_c4af = 1.35 * c4af_val
        lc_k2o = 0.65 * ox.K2O
        lines.extend(
            [
                "",
                "### 3. Liquid Phase at 1450 °C (Lea & Parker)",
                f"- `1.13*C3A + 1.35*C4AF + MgO + Na2O + 0.65*K2O`",
                f"  = `{lc_c3a:.2f} + {lc_c4af:.2f} + {ox.MgO:.2f} + {ox.Na2O:.2f} + {lc_k2o:.2f}` = **{lc:.2f}%**",
            ]
        )
    summary_line = (
        f"**Summary:** LSF = {lsf_pct:.2f}%, SM = {sm_val:.3f}, AM = {am_val:.3f}; "
        f"C3S = {ph['C3S']:.2f}%, C2S = {ph['C2S']:.2f}%, C3A = {ph['C3A']:.2f}%, C4AF = {ph['C4AF']:.2f}%"
    )
    if include_optional:
        summary_line += f"; Liquid = {res['liquid_content']:.2f}%"
    lines.extend(["", summary_line + "."])
    return "\n".join(lines)


def _sample_clinker_oxides(rng: random.Random, four_oxide_only: bool) -> OxideAnalysis:
    ctype = rng.choice(["OPC", "OPC", "SRC", "SBC"])
    ox = _sample_valid_oxides(rng, ctype, is_cement=False)
    if four_oxide_only:
        return OxideAnalysis(SiO2=ox.SiO2, Al2O3=ox.Al2O3, Fe2O3=ox.Fe2O3, CaO=ox.CaO)
    return ox


def build_math_cot_examples(
    count: int,
    seed: int,
    prefix: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (sft_records, grpo_prompts) with deterministic physics.py ground truth."""
    rng = random.Random(seed)
    templates_4 = [
        "Clinker: CaO {CaO}%, SiO2 {SiO2}%, Al2O3 {Al2O3}%, Fe2O3 {Fe2O3}%. Compute LSF, SM, AM and Bogue phases.",
        "Calculate LSF, SM, AM, and Bogue phases (C3S, C2S, C3A, C4AF) for clinker with CaO={CaO}%, SiO2={SiO2}%, Al2O3={Al2O3}%, Fe2O3={Fe2O3}%.",
        "Given clinker oxides CaO {CaO}%, SiO2 {SiO2}%, Al2O3 {Al2O3}%, Fe2O3 {Fe2O3}%, show step-by-step moduli and Bogue phases.",
    ]
    templates_8 = [
        "Clinker assay: CaO={CaO}%, SiO2={SiO2}%, Al2O3={Al2O3}%, Fe2O3={Fe2O3}%, MgO={MgO}%, SO3={SO3}%, Na2O={Na2O}%, K2O={K2O}%. Compute LSF, SM, AM, Bogue phases, and 1450 C liquid content.",
        "Compute step-by-step LSF, SM, AM, Bogue phases, and Lea & Parker liquid phase for clinker: CaO {CaO}%, SiO2 {SiO2}%, Al2O3 {Al2O3}%, Fe2O3 {Fe2O3}%, MgO {MgO}%, SO3 {SO3}%, Na2O {Na2O}%, K2O {K2O}%.",
    ]

    sft_records: list[dict[str, Any]] = []
    grpo_prompts: list[dict[str, Any]] = []

    for i in range(count):
        four_only = (i % 2 == 0)
        # Anchor the first sample to the canonical textbook example
        if i == 0 and prefix == "math_cot_train":
            ox = OxideAnalysis(CaO=65.0, SiO2=21.0, Al2O3=5.0, Fe2O3=3.0)
            four_only = True
        else:
            ox = _sample_clinker_oxides(rng, four_oxide_only=four_only)

        tmpl = templates_4[i % len(templates_4)] if four_only else templates_8[i % len(templates_8)]
        user_msg = tmpl.format(
            CaO=ox.CaO,
            SiO2=ox.SiO2,
            Al2O3=ox.Al2O3,
            Fe2O3=ox.Fe2O3,
            MgO=ox.MgO,
            SO3=ox.SO3,
            Na2O=ox.Na2O,
            K2O=ox.K2O,
        )
        assistant_msg = _format_stepwise_math_answer(ox, include_optional=not four_only)
        res = analyze_clinker(ox, cement=False)
        gt: dict[str, float | None] = {
            "LSF": res["moduli"]["LSF"],
            "SM": round(res["moduli"]["SM"], 3),
            "AM": round(res["moduli"]["AM"], 3),
            "C3S": res["phases"]["C3S"],
            "C2S": res["phases"]["C2S"],
            "C3A": res["phases"]["C3A"],
            "C4AF": res["phases"]["C4AF"],
            "liquid_content": None if four_only else res["liquid_content"],
        }

        messages: list[dict[str, str]] = []
        # Decouple system-prompt presence from 4-oxide vs 8-oxide prompts (50/50 within each)
        if (i // 2) % 2 == 1:
            messages.append({"role": "system", "content": V5_SYSTEM_PROMPT})
        messages.extend(
            [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ]
        )

        sft_records.append(
            {
                "id": f"{prefix}_{i:04d}",
                "category": "clinker_math_cot",
                "messages": messages,
                "ground_truth": gt,
            }
        )

        grpo_prompts.append(
            {
                "id": f"grpo_{prefix}_{i:04d}",
                "prompt": [{"role": "user", "content": user_msg}],
                "ground_truth": gt,
            }
        )

    return sft_records, grpo_prompts


_CONFLICTING_V5_PERSONA_PROMPTS = frozenset(
    {
        "who are you?",
        "what are you?",
        "what can you do?",
    }
)


def _is_conflicting_v5_persona(rec: dict[str, Any]) -> bool:
    if rec.get("category") != "conversational_and_general":
        return False
    for msg in rec.get("messages", []):
        if msg.get("role") == "user":
            return msg.get("content", "").strip().lower() in _CONFLICTING_V5_PERSONA_PROMPTS
    return False


def _maybe_drop_system(rec: dict[str, Any], rng: random.Random, drop_prob: float) -> dict[str, Any]:
    """Drop only the default V5_SYSTEM_PROMPT; preserve JSON-extraction and strict-RAG prompts."""
    msgs = list(rec.get("messages", []))
    if (
        msgs
        and msgs[0].get("role") == "system"
        and msgs[0].get("content") == V5_SYSTEM_PROMPT
        and rng.random() < drop_prob
    ):
        rec = dict(rec)
        rec["messages"] = msgs[1:]
    return rec


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v6 SFT + GRPO datasets.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cot-train", type=int, default=600)
    parser.add_argument("--cot-val", type=int, default=60)
    parser.add_argument("--grpo-count", type=int, default=400)
    parser.add_argument("--identity-repeat", type=int, default=4)
    parser.add_argument("--drop-system-prob", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    math_train, _ = build_math_cot_examples(args.cot_train, seed=args.seed, prefix="math_cot_train")
    math_val, _ = build_math_cot_examples(args.cot_val, seed=args.seed + 101, prefix="math_cot_val")
    # Independent seed so GRPO trains on unseen oxide assays rather than memorized SFT prompts
    _, grpo_rows = build_math_cot_examples(args.grpo_count, seed=args.seed + 202, prefix="unseen")

    identity_records = build_identity_records()
    identity_train: list[dict[str, Any]] = []
    for rep in range(1, args.identity_repeat + 1):
        for rec in identity_records:
            copy = dict(rec)
            copy["id"] = f"{rec['id']}_r{rep}"
            identity_train.append(copy)

    v5_train_path = args.data_dir / "sft_v5_train.jsonl"
    v5_val_path = args.data_dir / "sft_v5_val.jsonl"
    v5_train = [
        _maybe_drop_system(r, rng, args.drop_system_prob)
        for r in _read_jsonl(v5_train_path)
        if not _is_conflicting_v5_persona(r)
    ]
    v5_val = [
        _maybe_drop_system(r, rng, args.drop_system_prob)
        for r in _read_jsonl(v5_val_path)
        if not _is_conflicting_v5_persona(r)
    ]

    v6_train = v5_train + math_train + identity_train
    rng.shuffle(v6_train)
    v6_val = v5_val + math_val

    _write_jsonl(args.data_dir / "identity_sft.jsonl", identity_records)
    _write_jsonl(args.data_dir / "math_cot_sft.jsonl", math_train)
    _write_jsonl(args.data_dir / "sft_v6_train.jsonl", v6_train)
    _write_jsonl(args.data_dir / "sft_v6_val.jsonl", v6_val)
    _write_jsonl(args.data_dir / "grpo_math_prompts.jsonl", grpo_rows)

    print(
        f"Built v6 datasets in {args.data_dir}:\n"
        f"  sft_v6_train.jsonl: {len(v6_train)} rows "
        f"(v5={len(v5_train)}, math_cot={len(math_train)}, identity={len(identity_train)})\n"
        f"  sft_v6_val.jsonl:   {len(v6_val)} rows (v5_val={len(v5_val)}, math_val={len(math_val)})\n"
        f"  grpo_math_prompts.jsonl: {len(grpo_rows)} rows"
    )


if __name__ == "__main__":
    main()
