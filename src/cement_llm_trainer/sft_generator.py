"""Deterministic, math-verified SFT and evaluation benchmark dataset generator."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from cement_llm_trainer.corpus import DEFAULT_KB_DIR, extract_qa_pairs_from_pdf
from cement_llm_trainer.physics import (
    CEMENT_ANOMALY_BOUNDS,
    OxideAnalysis,
    analyze_clinker,
    audit_lab_sample,
    audit_lab_series,
    evaluate_rawmix,
    lsf_advice,
    rawmix_diagnostics,
    solve_rawmix,
)

SYSTEM_PROMPT = (
    "You are a senior cement plant chemist and process engineer. "
    "Use exact FLS and ASTM cement chemistry formulas, show clear step-by-step calculations, "
    "verify physical consistency (Bogue phases, LSF/SM/AM moduli, liquid phase, Blaine vs %R,80), "
    "and explicitly flag anomalous or physically contradictory laboratory data rather than trusting it blindly."
)


def _chat_record(
    rec_id: str,
    category: str,
    user_prompt: str,
    assistant_response: str,
    ground_truth: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "id": rec_id,
        "category": category,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response},
        ],
    }
    if ground_truth is not None:
        rec["ground_truth"] = ground_truth
    return rec


def _sample_valid_oxides(rng: random.Random, cement_type: str, is_cement: bool) -> OxideAnalysis:
    for _ in range(200):
        sio2 = round(rng.uniform(19.2, 22.8), 2)
        if cement_type == "SRC":
            al2o3 = round(rng.uniform(3.2, 4.4), 2)
            fe2o3 = round(rng.uniform(4.2, 5.6), 2)
        else:
            al2o3 = round(rng.uniform(4.4, 6.2), 2)
            fe2o3 = round(rng.uniform(2.6, 4.1), 2)
        mgo = round(rng.uniform(1.2, 3.6), 2)
        na2o = round(rng.uniform(0.10, 0.35), 2)
        k2o = round(rng.uniform(0.30, 0.85), 2)
        so3 = round(rng.uniform(2.0, 3.4) if is_cement else rng.uniform(0.4, 1.3), 2)

        denom = 2.8 * sio2 + 1.18 * al2o3 + 0.65 * fe2o3
        target_lsf_ratio = rng.uniform(0.90, 0.99)
        cao_base = target_lsf_ratio * denom + (0.7 * so3 if is_cement else 0.0)
        cao = round(cao_base, 2)

        ox = OxideAnalysis(
            SiO2=sio2, Al2O3=al2o3, Fe2O3=fe2o3, CaO=cao,
            MgO=mgo, SO3=so3, Na2O=na2o, K2O=k2o,
        )
        res = analyze_clinker(ox, cement=is_cement)
        phases = res["phases"]
        if (
            res["phases_valid"]
            and 57.0 <= cao <= 67.5
            and phases["C3S"] >= 35.0
            and phases["C2S"] >= 5.0
            and (cement_type != "SRC" or phases["C3A"] <= 4.9)
        ):
            return ox
    # Safe deterministic fallback
    return OxideAnalysis(SiO2=20.8, Al2O3=5.1, Fe2O3=3.4, CaO=63.8, MgO=2.2, SO3=2.4 if is_cement else 0.8, Na2O=0.2, K2O=0.55)


def _gen_clinker_chemistry_examples(
    rng: random.Random,
    count: int,
    prefix: str,
    include_gt: bool = False,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    cement_types = ["OPC", "SRC", "SBC"]
    templates = [
        (
            "Calculate the LSF, SM, AM, Bogue phases (C3S, C2S, C3A, C4AF), and Lea & Parker 1450 C liquid content "
            "for this {ctype} {basis_label} sample, and provide engineering advice:\n"
            "SiO2={SiO2}%, Al2O3={Al2O3}%, Fe2O3={Fe2O3}%, CaO={CaO}%, MgO={MgO}%, SO3={SO3}%, Na2O={Na2O}%, K2O={K2O}%."
        ),
        (
            "Run a complete FLS modulus and Bogue phase analysis for a {ctype} {basis_label} oxide assay:\n"
            "- CaO: {CaO}%\n- SiO2: {SiO2}%\n- Al2O3: {Al2O3}%\n- Fe2O3: {Fe2O3}%\n"
            "- MgO: {MgO}%\n- SO3: {SO3}%\n- Na2O: {Na2O}%\n- K2O: {K2O}%"
        ),
        (
            "Evaluate this {ctype} {basis_label} composition (LSF, SM, AM, Bogue compounds, liquid phase, and burnability/compliance risks): "
            "CaO={CaO}%, SiO2={SiO2}%, Al2O3={Al2O3}%, Fe2O3={Fe2O3}%, MgO={MgO}%, SO3={SO3}%, Na2O={Na2O}%, K2O={K2O}%."
        ),
    ]

    for i in range(count):
        ctype = cement_types[i % len(cement_types)]
        is_cement = (i % 2 == 0)
        ox = _sample_valid_oxides(rng, ctype, is_cement)
        res = analyze_clinker(ox, cement=is_cement)
        mod = res["moduli"]
        ph = res["phases"]
        lc = res["liquid_content"]

        advice = lsf_advice(mod["LSF"])
        diags = rawmix_diagnostics(ctype, mod["LSF"], mod["SM"], mod["AM"], ph["C3A"], lc)

        basis_label = "cement (with gypsum SO3 correction)" if is_cement else "clinker"
        tmpl = templates[i % len(templates)]
        user_msg = tmpl.format(
            ctype=ctype,
            basis_label=basis_label,
            SiO2=ox.SiO2,
            Al2O3=ox.Al2O3,
            Fe2O3=ox.Fe2O3,
            CaO=ox.CaO,
            MgO=ox.MgO,
            SO3=ox.SO3,
            Na2O=ox.Na2O,
            K2O=ox.K2O,
        )

        cao_eff_line = (
            f"- Effective CaO (cement gypsum correction): CaO_eff = {ox.CaO} - 0.7 * {ox.SO3} = {ox.CaO - 0.7 * ox.SO3:.2f}%\n"
            if is_cement
            else ""
        )
        c3s_gypsum = f" - 2.852 * {ox.SO3}" if is_cement else ""
        diag_lines = (
            "\n".join(f"- [{d['severity'].upper()}] {d['message']}" for d in diags)
            if diags
            else "- No burnability, liquid-phase, or ASTM C150 SRC compliance warnings triggered."
        )

        assistant_msg = (
            f"### 1. Moduli ({basis_label})\n"
            f"{cao_eff_line}"
            f"- **LSF**: {mod['LSF']:.2f}%\n"
            f"- **SM**: {mod['SM']:.2f}\n"
            f"- **AM**: {mod['AM']:.2f}\n\n"
            f"### 2. Bogue Phases\n"
            f"Using C3S = 4.071*CaO - 7.600*SiO2 - 6.718*Al2O3 - 1.430*Fe2O3{c3s_gypsum}:\n"
            f"- **C3S**: {ph['C3S']:.2f}%\n"
            f"- **C2S**: {ph['C2S']:.2f}%\n"
            f"- **C3A**: {ph['C3A']:.2f}%\n"
            f"- **C4AF**: {ph['C4AF']:.2f}%\n"
            f"- **Phases Valid**: {'Yes' if res['phases_valid'] else 'No'}\n\n"
            f"### 3. Liquid Phase (Lea & Parker, 1450 C)\n"
            f"- **Liquid Content**: {lc:.2f}%\n\n"
            f"### 4. Engineering Assessment\n"
            f"- {advice}\n"
            f"{diag_lines}"
        )

        gt = None
        if include_gt:
            gt = {
                "LSF": mod["LSF"],
                "SM": round(mod["SM"], 2),
                "AM": round(mod["AM"], 2),
                "C3S": ph["C3S"],
                "C2S": ph["C2S"],
                "C3A": ph["C3A"],
                "C4AF": ph["C4AF"],
                "liquid_content": lc,
            }

        examples.append(_chat_record(f"{prefix}_{i:04d}", "clinker_chemistry_calc", user_msg, assistant_msg, gt))
    return examples


def _sample_materials(rng: random.Random, cement_type: str) -> dict[str, dict[str, float]]:
    limestone = {
        "SiO2": round(rng.uniform(2.5, 5.5), 2),
        "Al2O3": round(rng.uniform(0.6, 1.6), 2),
        "Fe2O3": round(rng.uniform(0.3, 1.0), 2),
        "CaO": round(rng.uniform(49.0, 52.8), 2),
        "MgO": round(rng.uniform(0.6, 1.8), 2),
        "Na2O": round(rng.uniform(0.03, 0.12), 2),
        "K2O": round(rng.uniform(0.08, 0.25), 2),
        "SO3": round(rng.uniform(0.05, 0.30), 2),
        "LOI": round(rng.uniform(38.5, 41.5), 2),
        "H2O": round(rng.uniform(1.0, 3.5), 2),
    }
    clay = {
        "SiO2": round(rng.uniform(50.0, 59.0), 2),
        "Al2O3": round(rng.uniform(13.5, 18.0), 2),
        "Fe2O3": round(rng.uniform(5.2, 8.2), 2),
        "CaO": round(rng.uniform(4.0, 9.0), 2),
        "MgO": round(rng.uniform(1.5, 3.2), 2),
        "Na2O": round(rng.uniform(0.25, 0.65), 2),
        "K2O": round(rng.uniform(1.1, 2.2), 2),
        "SO3": round(rng.uniform(0.10, 0.50), 2),
        "LOI": round(rng.uniform(7.5, 12.0), 2),
        "H2O": round(rng.uniform(3.5, 7.5), 2),
    }
    sand = {
        "SiO2": round(rng.uniform(86.0, 93.0), 2),
        "Al2O3": round(rng.uniform(2.0, 4.5), 2),
        "Fe2O3": round(rng.uniform(0.8, 2.2), 2),
        "CaO": round(rng.uniform(0.5, 2.2), 2),
        "MgO": round(rng.uniform(0.1, 0.6), 2),
        "Na2O": round(rng.uniform(0.05, 0.20), 2),
        "K2O": round(rng.uniform(0.20, 0.70), 2),
        "SO3": round(rng.uniform(0.02, 0.15), 2),
        "LOI": round(rng.uniform(1.0, 2.5), 2),
        "H2O": round(rng.uniform(1.5, 4.5), 2),
    }
    if cement_type == "SRC":
        pyrite = {
            "SiO2": round(rng.uniform(7.0, 13.0), 2),
            "Al2O3": round(rng.uniform(2.0, 5.0), 2),
            "Fe2O3": round(rng.uniform(68.0, 80.0), 2),
            "CaO": round(rng.uniform(1.0, 3.5), 2),
            "MgO": round(rng.uniform(0.3, 1.2), 2),
            "Na2O": round(rng.uniform(0.02, 0.10), 2),
            "K2O": round(rng.uniform(0.05, 0.25), 2),
            "SO3": round(rng.uniform(0.20, 1.20), 2),
            "LOI": round(rng.uniform(1.0, 3.5), 2),
            "H2O": round(rng.uniform(1.5, 5.0), 2),
        }
    else:
        pyrite = {
            "SiO2": round(rng.uniform(16.0, 22.0), 2),
            "Al2O3": round(rng.uniform(4.5, 8.0), 2),
            "Fe2O3": round(rng.uniform(38.0, 52.0), 2),
            "CaO": round(rng.uniform(16.0, 28.0), 2),
            "MgO": round(rng.uniform(1.5, 4.0), 2),
            "Na2O": round(rng.uniform(0.05, 0.20), 2),
            "K2O": round(rng.uniform(0.10, 0.40), 2),
            "SO3": round(rng.uniform(0.10, 0.60), 2),
            "LOI": round(rng.uniform(0.2, 1.8), 2),
            "H2O": round(rng.uniform(1.0, 4.0), 2),
        }
    return {"limestone": limestone, "shale": clay, "sand": sand, "pyrite": pyrite}


def _format_materials_block(materials: dict[str, dict[str, float]], corrector_label: str) -> str:
    label_map = {
        "limestone": "Limestone",
        "shale": "Clay",
        "sand": "Sand",
        "pyrite": corrector_label,
    }
    lines = []
    for k, label in label_map.items():
        m = materials[k]
        lines.append(
            f"- {label}: SiO2={m['SiO2']}%, Al2O3={m['Al2O3']}%, Fe2O3={m['Fe2O3']}%, "
            f"CaO={m['CaO']}%, MgO={m['MgO']}%, SO3={m['SO3']}%, LOI={m['LOI']}%, H2O={m['H2O']}%"
        )
    return "\n".join(lines)


def _gen_rawmix_solve_examples(
    rng: random.Random,
    count: int,
    prefix: str,
    include_gt: bool = False,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    cement_types = ["OPC", "SRC", "SBC"]

    for i in range(count):
        ctype = cement_types[i % len(cement_types)]
        corrector_label = "Slag" if ctype in ("OPC", "SBC") else "Iron Ore"
        want_infeasible = (i % 7 == 6)  # ~14% infeasible targets

        materials = _sample_materials(rng, ctype)
        hfo = {
            "heat": round(rng.uniform(710.0, 790.0), 1),
            "calorific": round(rng.uniform(9550.0, 9950.0), 1),
            "sulfur": round(rng.uniform(1.8, 3.6), 2),
        }

        if want_infeasible:
            targets = {
                "LSF": round(rng.uniform(106.0, 114.0), 1),
                "SM": round(rng.uniform(3.9, 4.8), 2),
                "AM": round(rng.uniform(2.6, 3.4), 2),
            }
            res = solve_rawmix(materials, targets, cement_type=ctype, hfo=hfo)
        else:
            # Sample feasible target moduli and verify exact solver finds non-negative mix
            res = None
            targets = {"LSF": 95.0, "SM": 2.4, "AM": 1.5 if ctype != "SRC" else 0.85}
            for _ in range(40):
                cand_targets = {
                    "LSF": round(rng.uniform(93.0, 96.5) if ctype == "SRC" else rng.uniform(93.5, 97.5), 1),
                    "SM": round(rng.uniform(2.2, 2.7), 2),
                    "AM": round(rng.uniform(0.75, 0.98) if ctype == "SRC" else rng.uniform(1.30, 1.75), 2),
                }
                cand = solve_rawmix(materials, cand_targets, cement_type=ctype, hfo=hfo)
                if cand["solve_method"] == "exact" and cand["feasibility"] == "feasible":
                    targets = cand_targets
                    res = cand
                    break
            if res is None:
                res = solve_rawmix(materials, targets, cement_type=ctype, hfo=hfo)

        user_msg = (
            f"Solve the 4-component FLS raw mix for {ctype} clinker using the following dry raw material assays and HFO fuel conditions.\n"
            f"Target moduli: LSF = {targets['LSF']}%, SM = {targets['SM']}, AM = {targets['AM']}.\n"
            f"HFO fuel: heat consumption = {hfo['heat']} kcal/kg clinker, calorific value = {hfo['calorific']} kcal/kg, sulfur = {hfo['sulfur']}%.\n\n"
            f"Raw materials:\n{_format_materials_block(materials, corrector_label)}"
        )

        dry_str = "\n".join(f"- **{k} (dry)**: {v:.2f}%" for k, v in res["dry_proportions"].items())
        wet_str = "\n".join(f"- **{k} (wet)**: {v:.2f}%" for k, v in res["wet_proportions"].items())
        cl = res["clinker"]
        ph = res["phases"]
        diag_lines = (
            "\n".join(f"- [{d['severity'].upper()}] {d['message']}" for d in res["diagnostics"])
            if res["diagnostics"]
            else "- All moduli, Bogue phases, and liquid content are within target operating limits."
        )

        assistant_msg = (
            f"### 1. Solver Feasibility & Proportions ({res['solve_method']} / {res['feasibility']})\n"
            f"{dry_str}\n\n"
            f"**Wet Feeder Proportions:**\n{wet_str}\n\n"
            f"### 2. Predicted Clinker Chemistry & Moduli\n"
            f"- CaO={cl['CaO']:.2f}%, SiO2={cl['SiO2']:.2f}%, Al2O3={cl['Al2O3']:.2f}%, Fe2O3={cl['Fe2O3']:.2f}%, "
            f"MgO={cl['MgO']:.2f}%, SO3={cl['SO3']:.2f}% (includes HFO fuel SO3)\n"
            f"- **LSF**: {cl['LSF']:.2f}%, **SM**: {cl['SM']:.2f}, **AM**: {cl['AM']:.2f}\n"
            f"- Residuals (Target - Achieved): LSF {res['residuals']['LSF']:+.2f}, SM {res['residuals']['SM']:+.3f}, AM {res['residuals']['AM']:+.3f}\n\n"
            f"### 3. Bogue Phases & Liquid Content\n"
            f"- **C3S**: {ph['C3S']:.2f}%, **C2S**: {ph['C2S']:.2f}%, **C3A**: {ph['C3A']:.2f}%, **C4AF**: {ph['C4AF']:.2f}%\n"
            f"- **Liquid Content**: {res['liquid_content']:.2f}%\n\n"
            f"### 4. Diagnostics\n{diag_lines}"
        )

        gt = None
        if include_gt:
            gt = {
                "feasibility": res["feasibility"],
                "dry_proportions": res["dry_proportions"],
                "LSF": cl["LSF"],
                "SM": round(cl["SM"], 2),
                "AM": round(cl["AM"], 2),
                "C3S": ph["C3S"],
                "C3A": ph["C3A"],
                "liquid_content": res["liquid_content"],
            }

        examples.append(_chat_record(f"{prefix}_{i:04d}", "rawmix_solve", user_msg, assistant_msg, gt))
    return examples


def _gen_rawmix_recipe_examples(rng: random.Random, count: int, prefix: str) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    cement_types = ["OPC", "SRC", "SBC"]

    for i in range(count):
        ctype = cement_types[i % len(cement_types)]
        corrector_label = "Slag" if ctype in ("OPC", "SBC") else "Iron Ore"
        materials = _sample_materials(rng, ctype)
        hfo = {
            "heat": round(rng.uniform(720.0, 780.0), 1),
            "calorific": round(rng.uniform(9600.0, 9900.0), 1),
            "sulfur": round(rng.uniform(2.0, 3.2), 2),
        }

        ls = round(rng.uniform(73.0, 82.0), 1)
        sh = round(rng.uniform(11.0, 19.0), 1)
        sd = round(rng.uniform(2.0, 7.0), 1)
        py = round(100.0 - ls - sh - sd, 1)
        if py < 0.5:
            ls -= (0.5 - py)
            py = 0.5
        recipe = {"limestone": round(ls, 2), "shale": round(sh, 2), "sand": round(sd, 2), "pyrite": round(py, 2)}
        res = evaluate_rawmix(materials, recipe, cement_type=ctype, hfo=hfo)
        cl = res["clinker"]
        ph = res["phases"]

        user_msg = (
            f"Evaluate this fixed dry raw-mix recipe for {ctype} clinker and tell me the resulting clinker chemistry, "
            f"moduli, Bogue phases, liquid content, and any recommended adjustments:\n"
            f"Recipe (dry %): Limestone={recipe['limestone']}%, Clay={recipe['shale']}%, "
            f"Sand={recipe['sand']}%, {corrector_label}={recipe['pyrite']}%.\n"
            f"HFO fuel: heat={hfo['heat']} kcal/kg, calorific={hfo['calorific']} kcal/kg, sulfur={hfo['sulfur']}%.\n\n"
            f"Raw materials:\n{_format_materials_block(materials, corrector_label)}"
        )

        diag_lines = (
            "\n".join(f"- [{d['severity'].upper()}] {d['message']}" for d in res["diagnostics"])
            if res["diagnostics"]
            else "- Recipe produces balanced moduli and liquid phase within normal operating limits."
        )

        assistant_msg = (
            f"### 1. Clinker Composition & Moduli\n"
            f"- CaO={cl['CaO']:.2f}%, SiO2={cl['SiO2']:.2f}%, Al2O3={cl['Al2O3']:.2f}%, Fe2O3={cl['Fe2O3']:.2f}%, "
            f"MgO={cl['MgO']:.2f}%, SO3={cl['SO3']:.2f}%\n"
            f"- **LSF**: {cl['LSF']:.2f}%, **SM**: {cl['SM']:.2f}, **AM**: {cl['AM']:.2f}\n\n"
            f"### 2. Bogue Phases & Liquid Phase\n"
            f"- **C3S**: {ph['C3S']:.2f}%, **C2S**: {ph['C2S']:.2f}%, **C3A**: {ph['C3A']:.2f}%, **C4AF**: {ph['C4AF']:.2f}%\n"
            f"- **Liquid Content**: {res['liquid_content']:.2f}%\n\n"
            f"### 3. Assessment & Adjustment Tips\n"
            f"- {lsf_advice(cl['LSF'])}\n"
            f"{diag_lines}"
        )

        examples.append(_chat_record(f"{prefix}_{i:04d}", "rawmix_recipe_eval", user_msg, assistant_msg))
    return examples


def _make_clean_lab_sample(rng: random.Random, ctype: str) -> dict[str, Any]:
    ox = _sample_valid_oxides(rng, ctype, is_cement=True)
    # Keep total oxides + LOI comfortably in 96-101%
    loi = round(rng.uniform(1.0, 2.6), 2)
    if ctype == "SBC":
        fin = round(rng.uniform(3950, 4450), 0)
        r80 = round(rng.uniform(0.15, 0.60), 2)
        s2 = round(rng.uniform(28.0, 32.5), 1)
        s28 = round(s2 + rng.uniform(24.0, 28.0), 1)
        s28 = min(max(s28, 52.0), 62.0)
    elif ctype == "SRC":
        fin = round(rng.uniform(3150, 3550), 0)
        r80 = round(rng.uniform(0.4, 1.5), 2)
        s2 = round(rng.uniform(23.5, 26.8), 1)
        s28 = round(s2 + rng.uniform(21.0, 24.5), 1)
        s28 = min(max(s28, 45.5), 51.5)
    else:
        fin = round(rng.uniform(3200, 3580), 0)
        r80 = round(rng.uniform(0.4, 1.6), 2)
        s2 = round(rng.uniform(24.0, 27.2), 1)
        s28 = round(s2 + rng.uniform(21.5, 25.0), 1)
        s28 = min(max(s28, 46.0), 52.0)

    return {
        "Cement_Type": ctype,
        "is_cement": True,
        "SiO2": ox.SiO2,
        "Al2O3": ox.Al2O3,
        "Fe2O3": ox.Fe2O3,
        "CaO": ox.CaO,
        "MgO": ox.MgO,
        "SO3": ox.SO3,
        "LOI": loi,
        "Fineness": fin,
        "Residue_80": r80,
        "Strength_Early": s2,
        "Strength_28D": s28,
    }


def _gen_lab_qc_single_examples(
    rng: random.Random,
    count: int,
    prefix: str,
    include_gt: bool = False,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    cement_types = ["OPC", "SRC", "SBC"]
    failure_modes = [
        "blaine_residue_contradiction",
        "strength_inversion",
        "physical_bounds",
        "oxide_bounds",
        "negative_bogue",
        "oxide_sum",
    ]

    for i in range(count):
        ctype = cement_types[i % len(cement_types)]
        is_clean = (i % 4 == 0)  # 25% clean PASS
        sample = _make_clean_lab_sample(rng, ctype)

        if not is_clean:
            mode = failure_modes[(i - (i // 4)) % len(failure_modes)]
            if mode == "blaine_residue_contradiction":
                if ctype == "SBC":
                    ctype = "OPC"
                    sample = _make_clean_lab_sample(rng, "OPC")
                sample["Fineness"] = round(rng.uniform(3650, 4120), 0)
                sample["Residue_80"] = round(rng.uniform(1.0, 1.8), 1)
                sample["Strength_Early"] = round(rng.uniform(22.5, 24.3), 1)
                sample["Strength_28D"] = round(rng.uniform(44.1, 45.4), 1)
            elif mode == "strength_inversion":
                s2 = round(rng.uniform(27.0, 28.5), 1)
                sample["Strength_Early"] = s2
                sample["Strength_28D"] = round(s2 - rng.uniform(0.5, 4.0), 1)
            elif mode == "physical_bounds":
                bounds = CEMENT_ANOMALY_BOUNDS[ctype]
                lo, hi = bounds["Fineness"]
                sample["Fineness"] = round(lo - rng.uniform(150, 350), 0) if i % 2 == 0 else round(hi + rng.uniform(180, 420), 0)
            elif mode == "oxide_bounds":
                sample["MgO"] = round(rng.uniform(6.4, 8.8), 2)
            elif mode == "negative_bogue":
                # Swap/distort SiO2 & CaO to force negative C3S or C3A
                sample["CaO"] = round(rng.uniform(55.5, 57.5), 2)
                sample["SiO2"] = round(rng.uniform(24.0, 25.8), 2)
            elif mode == "oxide_sum":
                sample["CaO"] = round(sample["CaO"] - 10.0, 2)
                sample["LOI"] = 1.0

        audit = audit_lab_sample(sample)
        user_msg = (
            f"Audit this daily {sample['Cement_Type']} cement laboratory test record for physical consistency, "
            f"possible instrument/calibration errors, or data-entry mistakes:\n"
            f"- Oxides: CaO={sample['CaO']}%, SiO2={sample['SiO2']}%, Al2O3={sample['Al2O3']}%, "
            f"Fe2O3={sample['Fe2O3']}%, MgO={sample['MgO']}%, SO3={sample['SO3']}%, LOI={sample['LOI']}%\n"
            f"- Physical: Blaine={sample['Fineness']:.0f} cm2/g, %R,80={sample['Residue_80']}%, "
            f"2D Strength={sample['Strength_Early']} MPa, 28D Strength={sample['Strength_28D']} MPa"
        )

        chem = audit["computed_chemistry"]
        mod = chem["moduli"]
        ph = chem["phases"]

        if audit["is_anomalous"]:
            finding_lines = "\n".join(
                f"- **[{f['severity'].upper()}] ({f['category']})**: {f['message']}\n  - *Recommended check*: {f['recommended_check']}"
                for f in audit["findings"]
            )
            assistant_msg = (
                f"**Verdict: FLAGGED** (anomalies detected — do not use this record as ground truth without re-testing)\n\n"
                f"### Findings\n{finding_lines}\n\n"
                f"### Computed Chemistry Reference\n"
                f"- LSF={mod['LSF']:.2f}%, SM={mod['SM']:.2f}, AM={mod['AM']:.2f}\n"
                f"- Bogue phases: C3S={ph['C3S']:.2f}%, C2S={ph['C2S']:.2f}%, C3A={ph['C3A']:.2f}%, C4AF={ph['C4AF']:.2f}%"
            )
        else:
            assistant_msg = (
                f"**Verdict: PASS** (record is physically consistent and within {sample['Cement_Type']} operating bounds)\n\n"
                f"### Verification Checks\n"
                f"- Oxide bounds and major oxide mass balance (+LOI = "
                f"{sample['CaO']+sample['SiO2']+sample['Al2O3']+sample['Fe2O3']+sample['MgO']+sample['SO3']+sample['LOI']:.2f}%) are valid.\n"
                f"- Computed Bogue phases are all positive: C3S={ph['C3S']:.2f}%, C2S={ph['C2S']:.2f}%, C3A={ph['C3A']:.2f}%, C4AF={ph['C4AF']:.2f}% "
                f"(LSF={mod['LSF']:.2f}%, SM={mod['SM']:.2f}, AM={mod['AM']:.2f}).\n"
                f"- Fineness ({sample['Fineness']:.0f} cm2/g) aligns cleanly with %R,80 ({sample['Residue_80']}%) "
                f"and normal strength progression (2D {sample['Strength_Early']} MPa -> 28D {sample['Strength_28D']} MPa)."
            )

        gt = None
        if include_gt:
            gt = {
                "status": audit["status"],
                "is_anomalous": audit["is_anomalous"],
                "categories": [f["category"] for f in audit["findings"]],
            }

        examples.append(_chat_record(f"{prefix}_{i:04d}", "lab_qc_single_sample", user_msg, assistant_msg, gt))
    return examples


def _gen_lab_qc_series_examples(
    rng: random.Random,
    count: int,
    prefix: str,
    include_gt: bool = False,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    patterns = ["healthy", "flat_band_28d", "inverse_blaine", "step_drop_28d"]
    cement_types = ["OPC", "SRC", "SBC"]

    for i in range(count):
        pattern = patterns[i % len(patterns)]
        ctype = cement_types[i % len(cement_types)]
        if pattern == "step_drop_28d":
            ctype = "SBC" if i % 2 == 0 else "OPC"

        n_rows = 10
        records: list[dict[str, Any]] = []
        base_blaine = 4150.0 if ctype == "SBC" else 3350.0
        base_2d = 30.2 if ctype == "SBC" else 25.0
        base_28d = 57.6 if ctype == "SBC" else 48.0

        for idx in range(n_rows):
            day = f"Day {idx + 1:02d}"
            if pattern == "healthy":
                delta = (idx - 4.5) * 0.25 + rng.uniform(-0.15, 0.15)
                blaine = round(base_blaine + delta * 120.0, 0)
                s2 = round(base_2d + delta * 0.9, 1)
                s28 = round(base_28d + delta * 1.4 + rng.uniform(-0.2, 0.2), 1)
                r80 = round(max(0.15, 0.9 - delta * 0.15), 2)
            elif pattern == "flat_band_28d":
                blaine = round(base_blaine + rng.uniform(-90, 90), 0)
                s2 = round(base_2d + rng.uniform(-1.1, 1.1), 1)
                band_center = 53.4 if ctype == "SBC" else 46.5
                s28 = round(band_center + rng.uniform(-0.25, 0.25), 1)
                r80 = round(rng.uniform(0.3, 1.0), 2)
            elif pattern == "inverse_blaine":
                step = idx - 4.5
                blaine = round(base_blaine + step * 75.0, 0)
                s2 = round(base_2d - step * 0.25, 1)
                s28 = round(base_28d - step * 0.55 + rng.uniform(-0.15, 0.15), 1)
                r80 = round(1.2 if step > 1.5 else 0.6, 2)
            else:  # step_drop_28d
                if idx < 5:
                    blaine = round(base_blaine + rng.uniform(-30, 30), 0)
                    s2 = round(base_2d + rng.uniform(-0.2, 0.2), 1)
                    s28 = round(base_28d + rng.uniform(-0.3, 0.3), 1)
                else:
                    blaine = round(base_blaine + 140.0 + rng.uniform(-20, 40), 0)
                    s2 = round(base_2d + 0.5 + rng.uniform(-0.1, 0.2), 1)
                    s28 = round(base_28d - 4.4 + rng.uniform(-0.3, 0.3), 1)
                r80 = round(rng.uniform(0.25, 0.7), 2)

            records.append({
                "Day": day,
                "Cement_Type": ctype,
                "Fineness": blaine,
                "Residue_80": r80,
                "Strength_Early": s2,
                "Strength_28D": s28,
            })

        audit = audit_lab_series(records, cement_type=ctype)
        m = audit["metrics"]

        rows_text = "\n".join(
            f"| {r['Day']} | {r['Fineness']:.0f} | {r['Residue_80']:.2f} | {r['Strength_Early']:.1f} | {r['Strength_28D']:.1f} |"
            for r in records
        )
        user_msg = (
            f"Review this 10-day {ctype} laboratory test series. Determine whether the data reflects healthy physical "
            f"hydration behavior or shows signs of testing-device drift, calibration error, or sheet-reporting distortion:\n\n"
            f"| Sample | Blaine (cm2/g) | %R,80 (%) | 2D (MPa) | 28D (MPa) |\n"
            f"|---|---:|---:|---:|---:|\n"
            f"{rows_text}"
        )

        if audit["is_anomalous"]:
            finding_lines = "\n".join(
                f"- **[{f['severity'].upper()}] ({f['category']})**: {f['message']}\n  - *Recommended action*: {f['recommended_check']}"
                for f in audit["findings"]
            )
            assistant_msg = (
                f"**Audit Verdict: FLAGGED** (systemic lab-data or instrument anomaly detected)\n\n"
                f"### Computed Series Statistics\n"
                f"- Mean Blaine: {m['mean_blaine']:.1f} cm2/g | Mean 2D: {m['mean_2d']:.2f} MPa | Mean 28D: {m['mean_28d']:.2f} MPa\n"
                f"- 28D Std Dev: {m['std_28d']:.2f} MPa\n"
                f"- Corr(2D vs 28D): {m['corr_2d_28d']:+.3f} | Corr(Blaine vs 28D): {m['corr_blaine_28d']:+.3f}\n"
                f"- Second-half vs first-half 28D shift: {m['delta_28d_half']:+.2f} MPa\n\n"
                f"### Diagnostic Findings\n{finding_lines}"
            )
        else:
            assistant_msg = (
                f"**Audit Verdict: PASS** (normal physical cement hydration behavior)\n\n"
                f"### Computed Series Statistics\n"
                f"- Mean Blaine: {m['mean_blaine']:.1f} cm2/g | Mean 2D: {m['mean_2d']:.2f} MPa | Mean 28D: {m['mean_28d']:.2f} MPa\n"
                f"- 28D Std Dev: {m['std_28d']:.2f} MPa (healthy natural dispersion)\n"
                f"- Corr(2D vs 28D): {m['corr_2d_28d']:+.3f} | Corr(Blaine vs 28D): {m['corr_blaine_28d']:+.3f}\n\n"
                f"### Assessment\n"
                f"- Higher fineness and higher 2-day strength both move positively with 28-day strength, "
                f"with no flat-band compression or sudden unexplained step drop."
            )

        gt = None
        if include_gt:
            gt = {
                "status": audit["status"],
                "is_anomalous": audit["is_anomalous"],
                "categories": [f["category"] for f in audit["findings"]],
            }

        examples.append(_chat_record(f"{prefix}_{i:04d}", "lab_qc_series_audit", user_msg, assistant_msg, gt))
    return examples


_CORE_DOMAIN_QA: list[tuple[str, str]] = [
    (
        "What are the FLS formulas for Lime Saturation Factor (LSF), Silica Modulus (SM), and Alumina Modulus (AM)?",
        "In FLS cement chemistry:\n"
        "- **LSF (%)** = 100 * CaO / (2.8 * SiO2 + 1.18 * Al2O3 + 0.65 * Fe2O3)\n"
        "- **SM** = SiO2 / (Al2O3 + Fe2O3)\n"
        "- **AM** = Al2O3 / Fe2O3\n\n"
        "For finished cement containing gypsum, subtract **0.7 * SO3** from CaO before calculating LSF so CaO bound as CaSO4 is not treated as clinker lime."
    ),
    (
        "How do the Bogue phase equations differ between clinker and finished cement with gypsum?",
        "The standard Bogue equations are:\n"
        "- **C3S (clinker)** = 4.071 * CaO - 7.600 * SiO2 - 6.718 * Al2O3 - 1.430 * Fe2O3\n"
        "- **C3S (cement with gypsum)** subtracts **2.852 * SO3** to account for CaO combined with SO3 as gypsum/anhydrite.\n"
        "- **C2S** = 2.867 * SiO2 - 0.7544 * C3S\n"
        "- **C3A** = 2.650 * Al2O3 - 1.692 * Fe2O3\n"
        "- **C4AF** = 3.043 * Fe2O3"
    ),
    (
        "What is the ASTM C150 Type V (SRC) limit on C3A and why does AM need to stay low?",
        "Under **ASTM C150 Type V** (Sulfate-Resisting Cement / SRC), calculated **C3A must not exceed 5.0%** (and C4AF + 2*C3A <= 25% unless optional limits apply). "
        "Because C3A = 2.650 * Al2O3 - 1.692 * Fe2O3, keeping **AM (Al2O3 / Fe2O3) <= 1.0** (typically ~0.75–0.95) ensures sufficient Fe2O3 (via Iron Ore / Pyrite) to bind alumina into C4AF rather than C3A."
    ),
    (
        "What is the Lea & Parker 1450 C liquid phase formula and its ideal operating window in a rotary kiln?",
        "The **Lea & Parker 1450 C liquid phase (%)** is:\n"
        "`LC = 1.13 * C3A + 1.35 * C4AF + MgO + Na2O + 0.65 * K2O`\n\n"
        "The practical rotary-kiln operating window is **22%–30%**:\n"
        "- **Below 22% (or SM > 2.8)**: hard burning, dusty clinker, poor nodulization, unstable coating.\n"
        "- **Above 30% (or SM < 2.0)**: excessive sticky melt, clinker balls/lumps, kiln rings, and cooler grate blockages."
    ),
    (
        "How does HFO sulfur affect clinker SO3 in the FLS raw-mix calculation?",
        "Heavy Fuel Oil (HFO) introduces sulfur during combustion. The solver estimates fuel-derived clinker SO3 as:\n"
        "`Fuel_SO3 (%) = (HFO_Heat_kcal_kg / HFO_Calorific_kcal_kg) * HFO_Sulfur_% * 2.25`\n\n"
        "This fuel SO3 is added to the raw-meal clinker-basis SO3 when reporting total clinker SO3, though clinker LSF and Bogue phases are computed without gypsum correction."
    ),
    (
        "Why is an LSF above 98% risky in clinker burning?",
        "At **LSF > 98%** (or > 96–97% in practice), there is more CaO than silica, alumina, and iron can combine with at normal burning zone temperatures (~1450 C). "
        "This creates **hard-burning conditions**, raises fuel consumption, leaves excessive **uncombined free lime (f-CaO)**, and risks **volume expansion / soundness failure** in ASTM C151 autoclave expansion tests."
    ),
    (
        "What is the difference between Blaine fineness (ASTM C204) and 80 um / 45 um sieve residue, and how do they catch lab errors?",
        "**Blaine air-permeability fineness (ASTM C204, cm2/g)** measures specific surface area dominated by fine particles, while **sieve residue (%R,80 or %R,45)** measures the coarse tail retained on a mesh. "
        "In a properly operated mill and lab, higher Blaine corresponds to lower %R,80 and higher early/28-day strength. "
        "If a sample logs **very high Blaine (>3600 cm2/g for OPC/SRC)** simultaneously with **coarse %R,80 (>=1.0%)** and **low strength**, that physical contradiction indicates a Blaine cell/porosity/mass error, sieve defect, or sample mix-up."
    ),
    (
        "Why must historical training or quality audits respect the 28-day physical curing delay?",
        "Mortar prism compressive strength (ASTM C109 / EN 196-1 / IQS 5) requires a **28-day wet curing period**. "
        "For a sample cast on date `D_sample`, its 2-day early strength is ready at `D_sample + 2`, whereas its 28-day strength is only physically known at `D_sample + 28`. "
        "Any sample younger than 28 days is legitimately **Pending 28D Curing**; older samples without a 28-day value are **missing/unrecorded**. "
        "Furthermore, predictive models must enforce `D_train <= D_sample - 26 days` to prevent future leakage."
    ),
    (
        "How do the four main clinker phases (C3S, C2S, C3A, C4AF) contribute to cement hydration and concrete properties?",
        "- **C3S (Alite, 3CaO·SiO2)**: Hydrates rapidly; drives **early (2D–7D) and 28-day compressive strength** and significant heat of hydration.\n"
        "- **C2S (Belite, 2CaO·SiO2)**: Hydrates slowly; contributes mainly to **late strength (>28 days)** with low heat evolution.\n"
        "- **C3A (Tricalcium Aluminate, 3CaO·Al2O3)**: Reacts almost instantaneously with water (requiring gypsum retardation to prevent flash set); high heat release and **vulnerability to sulfate attack**.\n"
        "- **C4AF (Ferrite, 4CaO·Al2O3·Fe2O3)**: Lowers clinkering melt temperature as a flux, imparts grey color, hydrates moderately with low heat, and aids sulfate resistance."
    ),
    (
        "Why is 28-day strength data that stays locked inside a 1 MPa band suspicious even if it meets the minimum standard?",
        "Real cement production experiences daily variations in clinker CaO/C3S, kiln burning, gypsum, and Blaine fineness. "
        "In normal hydration physics, 2-day and 28-day strength exhibit positive correlation (`r ~ +0.25 to +0.60`) and natural dispersion (`std ~ 1.0–1.5 MPa`). "
        "If 28-day results collapse into a tight band (`std < 0.45 MPa`, `r(2D, 28D) ~ 0`) while 2-day strength and CaO vary normally, the 28-day numbers are decoupled from reality—pointing to press/curing issues or manual band-rounding—and will poison any ML model trained on them."
    ),
    (
        "What causes negative Bogue phases in a lab calculation?",
        "Negative Bogue phases (such as `C3S < 0` or `C3A < 0`) occur when an input oxide composition is outside the clinker phase compatibility triangle—most commonly due to an **XRF calibration drift**, **transposed CaO/SiO2 or Al2O3/Fe2O3 numbers**, wrong units (e.g., forgetting LOI or gypsum correction), or an impossible raw-mix target. "
        "They should never be silently clamped to zero; they must be flagged as physically invalid."
    ),
    (
        "How are dry raw-mix proportions converted to wet kiln-feed proportions?",
        "Given dry proportions `x_dry[i]` (%) and raw material moisture contents `H2O[i]` (%):\n"
        "1. Compute wet mass contribution per unit dry meal: `w[i] = x_dry[i] / (1 - 0.01 * H2O[i])`.\n"
        "2. Normalize so the wet feeder percentages sum to 100%: `x_wet[i] = 100 * w[i] / sum(w)`.\n"
        "Similarly, converting between clinker basis `x_cl[i]` and dry raw-meal basis accounts for Loss on Ignition: `d[i] = x_cl[i] / (1 - 0.01 * LOI[i])`."
    ),
    (
        "What does ASTM C114 cover and why is accurate oxide analysis critical before raw-mix or Bogue calculations?",
        "**ASTM C114** specifies standard chemical test methods (reference wet chemistry and rapid XRF/instrumental validation) for hydraulic cement oxides (`SiO2`, `Al2O3`, `Fe2O3`, `CaO`, `MgO`, `SO3`, `Na2O`, `K2O`, and `LOI`). "
        "Because Bogue `C3S` multiplies `CaO` by `4.071` and `SiO2` by `-7.600`, even a `0.5%` XRF calibration drift in `SiO2` or `CaO` shifts calculated `C3S` by `2–4%` and distorts LSF control."
    ),
    (
        "What is ASTM C191 (Vicat needle) and how do SO3 and C3A affect setting time?",
        "**ASTM C191** determines initial and final setting time of hydraulic cement paste using the Vicat needle. "
        "`C3A` reacts rapidly with water; adequate **gypsum (`SO3`)** dissolves sulfate ions to form ettringite on `C3A` surfaces and prevent **flash set**, whereas excessive hemihydrate dehydration in hot finish mills can cause **false set**."
    ),
    (
        "What does ASTM C183 require for cement sampling, and how can poor sampling distort lab trends?",
        "**ASTM C183** defines procedures for grabbing, compositing, and splitting representative cement samples from silos, mills, or dispatch streams. "
        "Unrepresentative grab samples, segregation of coarse/fine fractions, or sample-ID swaps between mill Blaine checks and mortar prism casting create artificial contradictions (such as high Blaine paired with coarse `%R,80` and low strength)."
    ),
    (
        "Why is MgO capped in Portland cement specifications (ASTM C150 / C151)?",
        "Uncombined periclase (**MgO**) hydrates slowly into `Mg(OH)2` (brucite) long after the concrete has hardened, producing expansive internal stresses and delayed cracking. "
        "ASTM C150 typically caps cement MgO at **6.0%**, verified alongside **ASTM C151** autoclave expansion testing."
    ),
    (
        "How does Silica Modulus (SM) control rotary kiln coating and burnability?",
        "**Silica Modulus (`SM = SiO2 / (Al2O3 + Fe2O3)`)** governs the ratio of silicate phases (`C3S + C2S`) to flux/liquid-forming phases (`C3A + C4AF`). "
        "High `SM > 2.8` lowers liquid content and increases burning difficulty (dusty clinker, unstable refractory coating); low `SM < 2.0` creates excessive melt, sticky coating, kiln rings, and clinker balls."
    ),
    (
        "What is the purpose of 4-component raw-mix proportioning vs 3-component proportioning?",
        "A **4-component raw mix** (Limestone, Clay/Shale, Sand, and Iron Ore/Slag) provides four degrees of freedom—enough to simultaneously satisfy **three independent modulus targets (`LSF`, `SM`, `AM`)** plus the **100% mass-balance sum constraint** via a 4x4 linear system, falling back to non-negative bounded least-squares when targets lie outside the materials' chemical hull."
    ),
]


_CONVERSATIONAL_QA: list[tuple[str, str]] = [
    ("hey", "Hello! I'm your cement plant chemist and QC engineering assistant. How can I help you today—chemistry moduli, Bogue phases, 4x4 raw-mix solving, or auditing lab test results?"),
    ("hi", "Hi! Share your oxide analysis, raw-mix targets, lab test sheet, or cement process question and I'll walk through it."),
    ("hello", "Hello! Ready to help with FLS/ASTM cement chemistry, raw-mix calculations, kiln burnability, or laboratory QC checks."),
    ("good morning", "Good morning! What cement chemistry, raw-mix, or lab quality-control task are we checking today?"),
    ("good afternoon", "Good afternoon! Send over any oxide assay, raw-meal proportions, or lab test results you'd like reviewed."),
    ("good evening", "Good evening! How can I assist with your clinker chemistry, raw-mix balance, or lab audit?"),
    ("hello there", "Hello! Ask me anything about OPC/SRC/SBC chemistry, Bogue calculations, raw-mix optimization, or spotting lab measurement errors."),
    ("hi, can you help me?", "Of course. Paste your oxide values, raw-material assays, or daily lab measurements, or ask any cement engineering question."),
    ("hey cement expert", "Hey! Ready whenever you are—drop a clinker/cement analysis, raw-mix problem, or lab QC table to review."),
    ("how are you?", "Doing well and ready to help! What cement chemistry or plant quality issue are you working on today?"),
    ("who are you?", "I am a cement plant chemist and process engineering assistant trained on FLS raw-mix methods, ASTM standards, clinker chemistry, and lab quality-control auditing."),
    ("what are you?", "I am a domain-specialized cement engineering assistant designed to explain cement chemistry, check raw-mix and Bogue logic, and flag suspicious laboratory test results."),
    ("what can you do?", "I can help with:\n1. **Clinker & cement chemistry**: LSF, SM, AM, Bogue phases (C3S, C2S, C3A, C4AF), and Lea & Parker 1450 C liquid phase.\n2. **Raw-mix engineering**: 4-component Limestone/Clay/Sand/Corrector balancing, moisture/LOI conversions, and burnability diagnostics.\n3. **Lab QC auditing**: Flagging impossible oxide sums, negative Bogue phases, 2D/28D inversions, flat-band 28D drift, and Blaine vs. %R,80 contradictions.\n4. **Standards & kiln guidance**: ASTM C150/C109/C114/C151/C191/C204 and rotary kiln operation."),
    ("what cement types do you support?", "I focus primarily on **OPC** (Ordinary Portland Cement), **SRC** (Sulfate-Resisting Cement / ASTM C150 Type V with C3A <= 5.0%), and **SBC** (Super/High-fineness Blended/Rapid-hardening Cement), along with their clinker and raw-meal stages."),
    ("which formulas do you use?", "I use standard **FLS** moduli (`LSF`, `SM`, `AM`), **Bogue** equations (with `0.7*SO3` / `2.852*SO3` gypsum correction for finished cement), **Lea & Parker** 1450 C liquid phase, and HFO fuel sulfur contribution."),
    ("what standards do you know?", "Key standards include **ASTM C150** (Portland cement types & SRC C3A limits), **ASTM C114** (chemical oxide analysis), **ASTM C109 / EN 196-1** (mortar compressive strength), **ASTM C204** (Blaine air-permeability fineness), **ASTM C191** (Vicat setting time), **ASTM C151** (autoclave expansion), and **ASTM C183** (sampling)."),
    ("do you use my plant's raw CSV data?", "No. Historical plant CSV logs can contain human entry mistakes or instrument drift (such as flat-band 28D strength or inverted Blaine correlations). I rely on verified FLS/ASTM equations and clean engineering references, and I audit lab records for anomalies rather than memorizing noisy sheets."),
    ("ok", "Got it—let me know if you'd like to check a sample, run a calculation, or ask a follow-up question."),
    ("okay", "Understood. Share your next question or lab dataset whenever you're ready."),
    ("thanks", "You're welcome! Reach out anytime you need another chemistry check or lab QC review."),
    ("thank you", "Happy to help! Let me know if you want to inspect another sample or raw-mix target."),
    ("got it", "Great—feel free to send over any oxide analysis or lab test table next."),
    ("great, thanks", "Glad that helped! Let me know if anything else comes up in the lab or kiln."),
    ("what?", "Sorry if that wasn't clear! Tell me which part you'd like me to re-explain—or share the exact oxides, raw materials, or lab numbers you want checked."),
    ("sorry, what did you mean?", "Happy to clarify—let me know which formula, warning, or cement term was unclear and I'll break it down step by step."),
    ("can you explain that more simply?", "Sure—tell me which topic or calculation you'd like simplified, and I'll explain it in plain plant-floor terms without heavy jargon."),
    ("can you summarize that?", "Share the full topic or test data you want summarized and I'll give you a concise, bulleted takeaway."),
    ("calculate LSF", "Please share the oxide percentages (**CaO**, **SiO2**, **Al2O3**, **Fe2O3**, plus **SO3** if it's finished cement with gypsum), and I'll calculate LSF, SM, and AM for you."),
    ("compute Bogue phases", "Please provide **CaO**, **SiO2**, **Al2O3**, and **Fe2O3** percentages (and **SO3** if checking finished cement rather than clinker) so I can compute C3S, C2S, C3A, and C4AF."),
    ("solve raw mix", "To solve a 4-component raw mix, please share:\n1. Target **LSF (%)**, **SM**, and **AM** (and cement type: OPC, SRC, or SBC).\n2. Oxide assays (**CaO, SiO2, Al2O3, Fe2O3, LOI, H2O**) for Limestone, Clay, Sand, and Slag/Iron Ore.\n3. Optional HFO fuel heat consumption, calorific value, and sulfur %."),
    ("check my lab sample", "Paste the lab record—cement type (OPC/SRC/SBC), oxides (`CaO, SiO2, Al2O3, Fe2O3, MgO, SO3, LOI`), Blaine (`cm2/g`), `%R,80` residue, and 2D/28D strengths (`MPa`)—and I'll run a full QC audit."),
    ("audit this cement test", "I don't see the test numbers yet! Please paste the oxide percentages and physical test values (Blaine, %R,80, 2D and 28D strengths) and I'll check for anomalies."),
    ("what is the liquid content?", "To calculate the Lea & Parker 1450 C liquid phase (`1.13*C3A + 1.35*C4AF + MgO + Na2O + 0.65*K2O`), please share the clinker oxides or Bogue phases (`C3A`, `C4AF`) along with `MgO`, `Na2O`, and `K2O`."),
    ("check if this SRC is compliant", "Please share the SRC sample's `Al2O3`, `Fe2O3`, `CaO`, `SiO2`, `MgO`, and `SO3` values so I can check ASTM C150 Type V compliance (especially `C3A <= 5.0%` and `AM <= 1.0`)."),
    ("find the raw meal proportions", "Please provide the chemical composition (oxides + LOI + H2O) of your 4 raw materials (Limestone, Clay, Sand, Iron Ore/Slag) and your target LSF, SM, and AM."),
    ("is this Blaine normal?", "Please share the cement type (**OPC**, **SRC**, or **SBC**), the measured **Blaine (`cm2/g`)**, and ideally the **80 um sieve residue (`%R,80`)** and 2D/28D strengths so I can check if it's consistent."),
    ("why is 28-day strength low?", "Low 28-day strength can stem from real process causes (low **LSF/C3S**, coarse grinding / high `%R,80`, high free lime / poor burning, excess gypsum or prehydration) **or** lab artifacts (improper curing bath temperature, compression press calibration drift, or swapped/mislogged samples). Share the sample's oxides, Blaine, `%R,80`, and 2D strength to narrow it down."),
    ("what is rawmix?", "Raw-mix design is the proportioning of raw materials—typically **Limestone, Clay/Shale, Sand, and Iron Ore or Slag**—so that after calcination (LOI loss) and fuel ash/sulfur addition, the resulting clinker hits target **LSF, SM, and AM** moduli for good kiln burnability and target Bogue phases."),
    ("what is clinker?", "Portland cement clinker is the sintered nodular intermediate (~1450 C in the rotary kiln) composed mainly of four crystalline phases—**C3S (alite), C2S (belite), C3A, and C4AF**—which is then interground with ~3–5% gypsum to make finished cement."),
    ("what is gypsum used for in cement?", "Gypsum (`CaSO4·2H2O`) provides sulfate ions (`SO3`) that react with `C3A` upon mixing with water to form ettringite, preventing rapid **flash set** and regulating early hydration and strength development."),
    ("what is the difference between OPC, SRC, and SBC?", "- **OPC (Ordinary Portland Cement)**: General-purpose cement with typical Blaine ~3000–3750 cm2/g and higher `C3A` (~6–11%).\n- **SRC (Sulfate-Resisting Cement, ASTM C150 Type V)**: Engineered with low `AM` (<= 1.0) and extra iron ore so **`C3A <= 5.0%`**, resisting sulfate attack.\n- **SBC (High-Fineness / Rapid-Hardening Cement)**: Ground much finer (typically ~3750–4750 cm2/g) for higher 2-day (`25–35 MPa`) and 28-day (`48–65 MPa`) strengths."),
    ("should I train an ML model on anomalous lab sheets?", "No—training ML models on anomalous lab sheets (such as 28-day results compressed into a flat 1 MPa band or high Blaine logged with low strength) teaches inverted, non-physical correlations. Clean or exclude audited anomalous periods first, and verify positive physical slopes (`Blaine -> 28D`, `2D -> 28D`) across expanding chronological folds."),
    ("what does PASS vs FLAGGED mean in your lab audit?", "- **PASS**: Oxides, mass balance, Bogue phases, cement-specific fineness/strength ranges, and cross-test checks (`Blaine vs %R,80`, `2D < 28D`) are all physically consistent.\n- **FLAGGED**: One or more bounds, mass-balance, or cross-test physical checks failed—meaning the record should be verified/re-tested before trusting it for plant decisions or ML training."),
    ("how do I check if my Blaine tester has drift?", "Compare daily Blaine (`cm2/g`) against an independent fineness test—**80 um or 45 um sieve residue (`%R,80`)**—and early 2-day strength. Rising Blaine alongside coarse `%R,80` and falling strength strongly signals Blaine cell calibration drift (cake weight, porosity, filter paper, or manometer level) or sample mix-up."),
    ("why shouldn't 3-day strength be mixed with 2-day strength?", "Early hydration accelerates sharply between 48 hours and 72 hours. Mixing 3-day strength values into a `2-day` early-strength column breaks the physical baseline for 28-day strength prediction and introduces an artificial step jump in ML features."),
    ("what is free lime (f-CaO) and why does it matter?", "Free lime (`f-CaO`) is uncombined `CaO` left after sintering. Slightly elevated `f-CaO` (~1–1.5%) indicates hard burning or coarse raw meal; excessive free lime (>2–2.5%) consumes `C3S` potential, causes poor grindability, and risks delayed expansion/soundness failure."),
    ("what is LOI in raw meal and cement?", "**Loss on Ignition (LOI)** is the weight percentage lost upon heating (~950–1000 C), mainly from `CO2` driven off `CaCO3`/`MgCO3` in raw meal (~35–42% for limestone) or moisture/carbonate/gypsum water in finished cement (typically <3%). Raw-mix solvers must divide raw oxides by `(1 - 0.01 * LOI)` to convert to a clinker basis."),
    ("what is the difference between clinker LSF and cement LSF?", "**Clinker LSF** uses total `CaO` directly, whereas **cement LSF** subtracts `0.7 * SO3` from `CaO` so calcium bound inside added gypsum (`CaSO4`) is not mistakenly counted as clinker lime."),
    ("why is sand added to a cement raw mix?", "Sand (`~85–94% SiO2`) raises the **Silica Modulus (SM)** when limestone and clay alone produce too much melt/flux (`Al2O3 + Fe2O3`) and sticky kiln conditions."),
    ("why is iron ore or pyrite added to SRC raw mix?", "Iron ore/pyrite supplies `Fe2O3` to lower the **Alumina Modulus (`AM = Al2O3 / Fe2O3`)** below `1.0`, shifting alumina out of `C3A` into `C4AF` so **C3A stays at or below 5.0%** for sulfate resistance."),
    ("can you run calculations directly without me giving numbers?", "No—I need your actual oxide percentages, material assays, or test measurements first so I never guess or invent plant data."),
    ("how accurate are your Bogue and raw-mix calculations?", "The FLS/ASTM equations themselves are exact, but because language models do multi-digit decimal arithmetic token-by-token, always double-check critical multi-decimal raw-mix proportions or Bogue outputs with your plant solver/calculator when exact tolerances matter."),
    ("bye", "Goodbye! Feel free to come back anytime you need cement chemistry or lab QC help."),
    ("see you later", "See you later! Good luck in the lab and on the kiln floor."),
    ("help", "Tell me what you'd like to do:\n- Paste an **oxide analysis** to calculate LSF, SM, AM, Bogue phases, and liquid phase\n- Paste **4 raw materials + targets** for raw-mix guidance\n- Paste a **daily lab record or 10-day table** for a QC anomaly audit\n- Ask any **cement chemistry, ASTM, or kiln process** question."),
    ("what temperature is the burning zone in a cement kiln?", "In a standard Portland cement rotary kiln, the sintering/burning zone reaches approximately **1400–1450 C** (gas temperatures are higher), which is hot enough to form the Lea & Parker liquid melt phase (~22–30%) needed for alite (`C3S`) formation and clinker nodulization."),
    ("what causes kiln rings?", "Kiln rings commonly form from **excessive liquid phase (`>30%` or `SM < 2.0`)**, unstable/high sulfur-alkali-chloride cycles condensing in the back end, or fluctuating flame temperature/incomplete fuel combustion."),
    ("what causes dusty clinker?", "Dusty clinker usually results from **insufficient liquid phase (`<22%` or high `SM > 2.8`)**, over-high `LSF` (hard burning), or slow cooling / belite dusting (`beta -> gamma C2S` inversion if cooling is poor)."),
    ("what is the ideal %R,80 sieve residue for OPC?", "For typical OPC, 80 um sieve residue (`%R,80`) usually sits around **0.2%–2.5%** (higher than `3.0%` signals coarse grinding; high Blaine `>3600 cm2/g` combined with `%R,80 >= 1.0%` and low strength points to a lab measurement contradiction)."),
    ("what is the difference between 2-day and 28-day strength testing?", "**2-day strength** reflects rapid `C3S`/fineness hydration and early dispatch quality, while **28-day strength** (after 28 days of wet curing per ASTM C109 / EN 196-1) is the standard compliance benchmark. A sample must be at least 28 days old before a 28D test can physically exist."),
]


def _gen_conversational_examples(
    rng: random.Random,
    count: int,
    prefix: str,
) -> list[dict[str, Any]]:
    items = list(_CONVERSATIONAL_QA)
    rng.shuffle(items)
    examples: list[dict[str, Any]] = []
    for idx, (prompt, answer) in enumerate(items[:count]):
        examples.append(_chat_record(f"{prefix}_{idx:04d}", "conversational_and_general", prompt, answer))
    return examples


def _gen_domain_qa_examples(
    rng: random.Random,
    count: int,
    prefix: str,
    kb_dir: Path | None = DEFAULT_KB_DIR,
    include_pdf_qa: bool = False,
) -> list[dict[str, Any]]:
    bank: list[tuple[str, str]] = list(_CORE_DOMAIN_QA)

    if include_pdf_qa and kb_dir is not None:
        qa_pdf = Path(kb_dir) / "Questions and Answers - Clinker Cement.pdf"
        if qa_pdf.exists():
            parsed = extract_qa_pairs_from_pdf(qa_pdf, max_pairs=120)
            seen = {q.lower() for q, _ in bank}
            for item in parsed:
                q_low = item["question"].lower()
                if q_low not in seen:
                    seen.add(q_low)
                    bank.append((item["question"], f"{item['answer']}\n\n*(Source: {item['source']})*"))

    rephrasings = [
        "{q}",
        "Explain concisely for a cement plant QC engineer: {q}",
        "From an FLS/ASTM quality-control perspective, {q_lower}",
        "In cement plant operations and lab testing, {q_lower}",
        "Provide the technical engineering answer: {q}",
        "How should a plant chemist answer this: {q}",
        "Quick reference question — {q}",
        "As a senior cement process engineer, {q_lower}",
        "Summarize the standard rule and practical impact: {q}",
        "For OPC/SRC/SBC plant quality control: {q}",
        "Verify the cement engineering principle: {q}",
        "Detail the formula or standard requirement: {q}",
    ]

    candidates: list[tuple[str, str]] = []
    seen_prompts: set[str] = set()
    for variant in rephrasings:
        for q, a in bank:
            q_lower = q[0].lower() + q[1:] if q else q
            prompt = variant.format(q=q, q_lower=q_lower)
            if prompt not in seen_prompts:
                seen_prompts.add(prompt)
                candidates.append((prompt, a))

    rng.shuffle(candidates)
    examples: list[dict[str, Any]] = []
    for prompt, a in candidates[:count]:
        examples.append(_chat_record(f"{prefix}_{len(examples):04d}", "domain_concepts_and_standards", prompt, a))
    return examples


def generate_sft_and_eval_datasets(
    output_dir: Path = Path("data"),
    kb_dir: Path | None = DEFAULT_KB_DIR,
    seed: int = 42,
    eval_seed: int = 9999,
    counts: dict[str, int] | None = None,
    val_ratio: float = 0.10,
    include_pdf_qa: bool = False,
    kb_sft_path: Path | None = None,
    train_filename: str = "sft_train.jsonl",
    val_filename: str = "sft_val.jsonl",
) -> dict[str, Any]:
    """Generate stratified SFT train/val JSONLs and a disjoint held-out eval benchmark."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if kb_sft_path is not None:
        cfg_counts = {
            "clinker_chemistry_calc": 80,
            "rawmix_solve": 60,
            "rawmix_recipe_eval": 40,
            "lab_qc_single_sample": 350,
            "lab_qc_series_audit": 200,
            "domain_concepts_and_standards": 200,
            "conversational_and_general": 60,
        }
    else:
        cfg_counts = {
            "clinker_chemistry_calc": 350,
            "rawmix_solve": 300,
            "rawmix_recipe_eval": 200,
            "lab_qc_single_sample": 350,
            "lab_qc_series_audit": 150,
            "domain_concepts_and_standards": 200,
            "conversational_and_general": 60,
        }
    if counts:
        cfg_counts.update(counts)

    train_rng = random.Random(seed)
    eval_rng = random.Random(eval_seed)

    by_category: dict[str, list[dict[str, Any]]] = {
        "clinker_chemistry_calc": _gen_clinker_chemistry_examples(
            train_rng, cfg_counts["clinker_chemistry_calc"], "chem", include_gt=False
        ),
        "rawmix_solve": _gen_rawmix_solve_examples(
            train_rng, cfg_counts["rawmix_solve"], "solve", include_gt=False
        ),
        "rawmix_recipe_eval": _gen_rawmix_recipe_examples(
            train_rng, cfg_counts["rawmix_recipe_eval"], "recipe"
        ),
        "lab_qc_single_sample": _gen_lab_qc_single_examples(
            train_rng, cfg_counts["lab_qc_single_sample"], "qc1", include_gt=False
        ),
        "lab_qc_series_audit": _gen_lab_qc_series_examples(
            train_rng, cfg_counts["lab_qc_series_audit"], "qcs", include_gt=False
        ),
        "domain_concepts_and_standards": _gen_domain_qa_examples(
            train_rng,
            cfg_counts["domain_concepts_and_standards"],
            "dom",
            kb_dir=kb_dir,
            include_pdf_qa=include_pdf_qa,
        ),
        "conversational_and_general": _gen_conversational_examples(
            train_rng, cfg_counts["conversational_and_general"], "conv"
        ),
    }
    if kb_sft_path is not None and Path(kb_sft_path).exists():
        kb_rows: list[dict[str, Any]] = []
        seen_kb_q: set[str] = set()
        for line in Path(kb_sft_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            q_key = row["messages"][1]["content"].strip().lower()
            if q_key not in seen_kb_q:
                seen_kb_q.add(q_key)
                kb_rows.append(row)
        by_category["kb_qa_and_diagnosis"] = kb_rows

    eval_records: list[dict[str, Any]] = []
    eval_records.extend(_gen_clinker_chemistry_examples(eval_rng, 20, "eval_chem", include_gt=True))
    eval_records.extend(_gen_rawmix_solve_examples(eval_rng, 15, "eval_solve", include_gt=True))
    eval_records.extend(_gen_lab_qc_single_examples(eval_rng, 15, "eval_qc1", include_gt=True))
    eval_records.extend(_gen_lab_qc_series_examples(eval_rng, 10, "eval_qcs", include_gt=True))

    eval_prompts = {r["messages"][1]["content"] for r in eval_records}

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    split_rng = random.Random(seed + 1)

    for cat, items in by_category.items():
        filtered = [it for it in items if it["messages"][1]["content"] not in eval_prompts]
        split_rng.shuffle(filtered)
        n_val = max(1, int(round(len(filtered) * val_ratio))) if len(filtered) >= 2 else 0
        val_records.extend(filtered[:n_val])
        train_records.extend(filtered[n_val:])

    split_rng.shuffle(train_records)
    split_rng.shuffle(val_records)

    # Enforce strict prompt disjointness across train / val / eval
    train_prompts = {r["messages"][1]["content"] for r in train_records}
    val_records = [r for r in val_records if r["messages"][1]["content"] not in train_prompts]

    train_path = output_dir / train_filename
    val_path = output_dir / val_filename
    eval_path = output_dir / "eval_benchmark.jsonl"

    for path, rows in ((train_path, train_records), (val_path, val_records), (eval_path, eval_records)):
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    cat_summary: dict[str, dict[str, int]] = {}
    for cat in by_category:
        cat_summary[cat] = {
            "train": sum(1 for r in train_records if r["category"] == cat),
            "val": sum(1 for r in val_records if r["category"] == cat),
            "eval": sum(1 for r in eval_records if r["category"] == cat),
        }

    return {
        "train_path": str(train_path),
        "val_path": str(val_path),
        "eval_path": str(eval_path),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "eval_count": len(eval_records),
        "categories": cat_summary,
    }
