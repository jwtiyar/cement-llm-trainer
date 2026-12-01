"""Unit tests for standalone FLS cement physics, 4x4 raw-mix solver, and lab QC auditor."""

from __future__ import annotations

import pytest

from cement_llm_trainer.physics import (
    OxideAnalysis,
    analyze_clinker,
    audit_lab_sample,
    audit_lab_series,
    calc_bogue,
    calc_liquid_content,
    calc_moduli,
    evaluate_rawmix,
    solve_rawmix,
)


def _sample_materials():
    return {
        "limestone": {
            "SiO2": 3.8, "Al2O3": 1.0, "Fe2O3": 0.6, "CaO": 51.2,
            "MgO": 1.1, "Na2O": 0.05, "K2O": 0.12, "SO3": 0.10, "LOI": 40.2, "H2O": 2.0,
        },
        "shale": {
            "SiO2": 54.0, "Al2O3": 15.8, "Fe2O3": 6.8, "CaO": 6.5,
            "MgO": 2.1, "Na2O": 0.40, "K2O": 1.50, "SO3": 0.20, "LOI": 9.8, "H2O": 5.0,
        },
        "sand": {
            "SiO2": 89.5, "Al2O3": 3.1, "Fe2O3": 1.4, "CaO": 1.2,
            "MgO": 0.2, "Na2O": 0.08, "K2O": 0.35, "SO3": 0.05, "LOI": 1.6, "H2O": 3.0,
        },
        "pyrite": {
            "SiO2": 10.2, "Al2O3": 3.5, "Fe2O3": 74.0, "CaO": 2.1,
            "MgO": 0.6, "Na2O": 0.04, "K2O": 0.12, "SO3": 0.40, "LOI": 2.0, "H2O": 2.5,
        },
    }


def test_moduli_and_bogue_clinker_vs_cement():
    ox = OxideAnalysis(
        SiO2=20.8, Al2O3=5.1, Fe2O3=3.4, CaO=63.8,
        MgO=2.2, SO3=2.4, Na2O=0.2, K2O=0.55,
    )
    cl_mod = calc_moduli(ox, cement=False)
    cm_mod = calc_moduli(ox, cement=True)
    assert cm_mod.LSF_percent < cl_mod.LSF_percent
    assert cl_mod.SM == pytest.approx(20.8 / 8.5, rel=1e-6)
    assert cl_mod.AM == pytest.approx(5.1 / 3.4, rel=1e-6)

    cl_bogue = calc_bogue(ox, cement=False)
    cm_bogue = calc_bogue(ox, cement=True)
    assert cl_bogue.C3S - cm_bogue.C3S == pytest.approx(2.852 * 2.4, rel=1e-5)
    assert cl_bogue.C3A == pytest.approx(2.650 * 5.1 - 1.692 * 3.4, rel=1e-5)
    assert cl_bogue.C4AF == pytest.approx(3.043 * 3.4, rel=1e-5)

    lc = calc_liquid_content(cl_bogue, ox)
    expected_lc = 1.13 * cl_bogue.C3A + 1.35 * cl_bogue.C4AF + 2.2 + 0.2 + 0.65 * 0.55
    assert lc == pytest.approx(expected_lc, rel=1e-6)


def test_analyze_clinker_negative_phases_flagged():
    bad_ox = OxideAnalysis(SiO2=25.0, Al2O3=5.0, Fe2O3=3.5, CaO=56.0)
    res = analyze_clinker(bad_ox, cement=False)
    assert not res["phases_valid"]
    assert "C3S" in res["negative_phases"]


def test_solve_rawmix_exact_and_infeasible_and_recipe_roundtrip():
    mats = _sample_materials()
    targets = {"LSF": 95.0, "SM": 2.45, "AM": 0.90}
    res = solve_rawmix(mats, targets, cement_type="SRC")
    assert res["solve_method"] == "exact"
    assert res["feasibility"] == "feasible"
    assert sum(res["dry_proportions"].values()) == pytest.approx(100.0, abs=0.05)
    assert abs(res["residuals"]["LSF"]) <= 0.2
    assert abs(res["residuals"]["SM"]) <= 0.05
    assert abs(res["residuals"]["AM"]) <= 0.05

    # Roundtrip solved dry recipe through evaluate_rawmix
    dry = res["dry_proportions"]
    recipe = {
        "limestone": dry["Limestone"],
        "shale": dry["Clay"],
        "sand": dry["Sand"],
        "pyrite": dry["Iron Ore"],
    }
    eval_res = evaluate_rawmix(mats, recipe, cement_type="SRC")
    assert eval_res["clinker"]["LSF"] == pytest.approx(res["clinker"]["LSF"], abs=0.1)

    # Impossible targets should trigger constrained fallback and infeasible status
    bad = solve_rawmix(mats, {"LSF": 112.0, "SM": 4.5, "AM": 3.0}, cement_type="OPC")
    assert bad["solve_method"] == "constrained"
    assert bad["feasibility"] == "infeasible"


def test_audit_lab_sample_clean_and_all_anomalies():
    clean = {
        "Cement_Type": "OPC",
        "is_cement": True,
        "SiO2": 20.6, "Al2O3": 5.0, "Fe2O3": 3.3, "CaO": 64.0,
        "MgO": 2.2, "SO3": 2.5, "LOI": 1.6,
        "Fineness": 3380, "Residue_80": 0.8,
        "Strength_Early": 25.4, "Strength_28D": 48.2,
    }
    assert audit_lab_sample(clean)["status"] == "PASS"

    # 1. High Blaine + coarse %R,80 + low strength contradiction
    contradiction = dict(clean, Fineness=3890, Residue_80=1.4, Strength_Early=23.8, Strength_28D=44.9)
    res_c = audit_lab_sample(contradiction)
    assert res_c["is_anomalous"]
    assert any(f["category"] == "blaine_residue_strength_contradiction" for f in res_c["findings"])

    # 2. Strength time inversion
    inv = dict(clean, Strength_Early=28.0, Strength_28D=26.5)
    assert any(f["category"] == "strength_time_inversion" for f in audit_lab_sample(inv)["findings"])

    # 3. Negative Bogue + oxide sum (< 92%)
    neg = dict(clean, CaO=50.5, SiO2=24.8, LOI=1.0)
    cats = {f["category"] for f in audit_lab_sample(neg)["findings"]}
    assert "negative_bogue_phases" in cats
    assert "oxide_mass_balance" in cats


def test_audit_lab_series_patterns():
    healthy = [
        {"Fineness": 3250 + i * 35, "Strength_Early": 24.0 + i * 0.35, "Strength_28D": 46.2 + i * 0.6}
        for i in range(10)
    ]
    assert audit_lab_series(healthy, "OPC")["status"] == "PASS"

    flat = [
        {"Fineness": 3350 + (i % 3) * 40, "Strength_Early": 24.5 + (i % 3) * 0.9, "Strength_28D": 46.5 + ((i // 3) % 2) * 0.1}
        for i in range(10)
    ]
    assert any(f["category"] == "flat_band_28d" for f in audit_lab_series(flat, "OPC")["findings"])

    inverse = [
        {"Fineness": 3200 + i * 70, "Strength_Early": 25.5 - i * 0.2, "Strength_28D": 49.0 - i * 0.45}
        for i in range(10)
    ]
    assert any(f["category"] == "inverse_blaine_correlation" for f in audit_lab_series(inverse, "OPC")["findings"])

    step_drop = [
        {"Fineness": 4100 if i < 5 else 4280, "Strength_Early": 30.0 if i < 5 else 30.7, "Strength_28D": 57.8 if i < 5 else 53.2}
        for i in range(10)
    ]
    assert any(f["category"] == "step_drop_28d_contradiction" for f in audit_lab_series(step_drop, "SBC")["findings"])
