"""Self-contained FLS / ASTM cement chemistry, 4x4 raw-mix solver, and lab QC auditor."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import mean, stdev
from typing import Any

from scipy.optimize import minimize


@dataclass
class OxideAnalysis:
    SiO2: float = 0.0
    Al2O3: float = 0.0
    Fe2O3: float = 0.0
    CaO: float = 0.0
    MgO: float = 0.0
    SO3: float = 0.0
    Na2O: float = 0.0
    K2O: float = 0.0


@dataclass
class BoguePhases:
    C3S: float
    C2S: float
    C3A: float
    C4AF: float


@dataclass
class Moduli:
    LSF: float  # ratio (0-1), e.g. 0.96
    SM: float
    AM: float

    @property
    def LSF_percent(self) -> float:
        return self.LSF * 100.0


@dataclass
class MaterialComp:
    SiO2: float
    Al2O3: float
    Fe2O3: float
    CaO: float
    MgO: float = 0.0
    Na2O: float = 0.0
    K2O: float = 0.0
    SO3: float = 0.0
    LOI: float = 0.0
    H2O: float = 0.0


MATERIAL_NAMES = ["limestone", "shale", "sand", "pyrite"]
_OXIDE_FIELDS = ("SiO2", "Al2O3", "Fe2O3", "CaO", "MgO", "Na2O", "K2O", "SO3")

ANOMALY_BOUNDS: dict[str, tuple[float, float]] = {
    "SiO2": (17.0, 26.0),
    "Al2O3": (2.0, 8.0),
    "Fe2O3": (1.0, 6.0),
    "CaO": (55.0, 70.0),
    "MgO": (0.0, 6.0),
    "SO3": (0.5, 4.5),
    "C3S": (30.0, 80.0),
    "C3A": (0.0, 15.0),
}

CEMENT_ANOMALY_BOUNDS: dict[str, dict[str, tuple[float, float]]] = {
    "OPC": {
        "Fineness": (3000.0, 3750.0),
        "Strength_Early": (20.0, 29.0),
        "Strength_28D": (42.0, 54.0),
        "Residue_80": (0.1, 3.0),
    },
    "SRC": {
        "Fineness": (2950.0, 3750.0),
        "Strength_Early": (20.0, 28.5),
        "Strength_28D": (42.0, 54.0),
        "Residue_80": (0.1, 2.8),
    },
    "SBC": {
        "Fineness": (3750.0, 4750.0),
        "Strength_Early": (25.0, 35.0),
        "Strength_28D": (48.0, 65.0),
        "Residue_80": (0.05, 1.0),
    },
}


def calc_moduli(ox: OxideAnalysis, *, cement: bool = False) -> Moduli:
    """Calculate LSF (ratio), SM, and AM; applies gypsum CaO correction when cement=True."""
    denom = 2.8 * ox.SiO2 + 1.18 * ox.Al2O3 + 0.65 * ox.Fe2O3
    cao = ox.CaO - 0.7 * ox.SO3 if cement else ox.CaO
    lsf = cao / denom if denom else 0.0
    sm_denom = ox.Al2O3 + ox.Fe2O3
    sm = ox.SiO2 / sm_denom if sm_denom else 0.0
    am = ox.Al2O3 / ox.Fe2O3 if ox.Fe2O3 else 0.0
    return Moduli(LSF=lsf, SM=sm, AM=am)


def calc_bogue(ox: OxideAnalysis, *, cement: bool = False) -> BoguePhases:
    """Compute Bogue clinker phases (raw, unclamped; gypsum SO3 deducted when cement=True)."""
    c3s = 4.071 * ox.CaO - 7.600 * ox.SiO2 - 6.718 * ox.Al2O3 - 1.430 * ox.Fe2O3
    if cement:
        c3s -= 2.852 * ox.SO3
    c2s = 2.867 * ox.SiO2 - 0.7544 * c3s
    c3a = 2.650 * ox.Al2O3 - 1.692 * ox.Fe2O3
    c4af = 3.043 * ox.Fe2O3
    return BoguePhases(C3S=c3s, C2S=c2s, C3A=c3a, C4AF=c4af)


def calc_liquid_content(phases: BoguePhases, ox: OxideAnalysis | None = None) -> float:
    """Lea & Parker 1450 C liquid phase (%) using MgO + Na2O + 0.65*K2O."""
    ox = ox or OxideAnalysis()
    return (
        1.13 * phases.C3A
        + 1.35 * phases.C4AF
        + ox.MgO
        + ox.Na2O
        + 0.65 * ox.K2O
    )


def clinker_lsf_percent(cao: float, sio2: float, al2o3: float, fe2o3: float) -> float:
    """Compute clinker Lime Saturation Factor (%) without gypsum correction."""
    denom = 2.8 * sio2 + 1.18 * al2o3 + 0.65 * fe2o3
    if not denom:
        return 0.0
    return 100.0 * cao / denom


def analyze_clinker(ox: OxideAnalysis, *, cement: bool = False) -> dict[str, Any]:
    """Return moduli, Bogue phases, liquid content, and physical validity flags."""
    mod = calc_moduli(ox, cement=cement)
    phases = calc_bogue(ox, cement=cement)
    lc = calc_liquid_content(phases, ox)
    negative_phases = [
        name
        for name, val in (
            ("C3S", phases.C3S),
            ("C2S", phases.C2S),
            ("C3A", phases.C3A),
            ("C4AF", phases.C4AF),
        )
        if val < 0
    ]
    return {
        "moduli": {
            "LSF": round(mod.LSF_percent, 2),
            "SM": round(mod.SM, 4),
            "AM": round(mod.AM, 4),
        },
        "phases": {
            "C3S": round(phases.C3S, 2),
            "C2S": round(phases.C2S, 2),
            "C3A": round(phases.C3A, 2),
            "C4AF": round(phases.C4AF, 2),
        },
        "liquid_content": round(lc, 2),
        "phases_valid": not negative_phases,
        "negative_phases": negative_phases,
    }


def lsf_advice(lsf_percent: float) -> str:
    """Return engineering guidance based on Lime Saturation Factor (%)."""
    if lsf_percent < 92.0:
        return (
            f"Lime Saturation Factor is low ({lsf_percent:.1f}%). "
            "You can safely increase CaO in the raw mix to raise C3S and 28-day strength."
        )
    if lsf_percent <= 98.0:
        return (
            f"Lime Saturation Factor ({lsf_percent:.1f}%) is in an optimal zone. "
            "For more strength, focus on kiln temperature or finer grinding (Blaine)."
        )
    return (
        f"Lime Saturation Factor is high ({lsf_percent:.1f}%). "
        "Do NOT increase CaO — risk of free lime and expansion. Reduce CaO or increase SiO2."
    )


def rawmix_diagnostics(
    cement_type: str,
    lsf_percent: float,
    sm: float,
    am: float,
    c3a: float,
    liquid_content: float,
) -> list[dict[str, str]]:
    """Return diagnostic warnings/errors for raw mix and clinker targets."""
    warnings: list[dict[str, str]] = []
    is_src = cement_type == "SRC"

    if is_src:
        if lsf_percent > 96.0:
            warnings.append({
                "severity": "warning",
                "message": (
                    f"Hard-Burning Risk: clinker LSF is high ({lsf_percent:.1f}%). "
                    "Sintering may need excessive temperatures (>1450 C)."
                ),
            })
        if am > 1.0:
            warnings.append({
                "severity": "warning",
                "message": (
                    f"High Alumina Modulus for SRC: AM {am:.2f} exceeds 1.0. "
                    "Lower AM is required to keep C3A low."
                ),
            })
    elif lsf_percent > 97.0:
        warnings.append({
            "severity": "warning",
            "message": (
                f"Hard-Burning Risk: clinker LSF is high ({lsf_percent:.1f}%). "
                "Sintering may need excessive temperatures (>1450 C)."
            ),
        })

    if is_src and c3a > 5.0:
        warnings.append({
            "severity": "error",
            "message": (
                f"SRC Compliance Failure: expected C3A is {c3a:.1f}% (limit 5.0% for ASTM C150 Type V). "
                "Increase iron ore or reduce alumina sources."
            ),
        })

    if liquid_content < 22.0 or sm > 2.8:
        warnings.append({
            "severity": "warning",
            "message": (
                f"Low Liquid / Sintering Difficulty: LC {liquid_content:.1f}% or SM {sm:.2f} "
                "may cause dusty clinker and poor nodulization."
            ),
        })
    elif liquid_content > 30.0 or sm < 2.0:
        warnings.append({
            "severity": "warning",
            "message": (
                f"High Liquid / Sticky Sintering: LC {liquid_content:.1f}% or SM {sm:.2f} "
                "may cause kiln rings and cooler blockages."
            ),
        })

    return warnings


def _coerce_materials(materials: dict[str, MaterialComp | dict[str, Any]]) -> dict[str, MaterialComp]:
    missing = [n for n in MATERIAL_NAMES if n not in materials]
    if missing:
        raise ValueError(f"Missing materials: {', '.join(missing)}")
    comps: dict[str, MaterialComp] = {}
    for name in MATERIAL_NAMES:
        raw = materials[name]
        comp = raw if isinstance(raw, MaterialComp) else MaterialComp(**raw)
        for field in _OXIDE_FIELDS:
            val = getattr(comp, field)
            if not math.isfinite(val) or not (0.0 <= val <= 100.0):
                raise ValueError(f"Material '{name}' {field} must be finite and in [0, 100].")
        if not (0.0 <= comp.LOI < 100.0):
            raise ValueError(f"Material '{name}' LOI must be in [0, 100).")
        if not (0.0 <= comp.H2O < 100.0):
            raise ValueError(f"Material '{name}' H2O must be in [0, 100).")
        comps[name] = comp
    return comps


def _validate_hfo(hfo: dict[str, Any] | None) -> tuple[float, float, float]:
    hfo = hfo or {}
    heat = float(hfo.get("heat", 740.0))
    calorific = float(hfo.get("calorific", 9800.0))
    sulfur = float(hfo.get("sulfur", 2.5))
    if not (math.isfinite(heat) and heat >= 0):
        raise ValueError("HFO heat must be non-negative and finite.")
    if not (math.isfinite(calorific) and calorific > 0):
        raise ValueError("HFO calorific value must be > 0.")
    if not (math.isfinite(sulfur) and 0.0 <= sulfur <= 100.0):
        raise ValueError("HFO sulfur must be in [0, 100].")
    return heat, calorific, sulfur


def _clinker_basis(materials: dict[str, MaterialComp]) -> dict[str, dict[str, float]]:
    cl_basis: dict[str, dict[str, float]] = {}
    for name, comp in materials.items():
        factor = 1.0 - 0.01 * comp.LOI
        cl_basis[name] = {
            oxide: getattr(comp, oxide) / factor for oxide in _OXIDE_FIELDS
        }
    return cl_basis


def _fuel_so3(hfo_heat: float, hfo_cal: float, hfo_sulfur: float) -> float:
    return (hfo_heat / hfo_cal) * hfo_sulfur * 2.25


def _solve4x4(matrix: list[list[float]], constants: list[float]) -> list[float] | None:
    n = 4
    a = [row[:] for row in matrix]
    b = constants[:]
    for i in range(n):
        max_row = max(range(i, n), key=lambda k: abs(a[k][i]))
        a[i], a[max_row] = a[max_row], a[i]
        b[i], b[max_row] = b[max_row], b[i]
        if abs(a[i][i]) < 1e-12:
            return None
        for k in range(i + 1, n):
            factor = a[k][i] / a[i][i]
            for j in range(i, n):
                a[k][j] -= factor * a[i][j]
            b[k] -= factor * b[i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = b[i] - sum(a[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / a[i][i]
    return x


def _solve_constrained(
    deltas: dict[str, dict[str, float]],
    b_targets: list[float],
    x0: list[float] | None = None,
) -> list[float]:
    def objective(x: list[float]) -> float:
        keys = ("dC", "dS", "dA")
        # Scale by 0.01 so objective magnitude stays O(1) for SLSQP numerical stability
        residuals = [
            0.01 * (sum(x[i] * deltas[n][keys[k]] for i, n in enumerate(MATERIAL_NAMES)) - b)
            for k, b in enumerate(b_targets)
        ]
        return sum(v * v for v in residuals)

    if x0:
        clipped = [max(0.0, float(v)) for v in x0]
        total = sum(clipped)
        start = [(v / total) * 100.0 for v in clipped] if total > 0 else [25.0] * 4
    else:
        start = [25.0] * 4

    res = minimize(
        objective,
        start,
        method="SLSQP",
        bounds=[(0.0, 100.0)] * 4,
        constraints=[{"type": "eq", "fun": lambda x: sum(x) - 100.0}],
        options={"maxiter": 500, "ftol": 1e-9},
    )
    if not res.success:
        # Retry from uniform centroid if clipped x0 landed at a boundary kink
        res_retry = minimize(
            objective,
            [25.0] * 4,
            method="SLSQP",
            bounds=[(0.0, 100.0)] * 4,
            constraints=[{"type": "eq", "fun": lambda x: sum(x) - 100.0}],
            options={"maxiter": 500, "ftol": 1e-9},
        )
        if res_retry.success or res_retry.fun < res.fun:
            res = res_retry
    clipped_out = [max(0.0, float(v)) for v in res.x]
    out_sum = sum(clipped_out)
    if out_sum <= 0 or not all(math.isfinite(v) for v in clipped_out):
        raise ValueError("Could not find a valid raw mix — review material chemistry and targets.")
    return [(v / out_sum) * 100.0 for v in clipped_out]


def _finalize_rawmix_result(
    materials: dict[str, MaterialComp],
    cl_basis: dict[str, dict[str, float]],
    x_cl: list[float],
    cement_type: str,
    cl_so3_fuel: float,
    mode: str,
    solve_method: str,
    targets: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    corrector_label = "Slag" if cement_type in ("OPC", "SBC") else "Iron Ore"
    labels = ["Limestone", "Clay", "Sand", corrector_label]

    clinker_chem = {
        oxide: sum(x_cl[i] * cl_basis[MATERIAL_NAMES[i]][oxide] for i in range(4)) / 100.0
        for oxide in _OXIDE_FIELDS
    }
    cao = clinker_chem["CaO"]
    sio2 = clinker_chem["SiO2"]
    al2o3 = clinker_chem["Al2O3"]
    fe2o3 = clinker_chem["Fe2O3"]
    mgo = clinker_chem["MgO"]
    na2o = clinker_chem["Na2O"]
    k2o = clinker_chem["K2O"]
    cl_so3_total = clinker_chem["SO3"] + cl_so3_fuel

    cl_lsf = clinker_lsf_percent(cao, sio2, al2o3, fe2o3)
    cl_sm = sio2 / (al2o3 + fe2o3) if (al2o3 + fe2o3) else 0.0
    cl_am = al2o3 / fe2o3 if fe2o3 else 0.0

    ox_clinker = OxideAnalysis(
        SiO2=sio2,
        Al2O3=al2o3,
        Fe2O3=fe2o3,
        CaO=cao,
        MgO=mgo,
        Na2O=na2o,
        K2O=k2o,
        SO3=cl_so3_total,
    )
    phases = calc_bogue(ox_clinker)
    lc = calc_liquid_content(phases, ox_clinker)

    x_dry = [x_cl[i] / (1.0 - 0.01 * materials[MATERIAL_NAMES[i]].LOI) for i in range(4)]
    sum_dry = sum(x_dry)
    x_dry_norm = [(v / sum_dry) * 100.0 for v in x_dry]

    x_wet = [x_dry_norm[i] / (1.0 - 0.01 * materials[MATERIAL_NAMES[i]].H2O) for i in range(4)]
    sum_wet = sum(x_wet)
    x_wet_norm = [(v / sum_wet) * 100.0 for v in x_wet]

    diagnostics = rawmix_diagnostics(cement_type, cl_lsf, cl_sm, cl_am, phases.C3A, lc)
    negative_phases = [
        name
        for name, val in (
            ("C3S", phases.C3S),
            ("C2S", phases.C2S),
            ("C3A", phases.C3A),
            ("C4AF", phases.C4AF),
        )
        if val < 0
    ]
    if negative_phases:
        diagnostics.insert(0, {
            "severity": "error",
            "message": (
                f"Clinker chemistry is physically impossible: negative Bogue phases "
                f"({', '.join(negative_phases)}). Review target moduli and material chemistry."
            ),
        })

    residuals = None
    feasibility = "valid"
    if mode == "solve" and targets is not None:
        target_lsf, target_sm, target_am = targets
        residuals = {
            "LSF": round(target_lsf - cl_lsf, 2),
            "SM": round(target_sm - cl_sm, 3),
            "AM": round(target_am - cl_am, 3),
        }
        tolerances = {"LSF": 0.2, "SM": 0.05, "AM": 0.05}
        feasibility = (
            "feasible"
            if all(abs(residuals[k]) <= tolerances[k] for k in tolerances)
            else "infeasible"
        )
        if feasibility == "infeasible":
            diagnostics.insert(0, {
                "severity": "error",
                "message": (
                    f"Targets are not simultaneously reachable with these materials — "
                    f"closest achievable mix shown (LSF residual {residuals['LSF']:+0.2f}, "
                    f"SM {residuals['SM']:+0.2f}, AM {residuals['AM']:+0.2f})."
                ),
            })

    return {
        "dry_proportions": {labels[i]: round(x_dry_norm[i], 2) for i in range(4)},
        "wet_proportions": {labels[i]: round(x_wet_norm[i], 2) for i in range(4)},
        "clinker": {
            "SiO2": round(sio2, 2),
            "Al2O3": round(al2o3, 2),
            "Fe2O3": round(fe2o3, 2),
            "CaO": round(cao, 2),
            "MgO": round(mgo, 2),
            "Na2O": round(na2o, 2),
            "K2O": round(k2o, 2),
            "SO3": round(cl_so3_total, 2),
            "LSF": round(cl_lsf, 2),
            "SM": round(cl_sm, 3),
            "AM": round(cl_am, 3),
        },
        "phases": {
            "C3S": round(phases.C3S, 2),
            "C2S": round(phases.C2S, 2),
            "C3A": round(phases.C3A, 2),
            "C4AF": round(phases.C4AF, 2),
        },
        "liquid_content": round(lc, 2),
        "diagnostics": diagnostics,
        "corrector_label": corrector_label,
        "residuals": residuals,
        "feasibility": feasibility,
        "solve_method": solve_method,
    }


def solve_rawmix(
    materials: dict[str, MaterialComp | dict[str, Any]],
    targets: dict[str, float],
    cement_type: str = "OPC",
    hfo: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Solve 4x4 FLS raw-mix equations for target LSF (%), SM, and AM."""
    comps = _coerce_materials(materials)
    target_lsf = float(targets["LSF"])
    target_sm = float(targets["SM"])
    target_am = float(targets["AM"])
    for name, v in (("LSF", target_lsf), ("SM", target_sm), ("AM", target_am)):
        if not math.isfinite(v) or v <= 0:
            raise ValueError(f"Target {name} must be positive and finite.")

    hfo_heat, hfo_cal, hfo_sulfur = _validate_hfo(hfo)
    cl_so3_fuel = _fuel_so3(hfo_heat, hfo_cal, hfo_sulfur)
    cl_basis = _clinker_basis(comps)

    deltas: dict[str, dict[str, float]] = {}
    for name in MATERIAL_NAMES:
        c = cl_basis[name]["CaO"]
        s = cl_basis[name]["SiO2"]
        a = cl_basis[name]["Al2O3"]
        f = cl_basis[name]["Fe2O3"]
        deltas[name] = {
            "dC": c - 0.01 * target_lsf * (2.8 * s + 1.18 * a + 0.65 * f),
            "dS": s - target_sm * (a + f),
            "dA": a - target_am * f,
        }

    matrix = [
        [deltas[n]["dC"] for n in MATERIAL_NAMES],
        [deltas[n]["dS"] for n in MATERIAL_NAMES],
        [deltas[n]["dA"] for n in MATERIAL_NAMES],
        [1.0, 1.0, 1.0, 1.0],
    ]
    constants = [0.0, 0.0, 0.0, 100.0]
    x_exact = _solve4x4(matrix, constants)
    if x_exact is not None and all(v >= -1e-9 for v in x_exact):
        x_cl = [float(max(0.0, v)) for v in x_exact]
        solve_method = "exact"
    else:
        x_cl = _solve_constrained(deltas, constants[:3], x_exact)
        solve_method = "constrained"

    return _finalize_rawmix_result(
        comps,
        cl_basis,
        x_cl,
        cement_type,
        cl_so3_fuel,
        mode="solve",
        solve_method=solve_method,
        targets=(target_lsf, target_sm, target_am),
    )


def evaluate_rawmix(
    materials: dict[str, MaterialComp | dict[str, Any]],
    recipe: dict[str, float],
    cement_type: str = "OPC",
    hfo: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a fixed dry raw-mix recipe (%) into clinker chemistry, moduli, and Bogue phases."""
    comps = _coerce_materials(materials)
    p = []
    for name in MATERIAL_NAMES:
        if name not in recipe:
            raise ValueError(f"Missing recipe proportion for '{name}'.")
        val = float(recipe[name])
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"Recipe {name} must be finite and non-negative.")
        p.append(val)
    recipe_sum = sum(p)
    if recipe_sum < 99.0 or recipe_sum > 101.0:
        raise ValueError(f"Recipe proportions sum to {recipe_sum:.2f}% — must be ~100%.")

    hfo_heat, hfo_cal, hfo_sulfur = _validate_hfo(hfo)
    cl_so3_fuel = _fuel_so3(hfo_heat, hfo_cal, hfo_sulfur)
    cl_basis = _clinker_basis(comps)

    x_dry_norm = [(v / recipe_sum) * 100.0 for v in p]
    c_dry = [x_dry_norm[i] * (1.0 - 0.01 * comps[MATERIAL_NAMES[i]].LOI) for i in range(4)]
    total_cl = sum(c_dry)
    x_cl = [(c_dry[i] / total_cl) * 100.0 for i in range(4)]

    return _finalize_rawmix_result(
        comps,
        cl_basis,
        x_cl,
        cement_type,
        cl_so3_fuel,
        mode="recipe",
        solve_method="recipe",
    )


def audit_lab_sample(sample: dict[str, Any]) -> dict[str, Any]:
    """Audit a single synthetic cement/clinker lab record for device, entry, or physical anomalies."""
    findings: list[dict[str, str]] = []
    cement_type = str(sample.get("Cement_Type", "OPC")).upper()
    is_cement = bool(sample.get("is_cement", True))

    oxide_analysis = None
    computed_chemistry: dict[str, Any] | None = None
    has_4_oxides = all(sample.get(k) is not None for k in ("SiO2", "Al2O3", "Fe2O3", "CaO"))
    if has_4_oxides:
        oxide_analysis = OxideAnalysis(
            SiO2=float(sample["SiO2"]),
            Al2O3=float(sample["Al2O3"]),
            Fe2O3=float(sample["Fe2O3"]),
            CaO=float(sample["CaO"]),
            MgO=float(sample.get("MgO") or 0.0),
            SO3=float(sample.get("SO3") or 0.0),
            Na2O=float(sample.get("Na2O") or 0.0),
            K2O=float(sample.get("K2O") or 0.0),
        )
        computed_chemistry = analyze_clinker(oxide_analysis, cement=is_cement)

        if computed_chemistry["negative_phases"]:
            neg = ", ".join(computed_chemistry["negative_phases"])
            findings.append({
                "severity": "error",
                "category": "negative_bogue_phases",
                "message": (
                    f"Physically impossible oxide balance yields negative Bogue phase(s): {neg} "
                    f"(phases: {computed_chemistry['phases']})."
                ),
                "recommended_check": "Re-run XRF calibration / check for transposed CaO, SiO2, Al2O3, or Fe2O3 entries.",
            })

    # Check major oxide mass balance when full 6 major oxides are present
    major_keys = ("SiO2", "Al2O3", "Fe2O3", "CaO", "MgO", "SO3")
    if all(sample.get(k) is not None for k in major_keys):
        oxide_sum = sum(float(sample[k]) for k in major_keys)
        loi = float(sample.get("LOI") or 0.0)
        total_with_loi = oxide_sum + loi
        if total_with_loi < 92.0 or total_with_loi > 103.0:
            findings.append({
                "severity": "error",
                "category": "oxide_mass_balance",
                "message": (
                    f"Major oxide sum (+LOI) is {total_with_loi:.2f}%, outside the valid 92.0–103.0% range."
                ),
                "recommended_check": "Verify XRF fusion bead loss, decimal entry error, or missing LOI/alkali measurements.",
            })

    # Global oxide & phase bounds
    check_values: dict[str, float] = {}
    for k in ("SiO2", "Al2O3", "Fe2O3", "CaO", "MgO", "SO3", "C3S", "C3A"):
        if sample.get(k) is not None:
            check_values[k] = float(sample[k])
    if computed_chemistry is not None:
        check_values.setdefault("C3S", computed_chemistry["phases"]["C3S"])
        check_values.setdefault("C3A", computed_chemistry["phases"]["C3A"])

    for param, (low, high) in ANOMALY_BOUNDS.items():
        if param in check_values:
            val = check_values[param]
            if val < low or val > high:
                findings.append({
                    "severity": "warning",
                    "category": "oxide_out_of_bounds",
                    "message": f"{param} = {val:.2f}% is outside normal bounds ({low}–{high}%).",
                    "recommended_check": f"Verify {param} XRF channel / raw sample transcription.",
                })

    # Cement-specific physical bounds
    bounds = CEMENT_ANOMALY_BOUNDS.get(cement_type, CEMENT_ANOMALY_BOUNDS["OPC"])
    for param, (low, high) in bounds.items():
        if sample.get(param) is not None:
            val = float(sample[param])
            if val < low or val > high:
                findings.append({
                    "severity": "warning",
                    "category": "physical_out_of_bounds",
                    "message": (
                        f"{cement_type} {param} = {val:.2f} is outside expected range ({low}–{high})."
                    ),
                    "recommended_check": f"Inspect {param} lab instrument calibration and sheet entry.",
                })

    # Cross-test contradiction A: High Blaine paired with coarse %R,80 and low strength
    fin = float(sample["Fineness"]) if sample.get("Fineness") is not None else None
    r80 = float(sample["Residue_80"]) if sample.get("Residue_80") is not None else None
    s2 = float(sample["Strength_Early"]) if sample.get("Strength_Early") is not None else None
    s28 = float(sample["Strength_28D"]) if sample.get("Strength_28D") is not None else None

    if (
        cement_type in ("OPC", "SRC")
        and fin is not None and fin > 3600.0
        and r80 is not None and r80 >= 1.0
        and ((s28 is not None and s28 < 45.6) or (s2 is not None and s2 < 24.5))
    ):
        findings.append({
            "severity": "error",
            "category": "blaine_residue_strength_contradiction",
            "message": (
                f"Cross-test contradiction on {cement_type}: high Blaine ({fin:.0f} cm2/g) contradicts "
                f"coarse 80 um residue ({r80:.1f}%) and low strength "
                f"(2D={s2 if s2 is not None else 'n/a'} MPa, 28D={s28 if s28 is not None else 'n/a'} MPa)."
            ),
            "recommended_check": (
                "Check Blaine cell porosity/cake weight/manometer fluid, inspect 80 um sieve mesh, "
                "and verify sample ID matching between mill fineness and prism testing."
            ),
        })

    # Cross-test contradiction B: 2-day strength >= 28-day strength
    if s2 is not None and s28 is not None and s2 >= s28:
        findings.append({
            "severity": "error",
            "category": "strength_time_inversion",
            "message": (
                f"Physical strength inversion: 2-day strength ({s2:.1f} MPa) >= 28-day strength ({s28:.1f} MPa)."
            ),
            "recommended_check": (
                "Audit compression press load-cell calibration, curing bath temperature/humidity, "
                "or swapped 2D/28D columns in the daily sheet."
            ),
        })

    return {
        "is_anomalous": len(findings) > 0,
        "status": "FLAGGED" if findings else "PASS",
        "cement_type": cement_type,
        "findings": findings,
        "computed_chemistry": computed_chemistry,
    }


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    mx = mean(xs)
    my = mean(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    denom = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    if denom < 1e-12:
        return 0.0
    return sum(a * b for a, b in zip(dx, dy)) / denom


def audit_lab_series(records: list[dict[str, Any]], cement_type: str = "OPC") -> dict[str, Any]:
    """Audit a chronological series of lab records for systemic test-device or reporting drift."""
    if len(records) < 4:
        raise ValueError("audit_lab_series requires at least 4 records.")

    blaines = [float(r["Fineness"]) for r in records if r.get("Fineness") is not None]
    s2s = [float(r["Strength_Early"]) for r in records if r.get("Strength_Early") is not None]
    s28s = [float(r["Strength_28D"]) for r in records if r.get("Strength_28D") is not None]

    std_28d = stdev(s28s) if len(s28s) >= 2 else 0.0
    mean_28d = mean(s28s) if s28s else 0.0
    mean_2d = mean(s2s) if s2s else 0.0
    mean_blaine = mean(blaines) if blaines else 0.0

    paired_2d_28d = [
        (float(r["Strength_Early"]), float(r["Strength_28D"]))
        for r in records
        if r.get("Strength_Early") is not None and r.get("Strength_28D") is not None
    ]
    corr_2d_28d = (
        _pearson([p[0] for p in paired_2d_28d], [p[1] for p in paired_2d_28d])
        if paired_2d_28d
        else None
    )

    paired_blaine_28d = [
        (float(r["Fineness"]), float(r["Strength_28D"]))
        for r in records
        if r.get("Fineness") is not None and r.get("Strength_28D") is not None
    ]
    corr_blaine_28d = (
        _pearson([p[0] for p in paired_blaine_28d], [p[1] for p in paired_blaine_28d])
        if paired_blaine_28d
        else None
    )

    findings: list[dict[str, str]] = []

    # 1. Flat-band 28D reporting / decoupled from 2D strength
    if len(s28s) >= 4 and std_28d < 0.45 and (corr_2d_28d is None or corr_2d_28d < 0.08):
        findings.append({
            "severity": "error",
            "category": "flat_band_28d",
            "message": (
                f"28-day strength collapsed into a narrow band (std={std_28d:.2f} MPa, "
                f"range={min(s28s):.1f}–{max(s28s):.1f} MPa) with near-zero correlation to 2-day strength "
                f"(r={corr_2d_28d:+.2f})."
                if corr_2d_28d is not None
                else f"28-day strength collapsed into a narrow band (std={std_28d:.2f} MPa)."
            ),
            "recommended_check": (
                "Audit whether 28-day entries are being rounded/capped to a target band or whether "
                "the compression testing machine load-rate/curing tank has lost sensitivity."
            ),
        })

    # 2. Inverse Blaine vs 28D strength correlation
    if corr_blaine_28d is not None and corr_blaine_28d < -0.20:
        findings.append({
            "severity": "error",
            "category": "inverse_blaine_correlation",
            "message": (
                f"Negative Blaine vs 28-day strength correlation (r={corr_blaine_28d:+.2f}): "
                "higher logged fineness coincides with lower logged 28D strength."
            ),
            "recommended_check": (
                "Check Blaine permeameter calibration (cake mass/k-factor), cross-check against 80 um sieve "
                "residue (%R,80), and audit for high-Blaine outlier entries."
            ),
        })

    # 3. Step-drop in 28D strength while early strength and Blaine stay flat or rise
    mid = len(records) // 2
    first_half = records[:mid]
    second_half = records[mid:]
    s28_1 = [float(r["Strength_28D"]) for r in first_half if r.get("Strength_28D") is not None]
    s28_2 = [float(r["Strength_28D"]) for r in second_half if r.get("Strength_28D") is not None]
    s2_1 = [float(r["Strength_Early"]) for r in first_half if r.get("Strength_Early") is not None]
    s2_2 = [float(r["Strength_Early"]) for r in second_half if r.get("Strength_Early") is not None]
    bl_1 = [float(r["Fineness"]) for r in first_half if r.get("Fineness") is not None]
    bl_2 = [float(r["Fineness"]) for r in second_half if r.get("Fineness") is not None]

    delta_28d = (mean(s28_2) - mean(s28_1)) if (s28_1 and s28_2) else 0.0
    delta_2d = (mean(s2_2) - mean(s2_1)) if (s2_1 and s2_2) else 0.0
    delta_blaine = (mean(bl_2) - mean(bl_1)) if (bl_1 and bl_2) else 0.0

    if delta_28d < -2.5 and delta_2d >= -0.2 and delta_blaine >= -25.0:
        findings.append({
            "severity": "error",
            "category": "step_drop_28d_contradiction",
            "message": (
                f"28-day strength dropped by {delta_28d:+.2f} MPa between the first and second half "
                f"while 2-day strength ({delta_2d:+.2f} MPa) and Blaine ({delta_blaine:+.0f} cm2/g) "
                "remained flat or increased."
            ),
            "recommended_check": (
                "Inspect 28-day curing tank temperature/water chemistry, mold/prism compaction changes, "
                "standard sand lot change, or press calibration shift at the transition date."
            ),
        })

    return {
        "is_anomalous": len(findings) > 0,
        "status": "FLAGGED" if findings else "PASS",
        "cement_type": cement_type,
        "n_records": len(records),
        "metrics": {
            "mean_blaine": round(mean_blaine, 1),
            "mean_2d": round(mean_2d, 2),
            "mean_28d": round(mean_28d, 2),
            "std_28d": round(std_28d, 2),
            "corr_2d_28d": round(corr_2d_28d, 3) if corr_2d_28d is not None else None,
            "corr_blaine_28d": round(corr_blaine_28d, 3) if corr_blaine_28d is not None else None,
            "delta_28d_half": round(delta_28d, 2),
        },
        "findings": findings,
    }
