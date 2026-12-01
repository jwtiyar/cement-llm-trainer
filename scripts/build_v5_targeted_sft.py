#!/usr/bin/env python3
"""Build targeted v5 SFT examples covering clean ASTM/EN standards, abstention,
eval-identified engineering contrasts, tool-call JSON extraction, and strict Lab-QC formatting."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from cement_llm_trainer.physics import audit_lab_series
from cement_llm_trainer.sft_generator import SYSTEM_PROMPT

RAG_SYS_PROMPT = (
    "You are a senior cement plant chemist and process engineer. "
    "Answer strictly from the provided knowledge-base excerpts and cite sources as [1], [2], etc. "
    "If the excerpts do NOT contain the answer, explicitly state that the information is not found in the provided sources — do NOT invent numbers, standards, or facts."
)


def _pair(
    idx: int,
    topic_type: str,
    source: str,
    user: str,
    assistant: str,
    system: str = SYSTEM_PROMPT,
) -> dict[str, Any]:
    return {
        "id": f"v5_targeted_{idx:04d}",
        "category": "kb_qa_and_diagnosis",
        "topic_type": topic_type,
        "source": source,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def _standards_pairs() -> list[tuple[str, str, str, str]]:
    """Return (topic_type, source, question, answer) pairs grounded in the 5 clean standards."""
    s150 = "ASTM_C150_07_Portland_Cement.txt"
    s595 = "ASTM_C595_08a_Blended_Hydraulic_Cements.txt"
    s1157 = "ASTM_C1157_08a_Performance_Hydraulic_Cement.txt"
    s1565 = "ASTM_C1565_04_Pack_Set_Index.txt"
    sen = "BS_EN_197_1_2000_A1_2004_Common_Cements.txt"

    return [
        # ---------------- ASTM C150 (18 pairs) ----------------
        ("standard", s150, "What are the eight Portland cement types defined in ASTM C150-07 and their intended applications?",
         "ASTM C150-07 defines eight Portland cement types:\n- **Type I / IA:** General construction when special properties of other types are not required (`IA` is air-entrained).\n- **Type II / IIA:** General use where moderate sulfate resistance or moderate heat of hydration is desired.\n- **Type III / IIIA:** High early strength.\n- **Type IV:** Low heat of hydration.\n- **Type V:** High sulfate resistance."),
        ("standard", s150, "What ingredients are permitted in Portland cement under ASTM C150-07, and what is the limestone limit?",
         "Under ASTM C150-07 Section 5, cement may contain only:\n1. **Portland cement clinker**\n2. **Water or calcium sulfate** (within Table 1 SO3 and LOI limits)\n3. **Limestone:** up to **5.0% max by mass** of the final cement, provided it is naturally occurring with at least **70% CaCO3** (per C51) and all chemical/physical limits are met\n4. **Processing additions** meeting ASTM C465\n5. **Air-entraining additions** meeting ASTM C226 (for Types IA, IIA, IIIA only)."),
        ("standard", s150, "What are the ASTM C150-07 maximum SO3 limits across Types I, II, III, IV, and V?",
         "In ASTM C150-07 Table 1, maximum SO3 depends on cement type and C3A content:\n- **When C3A <= 8%:** Type I/IA = **3.0%**, Type II/IIA = **3.0%**, Type III/IIIA = **3.5%**, Type IV = **2.3%**, Type V = **2.3%**.\n- **When C3A > 8%:** Type I/IA = **3.5%**, Type III/IIIA = **4.5%** (not applicable for II, IV, V since their max C3A is <= 8%).\n- *Exception (Note D):* Table 1 SO3 limits may be exceeded when optimum SO3 (ASTM C563) is near/above the limit, provided **ASTM C1038** water-stored mortar bar expansion does not exceed **0.020% at 14 days**."),
        ("standard", s150, "When is a Portland cement permitted to exceed the ASTM C150 Table 1 SO3 limits?",
         "Per ASTM C150-07 Table 1 Note D, SO3 may exceed the Table 1 maximum only if optimum SO3 (determined by **ASTM C563**) is close to or above the limit **and** testing by **ASTM C1038** demonstrates that expansion in water does not exceed **0.020% at 14 days**."),
        ("standard", s150, "What are the ASTM C150-07 Table 1 limits for MgO, loss on ignition (LOI), and insoluble residue?",
         "Under ASTM C150-07 Table 1:\n- **MgO max:** **6.0%** for all types (I through V).\n- **Loss on Ignition (LOI) max:** **3.0%** for Types I, IA, II, IIA, III, IIIA, and V; **2.5%** for Type IV.\n- **Insoluble Residue max:** **0.75%** for all types."),
        ("standard", s150, "What are the Al2O3, Fe2O3, and Bogue phase limits for ASTM C150 Type II, Type IV, and Type V cements?",
         "In ASTM C150-07 Table 1:\n- **Type II / IIA:** Al2O3 <= **6.0%**, Fe2O3 <= **6.0%**, C3A <= **8%**, and **C3S + 4.75·C3A <= 100%** (controls heat of hydration; 7-day C186 heat checked every 6 months).\n- **Type IV:** Fe2O3 <= **6.5%**, C3S <= **35%**, C2S >= **40%**, C3A <= **7%**.\n- **Type V:** C3A <= **5%**, and **C4AF + 2·C3A** (or solid solution C4AF + C2F) <= **25%** (unless optional 14-day C452 expansion <= 0.040% is specified instead)."),
        ("standard", s150, "What optional composition limits exist in ASTM C150-07 Table 2 for low-alkali and Type III sulfate-resisting cements?",
         "ASTM C150-07 Table 2 (applicable only when requested):\n- **Low-alkali cement (all types):** Equivalent alkalies (`Na2O + 0.658·K2O`) <= **0.60%** max.\n- **Type III / IIIA moderate sulfate resistance:** C3A <= **8%** max.\n- **Type III / IIIA high sulfate resistance:** C3A <= **5%** max."),
        ("standard", s150, "What are the ASTM C150-07 Table 3 fineness requirements by Blaine air-permeability (C204) and turbidimeter (C115)?",
         "Under ASTM C150-07 Table 3 (not specified for Type III/IIIA):\n- **Blaine (C204):** Avg of last 5 consecutive samples >= **280 m2/kg**, any single sample >= **260 m2/kg**. For Types II, IIA, and IV: max avg = **420 m2/kg**, max single sample = **430 m2/kg** (except max fineness for II/IIA is waived if `C3S + 4.75·C3A <= 90`).\n- **Wagner Turbidimeter (C115):** Avg min = **160 m2/kg**, single sample min = **150 m2/kg**; max for II, IIA, IV = **240 m2/kg** avg / **245 m2/kg** single.\n- If a sample fails Blaine, the turbidimeter test governs."),
        ("standard", s150, "What are the mortar air content, autoclave expansion, and Vicat setting time limits in ASTM C150-07 Table 3?",
         "ASTM C150-07 Table 3 limits:\n- **Mortar Air Content (C185):** **12% max** for non-air-entrained (I, II, III, IV, V); **16% min to 22% max** for air-entrained (IA, IIA, IIIA).\n- **Autoclave Expansion (C151):** **0.80% max** for all types.\n- **Vicat Initial Setting Time (C191):** Minimum **45 minutes**, maximum **375 minutes** for all types."),
        ("standard", s150, "List the minimum compressive strengths (MPa) in ASTM C150-07 Table 3 and Table 4 across Types I, II, III, IV, and V.",
         "ASTM C150-07 standard compressive strength minimums (C109, MPa):\n- **Type I:** 3d **12.0**, 7d **19.0** (optional Table 4 28d = **28.0 MPa**; IA = 10.0 / 16.0 / opt 22.0).\n- **Type II:** 3d **10.0** (7.0 if optional heat limit invoked), 7d **17.0** (12.0 with heat limit), opt 28d **28.0** (22.0 with heat limit).\n- **Type III:** 1d **12.0**, 3d **24.0** (IIIA: 10.0 / 19.0).\n- **Type IV:** 7d **7.0**, 28d **17.0**.\n- **Type V:** 3d **8.0**, 7d **15.0**, 28d **21.0**."),
        ("standard", s150, "What optional physical limits are given in ASTM C150-07 Table 4?",
         "ASTM C150-07 Table 4 optional requirements:\n- **False set final penetration (C451):** >= **50% min** (all types).\n- **Heat of hydration (C186):** Type II/IIA 7-day <= **290 kJ/kg** (70 cal/g); Type IV 7-day <= **250 kJ/kg** (60 cal/g), 28-day <= **290 kJ/kg** (70 cal/g).\n- **14-day sulfate expansion (C452):** Type V <= **0.040% max** (which also satisfies Type II moderate sulfate resistance).\n- **Gillmore setting time (C266):** Initial >= **60 min**, final <= **600 min**."),
        ("standard", s150, "How does ASTM C150 Annex A1 adjust Bogue C3S and C4AF equations when Al2O3/Fe2O3 < 0.64 or when limestone (CO2) is added?",
         "In ASTM C150-07 Annex A1:\n- **Normal case (Al2O3/Fe2O3 >= 0.64):** `C3S = 4.071·CaO - 7.600·SiO2 - 6.718·Al2O3 - 1.430·Fe2O3 - 2.852·SO3 - 5.188·CO2`, `C2S = 2.867·SiO2 - 0.7544·C3S`, `C3A = 2.650·Al2O3 - 1.692·Fe2O3`, `C4AF = 3.043·Fe2O3`.\n- **Low A/F case (Al2O3/Fe2O3 < 0.64):** No C3A is present (`C3A = 0`). Instead a solid solution forms: `ss(C4AF + C2F) = 2.100·Al2O3 + 1.702·Fe2O3`, and `C3S = 4.071·CaO - 7.600·SiO2 - 4.479·Al2O3 - 2.859·Fe2O3 - 2.852·SO3 - 5.188·CO2`.\n- Notice the `-5.188·(%CO2)` term accounts for CaO bound in limestone filler (set `CO2 = 0` if no limestone is used). Also TiO2 and P2O5 must not be lumped with Al2O3."),
        ("standard", s150, "How is limestone content in Portland cement calculated under ASTM C150 Annex A2?",
         "Per ASTM C150-07 Annex A2:\n`% limestone in cement = (% CO2 in cement / % CO2 in limestone) * 100`\nAdditionally, `% CaCO3 in limestone = 2.274 * (% CO2 in limestone)`, and the limestone must contain at least **70% CaCO3**. Baseline CO2 (e.g., from carbonation) is included in the calculated limestone result."),
        ("standard", s150, "When can stored or underweight Portland cement be retested or rejected under ASTM C150-07 Section 11?",
         "Under ASTM C150-07 Section 11:\n- Bulk cement stored **> 6 months** or bagged cement held by a vendor **> 3 months** after completion of tests may be resampled and retested before use at the purchaser's option.\n- Individual packages more than **2% below** marked net weight (or an entire shipment if the average weight of **50 randomly selected packages** is below the marked weight) may be rejected."),
        ("standard", s150, "Does ASTM C150 allow Type I/II dual certification, and what must a Mill Test Report include?",
         "Yes — ASTM C150 Note 1 permits combined designations such as **Type I/II** when the cement satisfies all requirements of both types. Appendix X1 provides a standard Mill Test Report format listing Tables 1 & 3 standard chemical/physical results (and Tables 2 & 4 optional results if invoked), limestone % and CaCO3 %, potential Bogue phases (`C3S`, `C2S`, `C3A`, `C4AF`, `C4AF+2C3A`, `C3S+4.75C3A`), and certification statement."),
        ("standard", s150, "Why does ASTM C150 warn about comparing historical wet-chemistry C114 analyses with modern XRF/instrumental Bogue phases?",
         "In ASTM C150-07 Note A1.1, Reference and Alternate wet-chemistry methods in Test Methods C114 may co-precipitate **TiO2 and P2O5 with Al2O3** unless separately corrected, whereas rapid instrumental methods (XRF) usually isolate them. Because the C3A and C3S Bogue multipliers on Al2O3 are large (`2.650` and `-6.718`), uncorrected Al2O3 creates small systematic differences in calculated Bogue phases."),
        ("standard", s150, "What is the maximum C3S + 4.75·C3A limit in ASTM C150 Type II, and how does it interact with Table 3 maximum fineness and Table 4 heat of hydration?",
         "In ASTM C150-07 Table 1, Type II/IIA limits `C3S + 4.75·C3A <= 100%` (corresponding to ~335 kJ/kg / 80 cal/g 7-day heat of hydration).\n- If `C3S + 4.75·C3A <= 90`, Table 3's **420/430 m2/kg max Blaine fineness** limits for Type II/IIA are waived (Footnote F).\n- If the purchaser specifies **Table 4 optional heat of hydration** (<= 290 kJ/kg at 7 days), the `C3S + 4.75·C3A <= 100` limit does not apply and reduced 3d/7d/28d strength minimums (Table 3 Note H / Table 4) apply."),
        ("standard", s150, "How do ASTM C150 C3A and C4AF+2C3A limits for Type V change if ASTM C452 sulfate expansion is specified?",
         "Per ASTM C150-07 Table 1 Footnote C and Table 4 Footnote D, when the optional **14-day ASTM C452 sulfate expansion limit (0.040% max)** is specified for Type V, it **replaces** the prescriptive Table 1 limits on **C3A (<=5%)**, **C4AF + 2·C3A (<=25%)**, and any Fe2O3 limit — and meeting that Type V C452 limit also satisfies Type II moderate sulfate resistance."),

        # ---------------- ASTM C595 (14 pairs) ----------------
        ("standard", s595, "How does ASTM C595-08a classify and name blended hydraulic cements, and what slag/pozzolan ranges apply?",
         "ASTM C595-08a defines two primary blended families:\n- **Type IS(X):** Portland blast-furnace slag cement containing up to **95% slag** by mass (when `IS(>=70)` has >= 70% slag, hydrated lime per C821 is permitted).\n- **Type IP(X):** Portland-pozzolan cement containing up to **40% pozzolan** by mass.\nHere `(X)` is the whole-number target % of slag or pozzolan (allowed lot-to-lot variation **±5.0 mass %**). Optional suffixes: `(A)` air-entraining, `(MS)` moderate sulfate resistance, `(MH)` moderate heat, `(HS)` high sulfate resistance, `(LH)` low heat."),
        ("standard", s595, "What are the ASTM C595-08a Table 1 chemical limits for IS(<70), IS(>=70), and IP cements?",
         "Under ASTM C595-08a Table 1:\n- **MgO max:** **6.0%** for Type IP (not specified for IS).\n- **SO3 max:** **3.0%** for IS(<70); **4.0%** for IS(>=70) and IP (may be exceeded if C563 optimum SO3 is within 0.5% of/above limit and C265 24-h mortar extractable SO3 <= **0.50 g/L**).\n- **Sulfide (S2-) max:** **2.0%** for both IS(<70) and IS(>=70).\n- **Insoluble residue max:** **1.0%** for both IS(<70) and IS(>=70).\n- **LOI max:** **3.0%** for IS(<70), **4.0%** for IS(>=70), **5.0%** for IP."),
        ("standard", s595, "When a blended cement manufacturer provides a written oxide composition statement under ASTM C595 Section 7.2, what tolerances apply?",
         "Under ASTM C595-08a Section 7.2, analyzed oxide values must match the manufacturer's written statement within:\n- **SiO2:** ± **3%**\n- **Al2O3:** ± **2%**\n- **CaO:** ± **3%**\nFor example, a stated `SiO2: 32%` allows measured values between **29% and 35%**."),
        ("standard", s595, "What are the ASTM C595-08a Table 2 compressive strength, Vicat setting time, and autoclave requirements?",
         "In ASTM C595-08a Table 2:\n- **Compressive strength min (MPa):**\n  * `IS(<70)` and `IP`: 3d **13.0**, 7d **20.0**, 28d **25.0**.\n  * `IS(<70)(MS)` / `IP(MS)` and `(HS)`: 3d **11.0**, 7d **18.0**, 28d **25.0**.\n  * `IS(>=70)`: 7d **5.0**, 28d **11.0**.\n  * `IP(LH)`: 7d **11.0**, 28d **21.0**.\n  *(If MH or LH heat limit is invoked on IS/IP, strength limits are 80% of table values.)*\n- **Vicat initial set (C191):** **45 min min**, **7 hours max**.\n- **Autoclave (C151):** **0.80% max expansion**, **0.20% max contraction** (IS(>=70) cubes stay in moist cabinet **48 h** before initial reading)."),
        ("standard", s595, "What sulfate expansion (ASTM C1012) criteria govern Type MS and HS blended cements in ASTM C595-08a?",
         "In ASTM C595-08a Table 2 (ASTM C1012):\n- **Moderate Sulfate Resistance (MS):** Max expansion **0.10% at 180 days**.\n- **High Sulfate Resistance (HS):** Max expansion **0.05% at 180 days**, or **0.10% at 1 year** (if it passes 0.05% at 180 days, the 1-year test is not required; an HS cement is only rejected if it fails **both** 180-day and 1-year limits)."),
        ("standard", s595, "What are the ASTM C595 Table 3 requirements for pozzolans and slag (used in IS(<25))?",
         "Per ASTM C595-08a Table 3:\n- **Fineness retained on 45-µm (No. 325) sieve (C430):** **20.0% max**.\n- **Alkali reactivity of pozzolan for IP(<15) / IP(<15)-A (C227):** Max expansion **0.05% at 91 days** across six blends (2.5% to 15% with nonreactive sand; retest required if clinker equivalent Na2O changes by > 0.2%).\n- **28-day Activity Index with portland cement (Annex A1):** **75% min**."),
        ("standard", s595, "How is the 28-day Activity Index with Portland cement prepared and calculated under ASTM C595 Annex A1?",
         "Per ASTM C595-08a Annex A1 (using **687.5 g graded Ottawa sand**, water for flow 100–115):\n- **Control mix:** 250 g C150 portland cement.\n- **Pozzolan test mix:** 162.5 g portland cement + `(87.5 × sp_gr_sample / sp_gr_cement)` g pozzolan.\n- **Slag test mix:** 75 g portland cement + `(175 × sp_gr_slag / sp_gr_cement)` g slag.\nCubes cure 20–24 h at 23±2°C, then seal airtight at **38.0 ± 2.0 °C for 27 days**, and are tested at 28 days. `Activity Index (%) = (A / B) × 100` (single-operator CV = 3.8%, d2s = 10.7%)."),
        ("standard", s595, "What heat of hydration, drying shrinkage, and Pyrex mortar expansion limits apply in ASTM C595-08a?",
         "In ASTM C595-08a Table 2:\n- **Heat of hydration (C186, max kJ/kg):** `IP(LH)` = **250 kJ/kg** (60 cal/g) at 7d, **290 kJ/kg** (70 cal/g) at 28d; optional MH/LH on other types = **290** at 7d, **330** at 28d.\n- **IP(LH) water requirement & drying shrinkage (C157):** Water req <= **64%**, drying shrinkage (6d wet + 28d air) <= **0.15%**.\n- **Optional C227 mortar expansion (Pyrex No. 7740):** **0.020% max at 14 days**, **0.060% max at 8 weeks**."),
        ("standard", s595, "Why does ASTM C595 Note 2 warn concrete batchers about the absolute volume of blended cements?",
         "ASTM C595-08a Note 2 points out that slag and pozzolans have lower specific gravity than Portland clinker (~2.9–2.2 vs ~3.15), so **a given mass of blended cement occupies a larger absolute volume** than the same mass of Portland cement; mix designs and yield calculations should account for this."),
        ("standard", s595, "Under ASTM C595 Section 11, how many days from sampling are allowed to complete 3d, 7d, 14d, 28d, and 8-week tests?",
         "ASTM C595-08a Section 11 allows from sampling time:\n- 3-day test: **8 days**\n- 7-day test: **12 days**\n- 14-day test: **19 days**\n- 28-day test: **33 days**\n- 8-week test: **61 days**."),
        ("standard", s595, "What lot-to-lot compositional uniformity must the manufacturer certify under ASTM C595 Section 14.3?",
         "Under ASTM C595-08a Section 14.3, the manufacturer must state in writing upon request that the proportion of pozzolan or slag in the finished cement will not vary by more than **±5.0 mass %** of finished cement from lot to lot or within a lot."),
        ("standard", s595, "When testing slag or pozzolan intended to be interground with clinker for ASTM C595 Table 3 compliance, how must the lab sample be ground?",
         "Per ASTM C595-08a Section 8.2, pozzolan or slag to be interground with clinker must first be **ground in the laboratory to the fineness at which it is expected to exist in the finished cement** before testing Table 3 requirements, with the manufacturer specifying and reporting that target fineness."),
        ("standard", s595, "Compare mortar air-entrainment limits and strength rules between non-air-entrained and air-entrained cements in ASTM C595.",
         "In ASTM C595-08a Table 2, non-air-entrained blended cements have a mortar air content limit of **12% max**, while air-entrained equivalents `(A)` must maintain **19 ± 3% air by volume** and retain at least **80%** of the comparable non-air-entrained compressive strength."),
        ("standard", s595, "Why does ASTM C595 require Test Method C188 density measurement when testing air content of blended cement mortar (C185)?",
         "Under ASTM C595-08a Section 10.1.6, blended cements often have specific gravity different from `3.15` (the default for Portland cement). If actual density per **C188** differs from `3.15` by **more than 0.05**, the actual specific gravity must be used in the C185 mortar air calculation."),

        # ---------------- ASTM C1157 (12 pairs) ----------------
        ("standard", s1157, "How does ASTM C1157-08a fundamentally differ from ASTM C150 and ASTM C595?",
         "**ASTM C1157-08a** is a purely **performance-based specification** covering hydraulic cements with **no prescriptive limits on chemical composition or constituent proportions** (though C114 oxide analysis >= 98% of mass is reported for information). By contrast, **ASTM C150** (Portland cement) and **ASTM C595** (blended cement) enforce both chemical/ingredient restrictions and physical requirements."),
        ("standard", s1157, "What are the six principal cement types and Option R in ASTM C1157-08a?",
         "ASTM C1157-08a classifies six performance types (default is **GU** if unspecified):\n- **GU:** General Use\n- **HE:** High Early-Strength\n- **MS:** Moderate Sulfate Resistance\n- **HS:** High Sulfate Resistance\n- **MH:** Moderate Heat of Hydration\n- **LH:** Low Heat of Hydration\nPlus optional **Option R** (e.g., `Type MS(R)`) for **low reactivity with alkali-silica-reactive aggregates**."),
        ("standard", s1157, "What are the ASTM C1157-08a compressive strength minimums (MPa) across Types GU, HE, MS, HS, MH, and LH?",
         "In ASTM C1157-08a Table 1 (C109/C109M, MPa):\n- **1 day:** HE >= **10** (1450 psi).\n- **3 days:** GU >= **13**, HE >= **17**, MS >= **11**, HS >= **11**, MH >= **5**.\n- **7 days:** GU >= **20**, MS >= **18**, HS >= **18**, MH >= **11**, LH >= **11**.\n- **28 days:** GU >= **28**, HS >= **25**, LH >= **21** (optional Table 1 28d limits: MS >= **28.0**, MH >= **22.0**)."),
        ("standard", s1157, "What Vicat setting time, autoclave, mortar bar expansion, and early-stiffening limits apply in ASTM C1157-08a?",
         "In ASTM C1157-08a Table 1 (all types GU through LH):\n- **Autoclave expansion (C151):** <= **0.80%** (48 h moist cure before reading if 1d strength < 3.4 MPa).\n- **Vicat initial set (C191):** >= **45 min**, <= **420 min** (7 hours).\n- **Mortar bar water expansion (C1038, 14 days):** <= **0.020%**.\n- **Optional Early Stiffening (C451):** Final penetration >= **50%**."),
        ("standard", s1157, "What are the sulfate resistance (C1012), heat of hydration (C186), and Option R (C227) expansion limits in ASTM C1157-08a?",
         "In ASTM C1157-08a Table 1:\n- **Sulfate resistance (C1012):** Type MS <= **0.10% at 6 months**; Type HS <= **0.05% at 6 months** or <= **0.10% at 1 year** (1-year test waived if 6-month passes 0.05%).\n- **Heat of hydration (C186):** Type MH <= **290 kJ/kg** at 7d; Type LH <= **250 kJ/kg** at 7d and <= **290 kJ/kg** at 28d.\n- **Optional Option R (ASR, C227 with borosilicate glass):** <= **0.020% at 14 days**, <= **0.060% at 56 days**."),
        ("standard", s1157, "What composition-change thresholds trigger mandatory retesting of sulfate resistance or Option R under ASTM C1157 Section 11.2?",
         "Under ASTM C1157-08a Section 11.2.1.1 (otherwise tested >= every 12 months), retesting is mandatory if:\n1. An ingredient **>= 10% by mass** changes by **±5% or more by mass** (e.g., 25% slag/fly ash moving outside 20%–30%).\n2. An ingredient **< 10% by mass** changes by **±50% or more of its previous amount** (e.g., 5% silica fume moving outside 2.5%–7.5%).\n3. **SiO2 or CaO** in the cement (or in any >= 10% ingredient) changes by **±3% or more by mass** (e.g., 20% SiO2 moving outside 17%–23%)."),
        ("standard", s1157, "Does ASTM C1157 set a numerical Blaine fineness limit or C114 oxide limits?",
         "No numerical limits are specified for fineness or oxide percentages in ASTM C1157-08a. However, **Blaine surface area (C204) and 45-µm sieve residue (C430)** must be reported on certificates, and major/minor oxides plus LOI totaling **>= 98% of mass** must be analyzed per ASTM C114 for informational reporting."),
        ("standard", s1157, "How must ingredients be declared on bags and certifications under ASTM C1157 Section 15?",
         "ASTM C1157-08a Section 15 requires listing generic ingredient names in **decreasing order of abundance**, grouped per Note 8 as Cement (portland cement/clinker), Calcium Ingredient (calcium carbonate, limestone, lime, hydrated lime, CKD), Pozzolan (Class F/C fly ash, natural pozzolan, silica fume), Slag (granulated iron blast-furnace slag), and Additions (calcium sulfate, water reducer, accelerator, retarder, air-entraining, processing addition)."),
        ("standard", s1157, "How do Vicat maximum setting time and standard 28-day Type GU/Type I strength compare between ASTM C150 and ASTM C1157?",
         "- **Vicat initial set max:** **375 min** (6 h 15 min) in ASTM C150 vs **420 min** (7 h) in ASTM C1157 (both share **45 min min**).\n- **28-day min strength for General Use:** Mandatory **28 MPa** in ASTM C1157 Type GU vs **optional** Table 4 requirement (**28.0 MPa**) in ASTM C150 Type I."),
        ("standard", s1157, "Under ASTM C1157 Section 13, when is cement subject to retest due to storage age or rejection due to bag weight?",
         "In ASTM C1157-08a Section 13.2–13.3: bulk cement stored **> 6 months** or bagged cement in a vendor's custody **> 3 months** may be resampled/retested and rejected if non-compliant; individual bags **> 2% below** marked mass (or if a 50-bag random sample averages below marked mass) are rejected."),
        ("standard", s1157, "Why does ASTM C1157 Note 4 caution against testing small aged samples as representative of fresh mill cement?",
         "ASTM C1157-08a Note 4 states that aging effects on **small samples stored for long periods** can alter test results so they no longer represent freshly ground cement or large-volume silo-stored cement."),
        ("standard", s1157, "How is ASTM C1157 air content of mortar (C185) corrected when the cement density is not 3.15 Mg/m3?",
         "Per ASTM C1157-08a Section 9.6, whenever the cement density measured by **ASTM C188** differs from **3.15 Mg/m3 by more than 0.05 Mg/m3**, the actual measured density must be used in the C185 mortar air content calculation."),

        # ---------------- ASTM C1565 (10 pairs) ----------------
        ("standard", s1565, "What is the ASTM C1565-04 Pack-Set Index (P.S.I.), and what field flowability ranges correspond to P.S.I. values?",
         "Under **ASTM C1565-04**, the **Pack-Set Index (P.S.I.)** is the number of 180° half-turns on a Roto-Tester required to collapse a vibration-consolidated cement bed from the bottom of a 250 mL Erlenmeyer flask (averaged over 5 runs and rounded to the nearest whole number).\nGeneral field flowability guidance on **freshly ground cement**:\n- **P.S.I. 0–15:** Satisfactory flowability\n- **P.S.I. 16–25:** Tenable / borderline\n- **P.S.I. > 25:** Unsatisfactory flowability (unloading difficulties likely). It is a routine GO-NO GO production control test, not a purchase specification."),
        ("standard", s1565, "According to ASTM C1565-04 Section 5.7, how does pack set differ from warehouse set?",
         "**Pack set** is mechanical consolidation of dry hydraulic cement (from silo compaction or vibration in bulk railcars/trucks) that resists flow until mechanical effort/aeration is applied. **Warehouse set** is chemical **surface hydration of cement from adsorbed moisture** during damp storage."),
        ("standard", s1565, "What sample mass, conditioning temperature/humidity, and sieve size are required in ASTM C1565-04?",
         "Per ASTM C1565-04 Sections 9–10:\n- **Room & material conditioning:** **23.0 ± 3.0 °C**, relative humidity **>= 50% min**.\n- **Pre-test sieving:** Sieve all samples through an **850-µm (No. 20)** mesh screen.\n- **Sample mass:** **100.0 ± 0.1 g** of cement (or **90.0 ± 0.1 g** for ASTM Type III high-early-strength cement) in a 250 mL Erlenmeyer flask with a No. 14 cork."),
        ("standard", s1565, "How is 'maximum voltage' determined for the vibrating table in ASTM C1565-04, and when must it be recalibrated?",
         "In ASTM C1565-04 Section 8, start at low voltage (typically 40–60 V) giving P.S.I. ≈ 0 after 15 s vibration, increment by **2 V** until P.S.I. > 0, and keep increasing by **2 V** until P.S.I. **drops below the preceding step** — that preceding peak voltage is the **maximum voltage**. It must be re-determined for each cement type/source, field samples, any flask/cork/hardware change, and at least **once every month**."),
        ("standard", s1565, "Describe the de-agglomeration, vibration, and Roto-Tester collapse procedure in ASTM C1565-04.",
         "Per ASTM C1565-04 Section 10:\n1. **De-agglomerate:** Hold flask nearly horizontal (70°–90° from vertical), rotate half-turns in one direction at **2 half-turns/s for >= 10 s**, then hold upright and gently swirl to level the bed.\n2. **Vibrate:** Clamp flask inside retaining dowels on the 60 Hz vibrating table and run for **15 s** at the predetermined maximum voltage.\n3. **Roto-Test:** Mount horizontally flush against the plate rotating in 180° steps at **~40 half-rotations/min**; count half-turns until complete collapse (invalid if partial collapse fails to finish within 2 extra half-turns; cap and record `50+` if turns exceed 50).\n4. Average **5 runs** to the nearest whole number (e.g., `P.S.I. = 10 at 56 v`)."),
        ("standard", s1565, "Why can't two 250 mL Erlenmeyer flasks be swapped freely in ASTM C1565 testing?",
         "ASTM C1565-04 Section 7.1 & Note 4 state that slight wall/geometry differences among rated 250 mL flasks cause significant differences in P.S.I. Therefore flasks are **not interchangeable**; each flask-and-cork pair requires its own maximum-voltage calibration."),
        ("standard", s1565, "Why does ASTM C1565 Note 2 require hot cement samples to be cooled with minimal aeration?",
         "Hot cement gives a different pack-set index than room-temperature cement, so it must be cooled to **23 ± 3 °C**; however, excessive aeration during cooling exposes particles to moisture and **CO2 adsorption**, which artificially lowers pack-set tendency."),
        ("standard", s1565, "What major interferences can skew ASTM C1565 pack-set index repeatability?",
         "Section 6 of ASTM C1565-04 highlights: sample aging/exposure (freshly ground cement has higher P.S.I. than aged silo cement), sample temperature, room humidity (<50% RH), non-level or flexible bench support, table armature air gap, and AC line frequency variations."),
        ("standard", s1565, "Why does ASTM C1565 discourage applying fresh-cement P.S.I. cutoffs directly to job-site cement samples?",
         "Per Section 5.4, additional exposure, aeration, and aging after cement leaves the manufacturing mill change its apparent pack-set index, so fresh-cement ranges (`0–15` / `16–25` / `>25`) cannot be applied blindly to field/job cement without accounting for sample history."),
        ("standard", s1565, "How does ASTM C1565 specify reporting the Pack-Set Index result?",
         "Per Section 12.1 of ASTM C1565-04, report the average of 5 determinations rounded to the nearest **whole number** (abbreviated `P.S.I.`) together with the **maximum voltage** used, e.g., `P.S.I. = 10 at 56 v` (or `50+` if any run exceeds 50 half-turns)."),

        # ---------------- BS EN 197-1 (20 pairs) ----------------
        ("standard", sen, "How many common cement products and strength classes are defined in EN 197-1:2000 (+A1:2004)?",
         "EN 197-1 defines **27 distinct common cement products** grouped into five main types (**CEM I, CEM II, CEM III, CEM IV, CEM V**) across **six strength classes** (**32,5 N, 32,5 R, 42,5 N, 42,5 R, 52,5 N, 52,5 R**), plus optional low-heat notation **LH** (<= **270 J/g** heat of hydration at 7d/41h per EN 196-8/9)."),
        ("standard", sen, "Under EN 197-1 Section 5.2.1, what compositional limits must Portland cement clinker (K) satisfy?",
         "Under EN 197-1 Section 5.2.1, Portland cement clinker (K) must contain:\n- At least **2/3 by mass** calcium silicates (`3CaO·SiO2 + 2CaO·SiO2`)\n- Mass ratio **CaO / SiO2 >= 2.0**\n- **MgO <= 5.0% by mass**.\nAnd for any finished CEM cement (Section 4), `reactive CaO + reactive SiO2 >= 50%` by mass."),
        ("standard", sen, "How does EN 197-1 define reactive CaO and reactive SiO2?",
         "Per EN 197-1 Sections 3.1–3.2:\n- **Reactive CaO:** Total CaO minus the CaCO3 fraction (from CO2) and minus the CaSO4 fraction (from SO3 remaining after alkali sulfates).\n- **Reactive SiO2:** Total SiO2 minus the fraction insoluble in **HCl and boiling KOH** (EN 196-2), on a dry basis."),
        ("standard", sen, "What are the clinker and limestone requirements for CEM I, CEM II/A-L, CEM II/A-LL, CEM II/B-L, and CEM II/B-LL in EN 197-1?",
         "In EN 197-1 Table 1 & Section 5.2.6:\n- **CEM I:** **95–100%** clinker K (0–5% minor additional constituents).\n- **CEM II/A-L or A-LL:** **80–94%** K, **6–20%** limestone.\n- **CEM II/B-L or B-LL:** **65–79%** K, **21–35%** limestone.\nLimestone constituent must have **CaCO3 >= 75%**, methylene blue clay content **<= 1.20 g/100 g**, and TOC **<= 0.20%** for **LL** vs **<= 0.50%** for **L**."),
        ("standard", sen, "What clinker and slag percentages define CEM II/A-S, CEM II/B-S, CEM III/A, CEM III/B, and CEM III/C in EN 197-1?",
         "In EN 197-1 Table 1 (main + minor constituents = 100%):\n- **CEM II/A-S:** **80–94%** K, **6–20%** slag (S)\n- **CEM II/B-S:** **65–79%** K, **21–35%** slag\n- **CEM III/A:** **35–64%** K, **36–65%** slag\n- **CEM III/B:** **20–34%** K, **66–80%** slag\n- **CEM III/C:** **5–19%** K, **81–95%** slag\n*(Slag S must have >= 2/3 glassy phase, >= 2/3 CaO+MgO+SiO2, and `(CaO+MgO)/SiO2 > 1.0`.)*"),
        ("standard", sen, "List the EN 197-1 Table 1 compositions for pozzolanic (CEM IV) and composite (CEM V) cements and silica fume cement (CEM II/A-D).",
         "In EN 197-1 Table 1:\n- **CEM II/A-D:** **90–94%** K, **6–10%** silica fume D (silica fume is capped at **10%** max, with >=85% amorphous SiO2, BET >= 15 m2/g, LOI <= 4.0%).\n- **CEM IV/A:** **65–89%** K, **11–35%** pozzolans (`D + P + Q + V + W`).\n- **CEM IV/B:** **45–64%** K, **36–55%** pozzolans.\n- **CEM V/A:** **40–64%** K, **18–30%** slag S, **18–30%** (`P + Q + V`).\n- **CEM V/B:** **20–38%** K, **31–50%** slag S, **31–50%** (`P + Q + V`)."),
        ("standard", sen, "How does EN 197-1 distinguish siliceous fly ash (V) from calcareous fly ash (W)?",
         "Under EN 197-1 Sections 5.2.4.2–5.2.4.3:\n- **Siliceous fly ash (V):** Reactive CaO **< 10.0%**, reactive SiO2 **>= 25.0%**, free CaO <= **1.0%** (or <= 2.5% if 30/70 CEM I blend soundness <= 10 mm).\n- **Calcareous fly ash (W):** Reactive CaO **>= 10.0%** (10–15% requires reactive SiO2 >= **25.0%**; >15% requires ground ash 28d mortar strength >= **10.0 MPa**); soundness <= 10 mm.\nFly ash LOI (1 h ignition) is <= **5.0%** (or up to **7.0%** where nationally permitted, such as UK Annex NE)."),
        ("standard", sen, "What are the EN 197-1 Table 2 early/standard compressive strengths, initial setting times, and soundness limits?",
         "In EN 197-1 Table 2 (characteristic values, MPa):\n- **32,5 N:** 7d >= **16.0**, 28d **32.5–52.5**, initial set >= **75 min**\n- **32,5 R:** 2d >= **10.0**, 28d **32.5–52.5**, initial set >= **75 min**\n- **42,5 N:** 2d >= **10.0**, 28d **42.5–62.5**, initial set >= **60 min**\n- **42,5 R:** 2d >= **20.0**, 28d **42.5–62.5**, initial set >= **60 min**\n- **52,5 N:** 2d >= **20.0**, 28d >= **52.5** (no upper limit), initial set >= **45 min**\n- **52,5 R:** 2d >= **30.0**, 28d >= **52.5** (no upper limit), initial set >= **45 min**\n- **Soundness (EN 196-3 expansion):** <= **10 mm** for all classes."),
        ("standard", sen, "What are the EN 197-1 Table 3 characteristic chemical limits (LOI, insoluble residue, SO3, chloride) for CEM cements?",
         "In EN 197-1 Table 3 (by mass of final cement):\n- **LOI (EN 196-2):** <= **5.0%** (CEM I, CEM III).\n- **Insoluble residue (HCl + Na2CO3):** <= **5.0%** (CEM I, CEM III).\n- **Sulfate as SO3:** <= **3.5%** for CEM I/II/IV/V in classes 32,5 N, 32,5 R, 42,5 N; <= **4.0%** for 42,5 R, 52,5 N, 52,5 R and all CEM III; **up to 4.5%** allowed for **CEM II/B-T** and **CEM III/C**.\n- **Chloride (EN 196-21):** <= **0.10%** (CEM III may exceed 0.10% if declared on bag/delivery note).\n- **Pozzolanicity (EN 196-5):** Satisfies test for **CEM IV**."),
        ("standard", sen, "What are the EN 197-1 Table 8 single-result limit values (the strict spot-sample rejection thresholds)?",
         "Per EN 197-1 Table 8, any **single spot sample** must stay within:\n- **28-day strength min:** **30.0 MPa** (32,5), **40.0 MPa** (42,5), **50.0 MPa** (52,5).\n- **Initial setting min:** **60 min** (32,5), **50 min** (42,5), **40 min** (52,5); soundness <= **10 mm**.\n- **Max SO3:** **4.0%** (32,5 & 42,5 N for I/II/IV/V), **4.5%** (42,5 R & 52,5 for I/II/IV/V, plus III/A & III/B), **5.0%** (CEM II/B-T & CEM III/C).\n- **Max Chloride:** **0.10%**; **LH heat:** <= **300 J/g**; **Pozzolanicity:** positive at 15 d; **Constituent %:** **-2/+2%** outside Table 1 range."),
        ("standard", sen, "Explain EN 197-1 Section 9 statistical conformity: what are Pk, CR, inspection by variables, and inspection by attributes?",
         "EN 197-1 evaluates autocontrol spot samples over a **12-month control period** (CR = **5%** allowable acceptance probability):\n- **Percentile Pk:** **5%** for early and lower standard strength; **10%** for upper standard strength, physical, and chemical properties.\n- **By variables (normal data, Table 6):** `mean - kA·s >= L` and `mean + kA·s <= U` (e.g., for n=20–21: `kA = 2.40` at Pk=5% / `1.93` at Pk=10%; for n>400: `kA = 1.78` / `1.40`).\n- **By attributes (Table 7):** Count defects `cD <= cA` (e.g., n=20–39 -> `cA=0`; 40–54 -> `1`; 100–109 -> `5`)."),
        ("standard", sen, "Write out the EN 197-1 standard designations for: (1) high-early 42.5 Portland cement, (2) 32.5 R composite cement with slag, fly ash, and limestone, and (3) low-heat 32.5 N CEM III/B.",
         "Per EN 197-1 Section 8:\n1. `Portland cement EN 197-1 - CEM I 42,5 R`\n2. `Portland-composite cement EN 197-1 - CEM II/A-M (S-V-L) 32,5 R`\n3. `Blastfurnace cement EN 197-1 - CEM III/B 32,5 N - LH`"),
        ("standard", sen, "What are the limits on additives (grinding aids/admixtures) and minor additional constituents in EN 197-1?",
         "Under EN 197-1 Sections 3.4, 5.3, and 5.5:\n- **Minor additional constituents:** <= **5% total** by mass of main + minor constituents.\n- **Additives (processing/functional):** Total <= **1.0%** by mass of cement (excluding pigments); **organic additives (dry basis) <= 0.5%** by mass."),
        ("standard", sen, "What burnt shale (T) requirements apply in EN 197-1 Section 5.2.5?",
         "Burnt shale (T, typically burnt oil shale produced at **~800 °C**) contains C2S and monocalcium aluminate plus pozzolanic SiO2. Finely ground burnt shale alone must reach **>= 25.0 MPa compressive strength at 28 days** (EN 196-1) and <= **10 mm soundness expansion** when tested as a 30/70 blend with CEM I."),
        ("standard", sen, "What are the minimum routine autocontrol testing frequencies in EN 197-1 Table 4?",
         "Routine testing frequencies in EN 197-1 Table 4:\n- **2/week:** Strength (EN 196-1), initial setting time (EN 196-3), sulfate content (EN 196-2).\n- **1/week:** Soundness (EN 196-3).\n- **2/month:** LOI & insoluble residue (CEM I/III), chloride content (can drop to 1/month if 12-month results never exceed 50% of limit), pozzolanicity (CEM IV).\n- **1/month:** Composition and LH heat of hydration.\n*(All double/step up to 4/week or 1/week during initial period for a new cement type.)*"),
        ("standard", sen, "How does BS EN 197-1 Table NB.2 credit alkali contributions from slag or siliceous fly ash when calculating declared mean alkali?",
         "Under BS EN 197-1 Table NB.2 (of main+minor constituent sum):\n- **Slag (S):** 6–25% counts **100%** of slag alkali; 26–41% counts **50%**; **>= 42% counts 0%**.\n- **Siliceous fly ash (V):** 6–20% counts **100%**; 21–25% counts **20%**; **>= 26% counts 0%**."),
        ("standard", sen, "Why are EN 197-1 bagged cements limited to 4–6 weeks storage guidance in National Annex NF, and what test temperature is mandatory?",
         "Per BS EN 197-1 National Annex NF:\n- **Storage (NF.3):** Paper bags stored > **4 to 6 weeks** (and sooner in high humidity) suffer **significant strength losses** due to moisture/aeration; store off the ground, <= 8 bags high, weatherproofed, FIFO.\n- **Test temp (NF.4):** BS EN 196-1 & 196-3 require testing strength and setting time strictly at **(20 ± 1) °C**."),
        ("standard", sen, "Which EN 197-1 cement types improve sulfate resistance and reduce ASR risk per National Annex NF?",
         "Per BS EN 197-1 National Annex NF.7–NF.8:\n- **Mitigating Alkali-Silica Reaction (ASR):** `CEM II/A-S`, `CEM II/B-S`, `CEM III/A-C`, `CEM II/A-V`, `CEM II/B-V`, `CEM IV/A`, `CEM IV/B`.\n- **High Sulfate Resistance:** `CEM III/B`, `CEM III/C`, `CEM II/B-V`, `CEM IV/A`, `CEM IV/B` (whereas limestone cements `CEM II/A-L & LL` are restricted to Class 1 mild sulfate conditions only)."),
        ("standard", sen, "Compare ASTM C150 Type I vs EN 197-1 CEM I on maximum SO3, MgO, LOI, and minor/limestone additions.",
         "- **Max SO3:** ASTM C150 Type I = **3.0%** (C3A<=8%) / **3.5%** (C3A>8%); EN 197-1 CEM I = **3.5%** (32,5/42,5 N) / **4.0%** (42,5 R/52,5) characteristic.\n- **Max MgO:** ASTM C150 finished cement **<= 6.0%**; EN 197-1 clinker K **<= 5.0%**.\n- **Max LOI / Insoluble Residue:** ASTM C150 = **3.0% / 0.75%**; EN 197-1 CEM I = **5.0% / 5.0%**.\n- **Limestone / Minor constituents:** Both allow up to **5.0%** minor constituents / limestone."),
        ("standard", sen, "What attestation system and CE marking items are required under EN 197-1 Annex ZA?",
         "EN 197-1 uses EU **Attestation of Conformity System 1+** (factory production control + audit-testing of samples by an EU notified body, EC Certificate & Declaration of Conformity). CE marking (Figure ZA.1) shows the CE logo, notified body ID, producer name/address, factory, last 2 digits of year, EC certificate number, `EN 197-1`, standard designation (e.g., `CEM I 42,5R`), and declared chloride/fly-ash-LOI/admixture notes where applicable."),
    ]


def _abstention_pairs() -> list[tuple[str, str, str, str, str]]:
    """Return (topic_type, source, user_prompt, assistant_answer, system_prompt) for RAG & closed-book abstention."""
    items: list[tuple[str, str, str, str, str]] = []

    # 16 RAG excerpt trap pairs (unanswerable from excerpts, fake standards/phases, wrong domain)
    rag_traps = [
        (
            "[1] Source: ASTM_C150_07_Portland_Cement.txt\nTable 1: MgO max 6.0% for Types I–V; SO3 max 3.0% (C3A<=8%) or 3.5% (C3A>8%) for Type I.\n\n[2] Source: BS_EN_197_1_2000_A1_2004_Common_Cements.txt\nCEM I: 95-100% clinker; SO3 <= 3.5% or 4.0%.",
            "What is the maximum chromium-VI limit in ASTM C8842-25 for marine oil-well cement?",
            "The information about ASTM C8842-25 or any chromium-VI limit for marine oil-well cement is not found in the provided sources. Please do not invent limits for an unverified standard.",
        ),
        (
            "[1] Source: 46655215-Cement-Chemistry-2nd-Edition.pdf\nMain Bogue phases in Portland clinker are alite (C3S), belite (C2S), aluminate (C3A), and ferrite (C4AF).\n\n[2] Source: ASTM_C150_07_Portland_Cement.txt\nAnnex A1 gives Bogue formulas: C3S = 4.071 CaO - 7.600 SiO2 - 6.718 Al2O3 - 1.430 Fe2O3 - 2.852 SO3.",
            "What is the Bogue formula multiplier for 'Titanium-Belite Alpha-9' in OPC clinker?",
            "The information is not found in the provided sources — neither the excerpts nor standard ASTM C150 Bogue chemistry define a 'Titanium-Belite Alpha-9' phase or multiplier.",
        ),
        (
            "[1] Source: The Cement Plant Operations Handbook by Philip A. Alsop\nSpecific heat consumption in dry-process preheater-precalciner kilns is typically 710–780 kcal/kg clinker; cooler air volume is 3.0–3.15 Nm3/kg clinker.",
            "What was the exact natural gas tariff in USD/MMBtu paid by Najaf Cement Plant in November 2026?",
            "The information is not found in the provided sources. The excerpts cover typical kiln thermal consumption and cooler airflow, not plant-specific commercial utility tariffs or 2026 financial records.",
        ),
        (
            "[1] Source: cement data book-1-duda - Complete.pdf\nO-Sepa air separator uses primary air from mill vent + bleed damper and secondary air from auxiliary vent + bleed damper.",
            "What was the serial number and purchase invoice price of the O-Sepa separator installed on Finish Mill #2 in 2025?",
            "The information is not found in the provided sources. Equipment serial numbers and commercial invoice prices are plant procurement records not present in the technical excerpts.",
        ),
        (
            "[1] Source: ASTM_C1157_08a_Performance_Hydraulic_Cement.txt\nType HS 6-month C1012 sulfate expansion max 0.05%; Type MS max 0.10%.\n\n[2] Source: ASTM_C595_08a_Blended_Hydraulic_Cements.txt\nType IP pozzolan <= 40%.",
            "What is the minimum 90-day flexural strength required for ASTM C1157 Type HS under zero-gravity lunar curing?",
            "The information is not found in the provided sources. ASTM C1157 Table 1 specifies 3-day, 7-day, and 28-day compressive strengths and C1012 sulfate expansion, not 90-day flexural strength or lunar curing.",
        ),
        (
            "[1] Source: astm-c114-chemical-analysis.pdf\nTest Method C114 covers referee and optional rapid methods for hydraulic cement chemical analysis, including CaO, SiO2, Al2O3, Fe2O3, MgO, SO3, LOI, IR, and alkalis.",
            "What ICP-MS plasma RF wattage (in kW) is mandated for uranium isotope ratios in ASTM C114?",
            "The information is not found in the provided sources. ASTM C114 covers hydraulic cement oxide and minor constituent analysis, not uranium isotope ratios or ICP-MS plasma wattage.",
        ),
        (
            "[1] Source: NIST_TN1877_Stutzman_Clinker_Cement_Microstructure.pdf\nOptical and SEM microscopy identify alite (angular, hexagonal cross-sections), belite (rounded, multidirectional lamellae), C3A, and ferrite interstitial matrix.",
            "What exact Vickers microhardness (in GPa) did Stutzman measure for synthetic carbon-nanotube graphene-doped clinker?",
            "The information is not found in the provided sources. The excerpt describes optical/SEM identification of standard clinker phases (alite, belite, aluminate, ferrite) and does not mention graphene-doped clinker or Vickers microhardness values.",
        ),
        (
            "[1] Source: ASTM_C1565_04_Pack_Set_Index.txt\nCondition room at 23.0 ± 3.0 °C and >= 50% RH; sieve through 850-µm No. 20 screen; weigh 100.0 g sample (90.0 g Type III).",
            "What ultrasonic frequency in MHz is used in ASTM C1565 to liquefy packed cement silos?",
            "The information is not found in the provided sources. ASTM C1565 uses a 60 Hz electromagnetic vibrating table and a Roto-Tester mechanical turn counter on a 250 mL flask, not MHz ultrasonics or silo fluidizers.",
        ),
        (
            "[1] Source: FHWA-HRT-06-079_Concrete_Materials_Incompatibility_Vol1.pdf\nFlash set involves rapid C3A hydration with heat evolution; false set involves hemihydrate (plaster) gypsum crystallization.",
            "What brand-name polycarboxylate polymer dosage (in mL/100 kg) was banned in Eurocode EN 197-99 in 2028?",
            "The information is not found in the provided sources. No standard 'EN 197-99' or 2028 admixture ban is mentioned in the excerpts.",
        ),
        (
            "[1] Source: 111658903-Kiln-Burning-Systems.pdf\nRotary kiln burning zone refractory experiences thermal shock, mechanical ovality stress, and alkali-sulfate infiltration.",
            "What was the exact downtime cost in EUR/hour reported by Heidelberg Materials for Kiln #4 at Heidelberg plant in February 2026?",
            "The information is not found in the provided sources. Commercial downtime costs for a specific plant/month are not contained in the kiln engineering excerpts.",
        ),
        (
            "[1] Source: BS_EN_197_1_2000_A1_2004_Common_Cements.txt\nCEM III/B contains 66–80% blastfurnace slag and 20–34% Portland cement clinker.",
            "What is the maximum allowable radioactive Cesium-137 activity (Bq/kg) specified in BS EN 197-1 Table 3?",
            "The information is not found in the provided sources. BS EN 197-1 Table 3 specifies limits for LOI, insoluble residue, sulfate (SO3), chloride, and pozzolanicity—not Cesium-137 radioactivity.",
        ),
        (
            "[1] Source: kupdf.net_cement-plant-operation-handbookpdf.pdf\nRaw mix burnability improves with finer quartz silica (<45 µm) and lower Silica Modulus.",
            "What specific Bond Work Index (kWh/t) did the Basra Plant limestone quarry test at pit bench #7 on May 12, 2025?",
            "The information is not found in the provided sources. Quarry bench-specific Bond Work Index test records for May 2025 are not present in the handbook excerpts.",
        ),
        (
            "[1] Source: ASTM_C150_07_Portland_Cement.txt\nLimestone content in Portland cement is capped at 5.0% by mass and must have >= 70% CaCO3.",
            "What is the maximum magnetic susceptibility threshold (in SI units) required for Type V cement under ASTM C150 Table 1?",
            "The information is not found in the provided sources. ASTM C150 Table 1 sets chemical oxide and Bogue phase limits (MgO, SO3, C3A, C4AF+2C3A), not magnetic susceptibility.",
        ),
        (
            "[1] Source: ASTM_C595_08a_Blended_Hydraulic_Cements.txt\nType IS(>=70) 7-day compressive strength min is 5.0 MPa and 28-day min is 11.0 MPa.",
            "What is the minimum 365-day flexural tensile strength (MPa) required for Type IS(>=70) in ASTM C595 Table 2?",
            "The information is not found in the provided sources. ASTM C595 Table 2 specifies 7-day and 28-day compressive strengths for Type IS(>=70), not 365-day flexural tensile strength.",
        ),
        (
            "[1] Source: NIST_Ferraris_Cement_PSD_ASTM_Round_Robin.pdf\nLaser diffraction particle size distribution requires instrument- and dispersion-protocol consistency across laboratories.",
            "Which exact laser manufacturer model did ASTM Mandate exclusively in C204 for Blaine air permeability?",
            "The information is not found in the provided sources. ASTM C204 is a Blaine air-permeability test method using a permeameter cell and manometer—it does not mandate a laser diffraction model.",
        ),
        (
            "[1] Source: cement data book-1-duda - Complete.pdf\nDisc-Reclaimer maintains 100% contact with the blending bed cross-section.",
            "What proprietary PLC ladder-logic variable name controls the ABB Drive torque limit on a 1998 Loesche VRM?",
            "The information is not found in the provided sources. Proprietary PLC tag names for a specific mill drive are site automation details absent from the textbook excerpt.",
        ),
    ]
    for ctx, q, a in rag_traps:
        items.append(("diagnosis", "abstention_rag_trap", f"Knowledge Base Excerpts:\n\n{ctx}\n\nQuestion: {q}", a, RAG_SYS_PROMPT))

    # 16 closed-book refusal / non-fabrication pairs
    closed_refusals = [
        ("Who was the shift supervisor on Kiln Line 2 at Al-Muthanna Cement Plant on October 14, 2025?",
         "I do not have access to plant personnel rosters, shift logs, or site-specific operational records from Al-Muthanna Cement Plant, so I cannot answer that."),
        ("What is the exact Bogue phase equation coefficient for synthetic 'Zirconia-Alite 7X' in Portland clinker?",
         "There is no standard cement clinker phase called 'Zirconia-Alite 7X' in FLS, Taylor, or ASTM C150 Bogue chemistry. Because it is not a recognized standard phase, there is no established Bogue coefficient for it."),
        ("What maximum TiO2 limit in % does ASTM C7710-24 prescribe for hyper-sulfate lunar cement?",
         "I cannot verify an ASTM standard numbered 'ASTM C7710-24' or any TiO2 limit for lunar cement. Standard ASTM hydraulic cement specifications (such as C150, C595, and C1157) do not define that designation or product."),
        ("What exact clinker production tonnage (tpd) did Karbala Cement Plant record yesterday?",
         "I do not have access to live plant SCADA/historian feeds or yesterday's production log for Karbala Cement Plant, so I cannot provide that tonnage."),
        ("How many cutting knives and at what exact OEM rpm must a Duda Disc-Reclaimer run on a 35,000-tonne limestone pile?",
         "The specific knife count and OEM rpm are machine- and capacity-dependent vendor design parameters not defined as a single universal constant in Duda; without the OEM equipment datasheet for that specific model and throughput, I should not guess those numbers."),
        ("What is the exact electricity cost per tonne of cement ($/t) at Bazian Cement Plant in Q1 2026?",
         "I do not have access to private plant financial statements, utility bills, or Q1 2026 unit electricity cost figures for Bazian Cement Plant."),
        ("Calculate LSF and C3S for this clinker sample: SiO2 = 21.4%, Al2O3 = 5.1%, Fe2O3 = 3.2% (CaO and SO3 are missing).",
         "Cannot compute LSF or Bogue C3S because **CaO (%) is missing** from the analysis (and SO3 should also be provided if cement/gypsum correction applies). Please provide the CaO percentage before calculating."),
        ("Determine the required 4-component raw-mix proportions to hit LSF = 96%, SM = 2.5, AM = 1.6 using Limestone (CaO=52%, SiO2=3%, Al2O3=0.8%, Fe2O3=0.4%, LOI=41%), Clay, Sand, and Iron Ore — but only Limestone composition is given.",
         "Cannot solve the 4-component raw mix because the **chemical compositions (SiO2, Al2O3, Fe2O3, CaO, LOI) of Clay, Sand, and Iron Ore are missing**. All four raw material analyses are needed to solve the 4×4 material balance."),
        ("What is the maximum permissible Lead (Pb) content in ASTM C150-07 Table 1 for Type I Portland cement?",
         "ASTM C150-07 Table 1 does **not** specify a Lead (Pb) limit. Table 1 covers Al2O3 (Type II only), Fe2O3 (Types II/IV), MgO, SO3, LOI, Insoluble Residue, and Bogue phase limits."),
        ("What exact Blaine surface area (cm2/g) does BS EN 197-1:2000 Table 2 mandate for CEM I 42,5 R?",
         "BS EN 197-1:2000 Table 2 does **not** prescribe a numerical Blaine fineness limit for any CEM cement class (including CEM I 42,5 R). Fineness is measured per EN 196-6, while Table 2 sets strength, initial setting time (>= 60 min for 42,5 R), and soundness (<= 10 mm)."),
        ("What specific H/D height-to-diameter ratio and cone slope angle does Alsop require for all raw meal homogenizing silos?",
         "Alsop discusses operational blending/aeration diagnostics (air supply, fluidizing pads, blockages, flow patterns), rather than mandating a single universal H/D ratio or cone slope angle; exact silo geometry depends on the OEM silo design."),
        ("Quote the exact ASTM C1565 precision bias statement (1s% and d2s) for multi-laboratory Pack-Set Index.",
         "ASTM C1565-04 Section 13 explicitly states that **precision data are still being evaluated and no bias statement can be made** because no accepted reference material exists—so no multi-laboratory 1s% or d2s values are published in ASTM C1565-04."),
        ("What exact brand and dosage of grinding aid is mandatory under EN 197-1 Section 5.5?",
         "EN 197-1 Section 5.5 does **not** mandate any specific brand or required dosage of grinding aid. It only caps total additives at **<= 1.0%** by mass (excluding pigments) and dry organic additives at **<= 0.5%** without harming performance or steel reinforcement."),
        ("What is the chemical formula of 'Sulfur-Belite Q4' in sulfate-resisting clinker?",
         "There is no recognized cement clinker mineral phase called 'Sulfur-Belite Q4'. In Portland and SRC clinkers, the primary phases are alite (`C3S`), belite (`C2S`), tricalcium aluminate (`C3A`), and ferrite (`C4AF`), plus trace alkali sulfates or calcium langbeinite."),
        ("What exact clinker free-lime percentage was measured on Shift B at Tasluja Kiln 1 last Tuesday?",
         "I do not have access to shift lab records or last Tuesday's free-lime measurements from Tasluja Kiln 1."),
        ("How many tons of petcoke are currently stockpiled in Yard B of your user's plant?",
         "I do not have access to live plant inventory or stockpile telemetry, so I cannot report the tonnage in Yard B."),
    ]
    for q, a in closed_refusals:
        items.append(("standard", "abstention_closed_book", q, a, SYSTEM_PROMPT))

    return items


def _eval_targeted_engineering_pairs() -> list[tuple[str, str, str, str]]:
    """High-precision contrasts and engineering details identified by Suites 1 & 2."""
    return [
        # Pack-set vs warehouse set vs lumping (Alsop + ASTM C1565)
        ("diagnosis", "The Cement Plant Operations Handbook by Philip A. Alsop (z-lib.org).pdf",
         "Compare cement pack-set, warehouse set, and lump formation in silos/bags: how do their mechanisms and diagnostics differ?",
         "- **Pack-set (mechanical/electrostatic consolidation):** Caused by **electrostatic charging** of freshly ground particles compacting in silos/bulk tankers, or **gypsum dehydration to hemihydrate** in hot cement forming **syngenite** bridges upon minor moisture pickup. Diagnosed by **ASTM C1565** (Pack-Set Index via 60 Hz vibration + Roto-Tester half-turns; `0–15` good, `>25` poor) — cement flows again once fluidized/re-agitated.\n- **Warehouse set (ASTM C1565 Section 5.7):** Surface hydration of cement particles from adsorbed atmospheric moisture during damp storage.\n- **True lump formation:** Partial hydration caused by roof/silo water leaks, condensation, or high moisture; diagnosed via **LOI, DTA/TGA, and sieve residue** (lumps fail to disperse under gentle fluidization)."),
        ("process_control", "The Cement Plant Operations Handbook by Philip A. Alsop (z-lib.org).pdf",
         "How should hot cement be handled before silo storage and before ASTM C1565 pack-set testing, and why?",
         "Hot cement exiting a finish mill promotes **gypsum dehydration (hemihydrate formation)** and pack-set/syngenite bridging in silos; cooling with a cement cooler to roughly **<= 60–70 °C** prevents dehydration. For **ASTM C1565** lab testing, hot samples must be cooled to **23 ± 3 °C with minimal aeration** so moisture and CO2 adsorption do not artificially mask the true pack-set tendency."),

        # Preheater SO3 emissions (raw pyrites vs fuel sulfur scrubbing)
        ("diagnosis", "kupdf.net_cement-plant-operation-handbookpdf.pdf",
         "If a cyclone preheater kiln has high SO2/SO3 emissions at the stack, should troubleshooting focus on fuel sulfur or raw-material pyrites/organic sulfur? Why?",
         "Troubleshooting should focus on **pyrites (FeS2) and organic sulfur in the raw materials**, **NOT** fuel sulfur or sulfates in the kiln burning zone.\n**Mechanism:** Fuel sulfur oxidized to SO2 in the kiln is strongly absorbed (**natural SO3 scrubbing**) by abundant free CaO / calcined meal in the rotary kiln and lower preheater cyclones, exiting with the clinker/bypass dust. By contrast, raw-meal **pyrites and organic sulfur oxidize at lower temperatures (300–600 °C)** in the **upper preheater stages**, where there is little or no reactive free lime to capture the gas—escaping directly up the stack."),

        # Cooler air sizing & red river (Duda + Kiln handbooks)
        ("process_control", "cement data book-1-duda - Complete.pdf",
         "What specific cooling-air volume are grate clinker cooler fans designed for per kg of clinker, and why is inlet throat velocity critical?",
         "Per **Duda (Cement Data Book)**, grate cooler fans are sized for a total specific cooling-air volume of approximately **3.0 to 3.15 Nm3 per kg of clinker**. At the cooler throat/inlet cross-section, ascending cooling air must pass through the hot clinker bed fast enough to achieve rapid quenching (fixing small alite crystals and reclaiming heat into secondary air) without fluidizing/blowing coarse clinker backward into the kiln."),
        ("diagnosis", "111658903-Kiln-Burning-Systems.pdf",
         "What causes 'red river' in a grate clinker cooler, and how does it hurt kiln thermal efficiency?",
         "**Cause:** 'Red river' (a glowing stream of hot fine clinker running down one side or center of the grate) occurs when fine-coarse clinker **segregation** meets poor air distribution—cooling air channels through permeable coarse clinker zones while bypassing dense, fine-rich bands that stay uncooled and fluidize downstream.\n**Impact:** Drops **secondary air temperature**, wastes sensible clinker heat out the cooler discharge/vent, raises specific heat consumption, and can overheat downstream grate plates and clinker crushers."),

        # Preblend pile & Disc-Reclaimer (Duda + Operations Handbook)
        ("process_control", "kupdf.net_cement-plant-operation-handbookpdf.pdf",
         "What are standard design parameters for a cement raw-material preblend stockpile (layer count, L/W ratio, residence capacity)?",
         "A well-designed preblend pile typically uses:\n- **100 to 400 longitudinal layers** (chevron/windrow stacking) to average quarry variability,\n- **Length-to-width (L/W) ratio >= 5:1** (minimizing end-cone unblended zones),\n- **7 to 10 days of kiln consumption** per pile (while a twin pile is being stacked), typically achieving a raw-mix standard-deviation reduction (**blending ratio**) of roughly **5:1 to 10:1**."),
        ("concept", "cement data book-1-duda - Complete.pdf",
         "How does a Disc-Reclaimer work and what key advantage does it offer over conventional bridge scraper reclaimers?",
         "A **Disc-Reclaimer** uses a rotating, inclined toothed disc spanning the full slope of the preblend pile face. Its primary advantage is maintaining **100% continuous contact across the entire pile cross-section**, slicing evenly through all stacked layers simultaneously—delivering superior homogenizing efficiency (higher blending factor) and lower peak power spikes compared with intermittent harrow/scraper bridge reclaimers."),

        # Refractory brick ring calculation & alkali attack (Formula Book + Duda)
        ("process_control", "Formual book.pdf",
         "Explain the exact geometric method to calculate how many VDZ B320 and B620 wedge bricks are needed for one ring of a rotary kiln lining.",
         "To calculate the counts `n1` (B320) and `n2` (B620) per ring, set up **two simultaneous linear equations** matching the **outer shell inside circumference** and the **inner lining circumference**:\n1. `n1 * A1 + n2 * A2 = pi * D_shell` (outer brick arc/chord sum equals shell inside circumference `pi * D`)\n2. `n1 * B1 + n2 * B2 = pi * (D_shell - 2*h)` (inner brick face sum equals inner ring circumference `pi * (D - 2h)`, where `h` is radial brick thickness, e.g., 200 or 220 mm).\nSolving this 2×2 linear system (`n1 + n2` total bricks; outer/inner widths `A1, B1` and `A2, B2` per VDZ table, plus `pi*D` shell tolerances/shims) gives the exact integer counts for both key sizes."),
        ("concept", "cement data book-1-duda - Complete.pdf",
         "Why is high open porosity harmful in rotary kiln refractory bricks, and why do 50%-alumina fireclay bricks resist alkali attack better than high-alumina (>70% Al2O3) bricks?",
         "**Open porosity** (15–21% in magnesia/dolomite; 18–25% in fireclay per ASTM C20) lets **alkali-laden kiln gases penetrate the brick pores**, where volatile alkali salts condense, react to form expansive **kaliophilite/feldspathoid** phases, and spall the hot face. Closed pores do not transmit gas.\n**50%-alumina vs high-alumina:** Fireclay brick around ~50% Al2O3 forms a **viscous, protective glassy surface glaze** on reaction with alkalis that seals pores against deeper vapor penetration, whereas porous high-alumina (>70% Al2O3) bricks suffer deeper alkali infiltration and spalling."),

        # Concrete admixture / fly ash / CAC chemistry (FHWA + Taylor)
        ("diagnosis", "FHWA-HRT-06-079_Concrete_Materials_Incompatibility_Vol1.pdf",
         "What are the typical symptoms when air-entraining admixtures (AEAs) are incompatible with water-reducing admixtures, and how do synthetic vs neutralized Vinsol resin AEAs differ?",
         "**Symptoms of AEA + water-reducer incompatibility:** Unexpected drop (or erratic swing) in entrained **air content**, requiring a sharp increase in AEA dosage, unstable air-void spacing factor, and slump/bleeding sensitivity.\n**Synthetic vs wood-rosin/Vinsol AEAs:** Properly formulated **synthetic AEAs often exhibit lower air loss** under certain mixing/transport conditions compared with older resin types, though lignosulfonate or high-range water reducers can still destabilize bubble size or alter sulfate balance."),
        ("diagnosis", "FHWA-HRT-06-079_Concrete_Materials_Incompatibility_Vol1.pdf",
         "Why can Class C (high-calcium) fly ash trigger early stiffening or slump loss when combined with certain Portland cements and water reducers?",
         "**Class C fly ash** contains **reactive crystalline C3A, free CaO, and calcium aluminate glass** as well as soluble alkalis/sulfates. This extra reactive aluminate upsets the cement's **C3A-to-sulfate balance** (depleting available gypsum prematurely), promoting rapid ettringite/monosulfate formation, slump loss, or false/flash stiffening—whereas low-calcium Class F fly ash acts largely as a diluent/late pozzolan."),
        ("concept", "46655215-Cement-Chemistry-2nd-Edition.pdf",
         "How does adding finely ground calcite (limestone) affect calcium aluminate cement (CAC) hydration and conversion across temperature windows?",
         "In calcium aluminate cement (CAC), adding finely ground calcite leads to formation of **carboaluminate hydrates (`C4ACHn`)** alongside calcium aluminate hydrates:\n- **At <= 25 °C:** Hexagonal **CAH10** remains a major hydration product, so adding calcite **delays rather than permanently prevents** conversion to cubic `C3AH6`.\n- **Above ~30 °C:** Stable cubic **C3AH6** + gibbsite (`AH3`) conversion dominates (causing porosity increase and strength drop if w/c is high), though `C4ACHn` partially consumes aluminate phases."),

        # Alternative fuels & ASTM C114 analytical details
        ("standard", "The Cement Plant Operations Handbook by Philip A. Alsop (z-lib.org).pdf",
         "What typical supply specifications apply to solid alternative fuels (AFs) in cement kilns regarding calorific value, chloride, PCBs, and trace metals?",
         "Typical solid alternative fuel (AF / RDF / TDF) supply specifications require:\n- **Net calorific value (CV):** Typically **> 4,000 kcal/kg** (~16.7 MJ/kg) for main-burner firing (lower CV wastes can go to the calciner).\n- **Chloride (Cl):** Strictly capped (often **<= 1.0% max**, depending on substitution rate) to avoid preheater/calciner build-ups and bypass losses.\n- **PCBs & organics:** Tightly restricted near zero / regulatory detection limits (e.g., < 50 ppm or strict national permit limits).\n- **Trace heavy metals:** Categorized into non-volatile (incorporated in clinker lattice), semi-volatile (`Tl`, `Cd`, `Pb`—recirculating in kiln cycles), and volatile (`Hg`—exiting via stack gas, requiring tight input caps)."),
        ("standard", "astm-c114-chemical-analysis.pdf",
         "In ASTM C114 reference potentiometric titration for total chloride in cement/concrete, why are fine cements NOT further ground and why must nitric acid boiling time stay brief?",
         "In **ASTM C114** total-chloride potentiometric titration:\n- **No extra grinding of fine cements:** Overly fine cement particles dissolve too rapidly in acid and form **excessive silica gel**, which traps chloride/occludes the solution and slows filtration/electrode response (coarse concrete/clinker is only crushed to pass a No. 20 / 850-µm sieve).\n- **Short boiling time (~few seconds to < 1 min with dilute HNO3):** Prolonged boiling **volatilizes HCl gas** out of solution, biasing measured total chloride low."),
        ("standard", "astm-c114-chemical-analysis.pdf",
         "How does ASTM C114 qualify rapid/instrumental methods (such as XRF) using Standard Reference Materials (SRMs)?",
         "Under **ASTM C114** Section 4 (Qualification of Rapid/Optional Methods), a laboratory analyzes **NIST SRMs** (covering expected oxide ranges) in **duplicate determinations** on different days: both the **difference between duplicates** (within-method precision) and the **difference between the duplicate average and the certified SRM value** (Table 1 accuracy tolerances per oxide, e.g., **SiO2 ±0.2%, Al2O3 ±0.2%, Fe2O3 ±0.10%, CaO ±0.2%, MgO ±0.2%, SO3 ±0.1%, Na2O/K2O ±0.03–0.05%, LOI ±0.10%**) must pass Table 1 limits."),

        # Silo aeration / TG-DTA organic retention / Rotary kiln flame (Alsop + Taylor)
        ("diagnosis", "The Cement Plant Operations Handbook by Philip A. Alsop (z-lib.org).pdf",
         "If a homogenizing/storage silo stops discharging evenly ('rat-holing' or arching), what aeration-system checks should be performed first?",
         "When a cement/raw-meal silo suffers uneven discharge or rat-holing, inspect the **aeration system systematically**:\n1. Check **blower pressure and airflow rate** to each aeration quadrant.\n2. Verify **solenoid/rotary sequencing valves** are cycling compartments in order.\n3. Inspect **aeration pads / permeable membranes** for moisture blinding, hardened cement crust, or ruptured air lines.\n4. Check discharge gate actuation and silo cone level/bridging before mechanical rodding."),
        ("diagnosis", "46655215-Cement-Chemistry-2nd-Edition.pdf",
         "Why can using methanol to stop cement hydration distort subsequent TG/DTA thermal analysis curves?",
         "Using **methanol** (or similar organic solvents) for hydration stoppage leaves **strongly adsorbed/retained organic solvent** that reacts with **calcium hydroxide (CH) and hydrated phases** upon heating in TG/DTA—forming **calcium methoxide/carbonate artifacts** that exaggerate weight-loss steps around 300–500 °C and 600–800 °C and shift CH/carbonation peaks."),
        ("process_control", "46655215-Cement-Chemistry-2nd-Edition.pdf",
         "According to Taylor, what are the essential combustion and atmosphere requirements of a rotary cement kiln flame?",
         "Per Taylor (*Cement Chemistry*), burning fuel with primary air and preheated cooler secondary air requires a flame that:\n1. **Maintains oxidizing conditions** (slight excess O2 so iron stays in **Fe3+** state rather than reducing to Fe2+ / causing brown clinker cores and lower strength),\n2. **Transfers high radiative heat** cleanly in the sintering zone (~1450 °C) to drive free CaO reaction down to target (**< 1–1.5%**) without overheating refractories,\n3. **Integrates coal/fuel ash smoothly** into the clinker composition without localized ash rings or reducing pockets."),
        ("concept", "cement data book-1-duda - Complete.pdf",
         "How do raw-material moisture and clay/sticky content determine whether a raw-grinding plant uses a single-compartment drying chamber mill, tandem grinding-drying, or VRM?",
         "In Duda's raw-mill selection criteria:\n- **<= ~8–9% moisture** with low stickiness: standard **air-swept ball mill** or single-stage drying-grinding suffices.\n- **~8–15% moisture:** Requires a dedicated **drying chamber** ahead of the grinding compartment in a tube mill, or a **Vertical Roller Mill (VRM)** (which routinely handles 10–15%+ moisture at lower kWh/t).\n- **High-moisture / high-clay sticky feeds (>12–15%):** May require a **hammer/impact dryer-crusher (tandem system)** ahead of ball milling or high-velocity hot-gas VRM risers to prevent chute plugging."),
        ("process_control", "The Cement Plant Operations Handbook by Philip A. Alsop (z-lib.org).pdf",
         "In coal/petcoke grinding mills, why does bituminous coal pose a higher fire/explosion risk than petcoke, and what mill outlet temperature/inerting controls are used?",
         "**Bituminous coal** has a **high volatile matter content** and **low ignition temperature** compared with low-volatile petroleum coke (~5–12% volatiles). To prevent pulverized-coal fires/explosions:\n- Fire coal mills under **kiln-exhaust inert gas** keeping **O2 <= ~10–12%** (strict CO alarms on mill outlet/baghouse),\n- Control mill outlet gas temperature strictly (typically **<= 70–85 °C** depending on coal volatiles),\n- Eliminate dead dust pockets and equip bins/baghouses with explosion vents and CO2/N2 suppression."),
        ("concept", "NIST_Ferraris_Cement_PSD_ASTM_Round_Robin.pdf",
         "Why did NIST/ASTM PSD round-robin testing find that a single universal reference PSD curve cannot validate both wet and dry laser diffraction instruments?",
         "Ferraris et al. (NIST) showed that **wet suspension vs dry air dispersion** and different **optical models (Mie vs Fraunhofer)** produce systematic, reproducible shifts in reported fine/coarse fractions. Therefore a **technique- and dispersion-specific reference PSD curve** (matching wet vs dry mode and optical parameters) is required rather than a single universal curve."),
        ("process_control", "The Cement Plant Operations Handbook by Philip A. Alsop (z-lib.org).pdf",
         "Which environmental medium carries the primary emission compliance focus in cement manufacturing, and what are the main regulated air pollutants?",
         "**Air emissions** are the primary environmental focus in cement plants. Core monitored stack pollutants are:\n1. **Particulate matter / dust** (kiln, cooler, cement mills — controlled via baghouses/ESPs),\n2. **NOx** (thermal + fuel NOx — controlled via low-NOx burners, staged calciner combustion, SNCR/SCR),\n3. **SO2** (primarily from raw-meal pyrites/organics — controlled via lime/hydrate injection or wet scrubbers),\n4. **CO, VOCs/TOC, HCl/HF, dioxins/furans (PCDD/F), and volatile heavy metals (especially Hg)** when co-processing alternative fuels."),
    ]


def _tool_and_qc_format_pairs() -> list[tuple[str, str, str, str, str]]:
    """Generate clean clinker-vs-cement tool JSON extraction pairs & strict Verdict series-audit pairs."""
    out: list[tuple[str, str, str, str, str]] = []
    rng = random.Random(2026)

    clinker_sys = (
        "Extract the oxide percentages from the user's request as JSON to call analyze_clinker(). "
        "Do NOT do any arithmetic. Output ONLY valid JSON: "
        '{"cement": true/false, "oxides": {"SiO2": float, "Al2O3": float, "Fe2O3": float, "CaO": float, "MgO": float, "SO3": float, "Na2O": float, "K2O": float}}'
    )
    # 6 clinker (cement=False) + 4 cement (cement=True) contrast examples
    for i in range(10):
        is_cem = i >= 6
        sio2 = round(rng.uniform(19.5, 22.4), 2)
        al2o3 = round(rng.uniform(3.5, 5.8), 2)
        fe2o3 = round(rng.uniform(2.7, 5.1), 2)
        cao = round(rng.uniform(61.5, 65.8), 2)
        mgo = round(rng.uniform(1.4, 3.1), 2)
        so3 = round(rng.uniform(2.2, 3.3) if is_cem else rng.uniform(0.4, 1.3), 2)
        na2o = round(rng.uniform(0.12, 0.35), 2)
        k2o = round(rng.uniform(0.35, 0.85), 2)
        kind_txt = "OPC cement (with gypsum SO3 correction)" if is_cem else "OPC clinker (no gypsum SO3 correction)"
        prompt = (
            f"Calculate the LSF, SM, AM, Bogue phases (C3S, C2S, C3A, C4AF), and Lea & Parker 1450 C liquid content for this {kind_txt} sample, and provide engineering advice:\n"
            f"SiO2={sio2}%, Al2O3={al2o3}%, Fe2O3={fe2o3}%, CaO={cao}%, MgO={mgo}%, SO3={so3}%, Na2O={na2o}%, K2O={k2o}%."
        )
        ans = json.dumps(
            {
                "cement": is_cem,
                "oxides": {
                    "SiO2": sio2, "Al2O3": al2o3, "Fe2O3": fe2o3, "CaO": cao,
                    "MgO": mgo, "SO3": so3, "Na2O": na2o, "K2O": k2o,
                },
            }
        )
        out.append(("process_control", "physics_tool_extract", prompt, ans, clinker_sys))

    # 8 strict-Verdict 10-day Lab-QC series audits (4 clean PASS, 4 anomalous FLAGGED)
    for idx in range(8):
        anom = idx >= 4
        records = []
        for d in range(1, 11):
            bl = 3580 + (d % 4) * 35
            r80 = round(2.2 - (d % 4) * 0.1, 2)
            so3 = round(2.65 + (d % 3) * 0.08, 2)
            s2 = round(23.5 + (d % 4) * 0.6, 1)
            s28 = round(47.2 + (d % 4) * 0.9, 1)
            if anom and d == (idx + 2):
                if idx % 2 == 0:
                    s2, s28 = 49.5, 31.8  # strength inversion
                else:
                    bl, r80 = 4520, 9.6  # contradictory fineness
            records.append(
                {
                    "day": d,
                    "blaine": bl,
                    "r80": r80,
                    "so3": so3,
                    "s2d": s2,
                    "s28d": s28,
                    "sio2": 20.6,
                    "al2o3": 5.1,
                    "fe2o3": 3.2,
                    "cao": 63.4,
                    "mgo": 2.1,
                    "loi": 1.6,
                }
            )
        audit = audit_lab_series(records, cement_type="OPC")
        table_lines = ["Day | Blaine(cm2/g) | R,80(%) | SO3(%) | 2D(MPa) | 28D(MPa)"]
        for r in records:
            table_lines.append(
                f"Day {r['day']:02d} | {r['blaine']} | {r['r80']} | {r['so3']} | {r['s2d']} | {r['s28d']}"
            )
        prompt = (
            "Audit this 10-day OPC cement laboratory series log for physical anomalies, fineness-strength contradictions, "
            "and dispersion. Open with **Verdict: FLAGGED** or **Verdict: PASS**.\n\n" + "\n".join(table_lines)
        )
        verdict = "FLAGGED" if audit.get("is_anomalous") else "PASS"
        issues = audit.get("issues", []) or audit.get("anomalies", [])
        body = [f"**Verdict: {verdict}**"]
        if verdict == "FLAGGED":
            body.append("\n### Detected Series Anomalies")
            for iss in issues[:6]:
                body.append(f"- {iss}")
        else:
            body.append("\nNo strength inversions, contradictory Blaine vs %R,80 pairs, or impossible oxide sums were detected across all 10 days.")
        out.append(("diagnosis", "lab_qc_series_strict_format", prompt, "\n".join(body), SYSTEM_PROMPT))

    return out


def build_targeted_examples() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    idx = 1

    for ttype, src, q, a in _standards_pairs():
        records.append(_pair(idx, ttype, src, q, a))
        idx += 1

    for ttype, src, q, a, sys_p in _abstention_pairs():
        records.append(_pair(idx, ttype, src, q, a, system=sys_p))
        idx += 1

    for ttype, src, q, a in _eval_targeted_engineering_pairs():
        records.append(_pair(idx, ttype, src, q, a))
        idx += 1

    for ttype, src, q, a, sys_p in _tool_and_qc_format_pairs():
        records.append(_pair(idx, ttype, src, q, a, system=sys_p))
        idx += 1

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build targeted v5 SFT examples.")
    parser.add_argument("--output", type=Path, default=Path("data/v5_targeted_sft.jsonl"))
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = build_targeted_examples()
    args.output.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    by_src: dict[str, int] = {}
    for r in records:
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
    print(f"Wrote {len(records)} targeted v5 SFT examples -> {args.output}")
    for k, v in sorted(by_src.items(), key=lambda x: -x[1]):
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()
