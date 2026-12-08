"""Unit tests for the automated cement router (physics + BM25 RAG + Ollama routing)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ask_rag import BM25Index
from cement_router import extract_lab_fields, route_query, run_physics_for_query


def test_extract_lab_fields_parses_oxides_and_fineness():
    q = (
        "Audit this OPC lab record: CaO=63.6%, SiO2=20.4%, Al2O3=5.0%, Fe2O3=3.3%, "
        "MgO=2.2%, SO3=2.6%, LOI=1.5%, Blaine=3920 cm2/g, %R,80=1.4%, 2D=23.9 MPa, 28D=44.8 MPa."
    )
    fields = extract_lab_fields(q)
    assert fields["CaO"] == 63.6
    assert fields["SiO2"] == 20.4
    assert fields["Al2O3"] == 5.0
    assert fields["Fe2O3"] == 3.3
    assert fields["MgO"] == 2.2
    assert fields["SO3"] == 2.6
    assert fields["LOI"] == 1.5
    assert fields["Blaine"] == 3920.0
    assert fields["R80"] == 1.4
    assert fields["Strength_2D"] == 23.9
    assert fields["Strength_28D"] == 44.8


def test_run_physics_selects_analyze_clinker_and_audit_lab_sample():
    clinker_q = (
        "Calculate LSF, SM, AM, Bogue phases for SRC clinker: "
        "CaO=63.8%, SiO2=21.2%, Al2O3=3.7%, Fe2O3=4.8%, MgO=2.1%, SO3=0.9%."
    )
    res_calc = run_physics_for_query(clinker_q)
    assert res_calc is not None
    assert res_calc["tool"] == "analyze_clinker"
    assert res_calc["result"]["moduli"]["LSF"] == 95.44
    assert res_calc["result"]["phases"]["C3S"] == 66.89

    audit_q = (
        "Audit this cement lab record: CaO=63.6%, SiO2=20.4%, Al2O3=5.0%, Fe2O3=3.3%, "
        "MgO=2.2%, SO3=2.6%, LOI=1.5%, Blaine=3920 cm2/g, %R,80=1.4%, 2D=23.9 MPa, 28D=44.8 MPa."
    )
    res_audit = run_physics_for_query(audit_q)
    assert res_audit is not None
    assert res_audit["tool"] == "audit_lab_sample"
    assert res_audit["result"]["computed_chemistry"]["phases_valid"] is True


def test_route_query_injects_physics_and_rag_into_ollama_prompt():
    docs = [
        {
            "source": "ASTM_C150_07_Portland_Cement.txt",
            "kind": "book_chunk",
            "search_text": "ASTM C150 Type II maximum C3A 8% Type V maximum C3A 5%",
            "snippet": "Type II moderate sulfate resistance max C3A = 8%; Type V max C3A = 5%.",
        }
    ]
    index = BM25Index(docs)

    captured: dict[str, object] = {}

    def fake_ollama(messages, **kwargs):
        captured["messages"] = messages
        return "Verified answer [1]."

    with patch("cement_router._ollama_chat", side_effect=fake_ollama):
        out = route_query(
            index,
            "Audit clinker CaO=63.8%, SiO2=21.2%, Al2O3=3.7%, Fe2O3=4.8% and check ASTM C150 C3A.",
            top_k=1,
        )

    assert out["answer"] == "Verified answer [1]."
    assert out["physics"]["tool"] == "audit_lab_sample"
    user_prompt = captured["messages"][1]["content"]
    assert "VERIFIED PHYSICS TOOL OUTPUT" in user_prompt
    assert "66.89" in user_prompt
    assert "ASTM_C150_07_Portland_Cement.txt" in user_prompt


def test_standards_lookup_and_synthetic_rag_filtering():
    from cement_router import lookup_standards_for_query

    astm = lookup_standards_for_query("What is ASTM C150 Type V C3A max?")
    assert astm is not None
    assert astm["ASTM C150"]["types"]["Type II"]["C3A_max_pct"] == 8.0
    assert astm["ASTM C150"]["types"]["Type V"]["C3A_max_pct"] == 5.0

    en = lookup_standards_for_query("According to BS EN 197-1, what are CEM I and CEM II/A limits?")
    assert en is not None
    assert "95-100%" in en["BS EN 197-1"]["clinker_limits_pct"]["CEM I"]
    assert "80-94%" in en["BS EN 197-1"]["clinker_limits_pct"]["CEM II/A"]
    assert "65-79%" in en["BS EN 197-1"]["clinker_limits_pct"]["CEM II/B"]

    docs = [
        {
            "source": "physics_tool_extract",
            "kind": "kb_qa",
            "search_text": "BS EN 197-1 CEM I CEM II clinker percentage",
            "snippet": "Synthetic tool extract",
        },
        {
            "source": "BS_EN_197_1_2000_A1_2004_Common_Cements.txt",
            "kind": "book_chunk",
            "search_text": "BS EN 197-1 CEM I 95-100% CEM II/A 80-94% CEM II/B 65-79%",
            "snippet": "CEM I = 95-100% K; CEM II/A = 80-94% K; CEM II/B = 65-79% K.",
        },
    ]
    index = BM25Index(docs)
    captured: dict[str, object] = {}

    def fake_ollama(messages, **kwargs):
        captured["messages"] = messages
        return "CEM I: 95-100%, CEM II/A: 80-94%, CEM II/B: 65-79%."

    with patch("cement_router._ollama_chat", side_effect=fake_ollama):
        out = route_query(index, "According to BS EN 197-1, what are CEM I, CEM II/A, and CEM II/B limits?", top_k=1)

    assert out["standards"] is not None
    assert out["sources"][0]["source"] == "BS_EN_197_1_2000_A1_2004_Common_Cements.txt"
    user_prompt = captured["messages"][1]["content"]
    assert "VERIFIED STANDARDS TABLE" in user_prompt
    assert "95-100%" in user_prompt


def test_eval_code_checks_pass_and_fail():
    from eval_code_checks import (
        check_astm_c150_c3a,
        check_bogue_c3a_and_c2s_formula,
        check_en_197_1_clinker,
        check_free_lime_direction,
        check_no_negative_bogue_on_valid,
    )

    assert check_astm_c150_c3a("Type II max C3A is 8% and Type V max C3A is 5%.")["pass"] is True
    assert check_astm_c150_c3a("Both Type II and Type V allow 7.0% C3A.")["pass"] is False

    assert check_en_197_1_clinker("CEM I: 95-100%, CEM II/A: 80-94%, CEM II/B: 65-79%.")["pass"] is True
    assert check_en_197_1_clinker("CEM I: `95.0–100%`, CEM II/A: `80.0–94.0%`, CEM II/B: `65.0–79.0%`.")["pass"] is True
    assert check_en_197_1_clinker("CEM I: >= 5.0%, CEM II/A: 80-94%, CEM II/B: 20-34%.")["pass"] is False

    valid_phys = {"result": {"computed_chemistry": {"phases_valid": True}}}
    assert check_no_negative_bogue_on_valid("Verdict: PASS. C3S is 65.6%.", valid_phys)["pass"] is True
    assert check_no_negative_bogue_on_valid("Negative Bogue phases: C3S = -10.62%.", valid_phys)["pass"] is False

    assert check_free_lime_direction("Low BZ temp caused under-burning; raise fuel and BZ temp.")["pass"] is True
    assert check_free_lime_direction("Lower BZ temp indicates over-burned condition; reduce fuel.")["pass"] is False

    assert check_bogue_c3a_and_c2s_formula("C2S = 2.867*21 - 0.7544*67.14 = 9.56%\nC3A = 2.650*5 - 1.692*3 = 8.17%")["pass"] is True
    assert check_bogue_c3a_and_c2s_formula("C3A = 1.692*5 - 1.379*3 = 4.32%")["pass"] is False
    assert check_bogue_c3a_and_c2s_formula("C2S = 2.867*21 = 60.21%")["pass"] is False


def test_inline_excerpts_bypass_bm25_injection(monkeypatch):
    import cement_router
    from ask_rag import BM25Index

    idx = BM25Index([{"source": "duda.pdf", "kind": "handbook", "search_text": "Gypsum dehydrates at 105 C.", "snippet": "Gypsum dehydrates at 105 C."}])
    captured: dict = {}

    def fake_chat(messages, **kwargs):
        captured["messages"] = messages
        return "Supported by [1]."

    monkeypatch.setattr(cement_router, "_ollama_chat", fake_chat)
    prompt = "EXCERPTS:\n[1] False set is reversible.\n[2] Flash set evolves heat.\n\nQUESTION: What is false set?"
    res = cement_router.route_query(idx, prompt, model="cement-expert:v6")
    assert res["sources"] == []
    assert "REFERENCE EXCERPTS FROM KNOWLEDGE BASE" not in captured["messages"][1]["content"]
    assert "ONLY using the numbered excerpts" in captured["messages"][0]["content"]
