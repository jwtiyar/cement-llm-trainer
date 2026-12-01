"""Unit tests for the local Book-RAG BM25 retriever."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from ask_rag import load_kb_index  # noqa: E402


def test_bm25_retrieves_relevant_cement_chunks(tmp_path: Path):
    cpt = tmp_path / "cpt.jsonl"
    kb = tmp_path / "kb.jsonl"

    cpt.write_text(
        "\n".join([
            json.dumps({
                "source": "setting time - vicat needle ASTM C 191.pdf",
                "text": "Flash set is rapid irreversible stiffening due to insufficient gypsum and C3A hydration. False set is due to dehydrated gypsum (hemihydrate) and can be remixed.",
            }),
            json.dumps({
                "source": "KilnOperation.pdf",
                "text": "Sulfur rings form in rotary kilns from volatile sulfur-alkali cycles condensing in the transition zone.",
            }),
        ]) + "\n",
        encoding="utf-8",
    )
    kb.write_text("", encoding="utf-8")

    idx = load_kb_index(cpt, kb)
    hits = idx.search("what is the difference between false set and flash set?", top_k=2)
    assert len(hits) >= 1
    assert hits[0]["source"] == "setting time - vicat needle ASTM C 191.pdf"
