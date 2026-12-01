"""Unit tests for KB corpus extraction, cleaning, exclusions, and PPTX/OCR handling."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from pypdf import PdfWriter

from cement_llm_trainer.corpus import build_cpt_corpus, clean_extracted_text, segment_text


def _make_blank_pdf(path: Path) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with path.open("wb") as f:
        writer.write(f)


def _make_minimal_pptx(path: Path, slides: list[str]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for idx, text in enumerate(slides, 1):
            xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<p:cSld><p:spTree><p:sp><p:txBody>"
                f"<a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
                "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", xml)


def test_clean_and_segment_text():
    raw = (
        "Skip to main content\nNavigation\nLatest Articles\n"
        "Cement Industry Expertise\n• Home\n• Back to Top\n"
        "Hydra-\ntion of tricalcium sili-\ncate produces strength. (Answer updated)\n"
        "• Back to Top\nPage 12\n"
    )
    cleaned = clean_extracted_text(raw)
    assert "Skip to main content" not in cleaned
    assert "back to top" not in cleaned.lower()
    assert "answer updated" not in cleaned.lower()
    assert "cement industry expertise" not in cleaned.lower()
    assert "Hydration" in cleaned
    assert "silicate" in cleaned

    long_text = "\n\n".join(f"Paragraph {i}: " + ("cement chemistry clinker burning " * 15) for i in range(12))
    segs = segment_text(long_text, target_chars=1500, overlap_chars=150)
    assert len(segs) >= 3
    assert all(len(s) <= 1800 for s in segs)


def test_build_cpt_corpus_exclusions_and_pptx_and_ocr(tmp_path: Path):
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    ocr_dir = tmp_path / "ocr_text"
    ocr_dir.mkdir()

    # Should be excluded
    (kb_dir / "ALL_CEMENT_DATA.csv").write_text("Date,CaO\n2026-01-01,63.5\n", encoding="utf-8")
    (kb_dir / "latest_daily_results.txt").write_text("2026-01-01 OPC 46.2\n" * 20, encoding="utf-8")
    (kb_dir / "rag_index.pkl").write_bytes(b"not_used")

    # Duplicate Taylor 1st edition should be skipped when 2nd edition exists;
    # blank PDF without OCR text should be flagged under needs_ocr
    _make_blank_pdf(kb_dir / "39090315-Cement-Chemistry-Harold-f-w-Taylor.pdf")
    _make_blank_pdf(kb_dir / "46655215-Cement-Chemistry-2nd-Edition.pdf")
    (kb_dir / "fl_rawmix.txt").write_text(
        "Alite and belite hydration kinetics in Portland cement clinker. " * 20,
        encoding="utf-8",
    )

    # Valid PPTX
    _make_minimal_pptx(
        kb_dir / "187529762-Kiln.pptx",
        [
            "Rotary kiln burning zone control and flame shape optimization for clinker nodulization, "
            "secondary air temperature recovery, and stable refractory coating formation.",
            "Preheater cyclone pressure drop and false air minimization across kiln stages, "
            "including calciner fuel split and kiln feed LSF stability.",
        ],
    )

    # Standalone OCR text output
    (ocr_dir / "duda_sample.txt").write_text(
        "Rotary kiln heat balance and raw meal calcination energy calculations. " * 15,
        encoding="utf-8",
    )

    out_jsonl = tmp_path / "out" / "cpt_corpus.jsonl"
    manifest_path = tmp_path / "out" / "corpus_manifest.json"
    manifest = build_cpt_corpus(
        kb_dir=kb_dir,
        output_jsonl=out_jsonl,
        manifest_path=manifest_path,
        ocr_dir=ocr_dir,
        target_chars=1200,
        overlap_chars=100,
    )

    excluded_names = {x["file"] for x in manifest["excluded"]}
    assert "ALL_CEMENT_DATA.csv" in excluded_names
    assert "latest_daily_results.txt" in excluded_names
    assert "rag_index.pkl" in excluded_names
    assert "39090315-Cement-Chemistry-Harold-f-w-Taylor.pdf" in excluded_names

    needs_ocr_names = {x["file"] for x in manifest["needs_ocr"]}
    assert "46655215-Cement-Chemistry-2nd-Edition.pdf" in needs_ocr_names

    processed_names = {x["file"] for x in manifest["processed"]}
    assert "187529762-Kiln.pptx" in processed_names
    assert "duda_sample.txt" in processed_names

    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 3
    all_text = "\n".join(r["text"] for r in lines)
    assert "2026-01-01 OPC 46.2" not in all_text
    assert "Rotary kiln burning zone" in all_text
