"""Knowledge-base corpus extraction, cleaning, deduplication, and segmentation."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from pypdf import PdfReader

DEFAULT_KB_DIR = Path(
    os.environ.get(
        "CEMENT_KB_DIR",
        "/home/jwty/My-projects-Vibe/Cement Data, ML and Rawmix Solver/cement_app/knowledge_base",
    )
)

EXCLUDED_FILENAMES = {
    "rag_index.pkl",
    "latest_daily_results.txt",
}
EXCLUDED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".pkl"}

# First-edition Taylor (1990) is superseded when the 2nd edition (1997) is present.
DUPLICATE_EDITION_MAP = {
    "39090315-Cement-Chemistry-Harold-f-w-Taylor.pdf": "46655215-Cement-Chemistry-2nd-Edition.pdf",
}

_BOILERPLATE_PATTERNS = [
    re.compile(
        r"Skip to main content.*?Latest Articles",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(r"^\s*[•*-]?\s*Back to Top\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"\(Answer updated\)", re.IGNORECASE),
    re.compile(r"Cement Industry Expertise|Search form", re.IGNORECASE),
    re.compile(
        r"^\s*[•*-]\s*(?:Home|Technical Audits|Latest Projects|Latest Articles|"
        r"Benchmarking|Key Performance Benchmarking|Bespoke Benchmarking|World Bank)\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(r"^\s*Page\s+\d+(\s+of\s+\d+)?\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*\d{1,4}\s*$", re.MULTILINE),
]


class _UnsupportedEncodingFilter(logging.Filter):
    """Silence repetitive pypdf._cmap font-encoding warnings."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name == "pypdf._cmap" and record.getMessage().startswith("Advanced encoding "):
            return False
        return True


logging.getLogger("pypdf._cmap").addFilter(_UnsupportedEncodingFilter())


def clean_extracted_text(text: str) -> str:
    """Normalize extracted textbook/manual text and drop boilerplate lines."""
    if not text:
        return ""
    # Rejoin hyphenated line breaks like "hydration-\ninduced" or "compres-\nsive"
    cleaned = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", text)
    for pattern in _BOILERPLATE_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    # Normalize CRLF and collapse excessive blank lines / inline spaces
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for raw_line in cleaned.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            lines.append("")
            continue
        lines.append(line)
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
    return joined


def is_low_signal_block(text: str, min_chars: int = 80) -> bool:
    """Return True if a page/slide block is too short or lacks alphanumeric signal."""
    stripped = text.strip()
    if len(stripped) < min_chars:
        return True
    non_ws = re.sub(r"\s+", "", stripped)
    if not non_ws:
        return True
    alnum = sum(ch.isalnum() for ch in non_ws)
    return (alnum / len(non_ws)) < 0.50


def extract_pdf_text(pdf_path: Path) -> dict[str, Any]:
    """Extract cleaned page texts from a PDF and detect image-only/scanned PDFs."""
    reader = PdfReader(str(pdf_path))
    num_pages = len(reader.pages)
    page_texts: list[str] = []
    raw_non_ws_chars = 0

    for page in reader.pages:
        raw = page.extract_text() or ""
        raw_non_ws_chars += len(re.sub(r"\s+", "", raw))
        cleaned = clean_extracted_text(raw)
        if not is_low_signal_block(cleaned):
            page_texts.append(cleaned)

    avg_chars_per_page = (raw_non_ws_chars / num_pages) if num_pages > 0 else 0.0
    needs_ocr = num_pages > 0 and avg_chars_per_page < 120.0
    return {
        "text": "\n\n".join(page_texts),
        "num_pages": num_pages,
        "kept_pages": len(page_texts),
        "avg_chars_per_page": round(avg_chars_per_page, 1),
        "needs_ocr": needs_ocr,
    }


def extract_pptx_text(pptx_path: Path) -> dict[str, Any]:
    """Extract slide text in numerical slide order using stdlib zipfile + XML."""
    slide_pattern = re.compile(r"^ppt/slides/slide(\d+)\.xml$")
    slides_info: list[tuple[int, str]] = []

    with zipfile.ZipFile(pptx_path, "r") as zf:
        for name in zf.namelist():
            match = slide_pattern.match(name)
            if match:
                slides_info.append((int(match.group(1)), name))
        slides_info.sort(key=lambda item: item[0])

        slide_texts: list[str] = []
        for slide_num, xml_name in slides_info:
            root = ET.fromstring(zf.read(xml_name))
            paragraphs: list[str] = []
            # Walk <a:p> paragraphs so bullets/lines stay readable
            for p_el in root.iter():
                if p_el.tag.endswith("}p"):
                    runs = [
                        t_el.text
                        for t_el in p_el.iter()
                        if t_el.tag.endswith("}t") and t_el.text
                    ]
                    line = "".join(runs).strip()
                    if line:
                        paragraphs.append(line)
            if not paragraphs:
                runs = [
                    t_el.text for t_el in root.iter() if t_el.tag.endswith("}t") and t_el.text
                ]
                fallback = " ".join(runs).strip()
                if fallback:
                    paragraphs.append(fallback)
            cleaned = clean_extracted_text("\n".join(paragraphs))
            if not is_low_signal_block(cleaned, min_chars=30):
                slide_texts.append(f"[Slide {slide_num}]\n{cleaned}")

    return {
        "text": "\n\n".join(slide_texts),
        "num_slides": len(slides_info),
        "kept_slides": len(slide_texts),
    }


def extract_txt_text(txt_path: Path) -> str:
    """Read and clean a UTF-8 text document."""
    raw = txt_path.read_text(encoding="utf-8", errors="ignore")
    return clean_extracted_text(raw)


def segment_text(
    text: str,
    target_chars: int = 6000,
    overlap_chars: int = 300,
    min_chars: int = 200,
) -> list[str]:
    """Split cleaned text into ~5,500-6,500 char segments on paragraph/sentence boundaries."""
    cleaned = text.strip()
    if len(cleaned) < min_chars:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    # Expand any oversized single paragraph into sentences
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= target_chars:
            units.append(para)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buf = ""
            for sent in sentences:
                if len(buf) + len(sent) + 1 <= target_chars:
                    buf = f"{buf} {sent}".strip() if buf else sent
                else:
                    if buf:
                        units.append(buf)
                    if len(sent) <= target_chars:
                        buf = sent
                    else:
                        # Hard-slice unusually long unbroken string
                        for i in range(0, len(sent), target_chars - overlap_chars):
                            units.append(sent[i : i + target_chars])
                        buf = ""
            if buf:
                units.append(buf)

    segments: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for unit in units:
        add_len = len(unit) + (2 if current_parts else 0)
        if current_parts and current_len + add_len > target_chars:
            segment = "\n\n".join(current_parts)
            segments.append(segment)
            # Carry tail overlap into next segment
            overlap_parts: list[str] = []
            overlap_len = 0
            for prev in reversed(current_parts):
                if overlap_len + len(prev) <= overlap_chars or not overlap_parts:
                    if overlap_len + len(prev) > target_chars // 2:
                        break
                    overlap_parts.insert(0, prev)
                    overlap_len += len(prev) + 2
                else:
                    break
            current_parts = overlap_parts + [unit]
            current_len = sum(len(p) for p in current_parts) + 2 * max(0, len(current_parts) - 1)
        else:
            current_parts.append(unit)
            current_len += add_len

    if current_parts:
        tail = "\n\n".join(current_parts)
        if len(tail) >= min_chars or not segments:
            segments.append(tail)

    return segments


def _normalized_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def extract_qa_pairs_from_pdf(pdf_path: Path, max_pairs: int = 120) -> list[dict[str, str]]:
    """Parse numbered Q&A blocks from a Q&A PDF when cleanly structured."""
    if not pdf_path.exists():
        return []
    res = extract_pdf_text(pdf_path)
    text = res["text"]
    if not text:
        return []

    # Match patterns like "Q1:" / "Question 1:" / "1. What is ...?"
    qa_pattern = re.compile(
        r"(?:^|\n)(?:Q(?:uestion)?\s*\d*[:.\-]|\d{1,3}\.)\s*([^\n?]{12,240}\?)\s*\n+(?:A(?:nswer)?[:.\-]?\s*)?(.+?)(?=(?:\n(?:Q(?:uestion)?\s*\d*[:.\-]|\d{1,3}\.)\s*[^\n?]{12,240}\?)|\Z)",
        re.DOTALL | re.IGNORECASE,
    )
    pairs: list[dict[str, str]] = []
    seen_q: set[str] = set()
    for match in qa_pattern.finditer(text):
        q = re.sub(r"\s+", " ", match.group(1)).strip()
        a = clean_extracted_text(match.group(2))
        a_low = a.lower()
        if (
            "back to top" in a_low
            or "answer updated" in a_low
            or "\nq:" in a_low
            or len(q) < 15
            or len(a) < 40
            or len(a) > 2500
        ):
            continue
        q_key = q.lower()
        if q_key in seen_q:
            continue
        seen_q.add(q_key)
        pairs.append({"question": q, "answer": a, "source": pdf_path.name})
        if len(pairs) >= max_pairs:
            break
    return pairs


def build_cpt_corpus(
    kb_dir: Path = DEFAULT_KB_DIR,
    output_jsonl: Path = Path("data/cpt_corpus.jsonl"),
    manifest_path: Path = Path("data/corpus_manifest.json"),
    ocr_dir: Path | None = Path("data/ocr_text"),
    keep_duplicates: bool = False,
    target_chars: int = 6000,
    overlap_chars: int = 300,
) -> dict[str, Any]:
    """Extract, clean, deduplicate, and segment the cement engineering knowledge base."""
    kb_dir = Path(kb_dir)
    if not kb_dir.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    all_kb_files = sorted(p for p in kb_dir.iterdir() if p.is_file())
    kb_names = {p.name for p in all_kb_files}

    ocr_files_by_stem: dict[str, Path] = {}
    if ocr_dir is not None and Path(ocr_dir).exists():
        for txt_file in sorted(Path(ocr_dir).glob("*.txt")):
            ocr_files_by_stem[txt_file.stem] = txt_file

    processed_docs: list[dict[str, Any]] = []
    excluded_docs: list[dict[str, str]] = []
    needs_ocr_docs: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    segments_written = 0
    total_chars = 0
    dedup_skipped_segments = 0

    output_jsonl = Path(output_jsonl)
    manifest_path = Path(manifest_path)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    used_ocr_stems: set[str] = set()

    with output_jsonl.open("w", encoding="utf-8") as out_f:
        def _emit_segments(source_name: str, source_type: str, text: str) -> int:
            nonlocal segments_written, total_chars, dedup_skipped_segments
            segs = segment_text(text, target_chars=target_chars, overlap_chars=overlap_chars)
            emitted = 0
            for idx, seg in enumerate(segs):
                h = _normalized_hash(seg)
                if h in seen_hashes:
                    dedup_skipped_segments += 1
                    continue
                seen_hashes.add(h)
                record = {
                    "id": f"{Path(source_name).stem}__{idx:04d}",
                    "source": source_name,
                    "source_type": source_type,
                    "segment_index": idx,
                    "char_count": len(seg),
                    "text": seg,
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                segments_written += 1
                total_chars += len(seg)
                emitted += 1
            return emitted

        for path in all_kb_files:
            name = path.name
            ext = path.suffix.lower()

            if name in EXCLUDED_FILENAMES or ext in EXCLUDED_EXTENSIONS:
                excluded_docs.append({"file": name, "reason": "excluded_plant_data_or_index"})
                continue

            if not keep_duplicates and name in DUPLICATE_EDITION_MAP:
                newer = DUPLICATE_EDITION_MAP[name]
                if newer in kb_names:
                    excluded_docs.append({
                        "file": name,
                        "reason": f"duplicate_edition_superseded_by:{newer}",
                    })
                    continue

            if ext == ".pdf":
                pdf_res = extract_pdf_text(path)
                if pdf_res["needs_ocr"]:
                    ocr_match = ocr_files_by_stem.get(path.stem)
                    if ocr_match is not None:
                        ocr_text = extract_txt_text(ocr_match)
                        emitted = _emit_segments(name, "pdf_ocr", ocr_text)
                        used_ocr_stems.add(path.stem)
                        processed_docs.append({
                            "file": name,
                            "type": "pdf_ocr",
                            "ocr_file": str(ocr_match),
                            "pages": pdf_res["num_pages"],
                            "segments": emitted,
                            "chars": len(ocr_text),
                        })
                    else:
                        needs_ocr_docs.append({
                            "file": name,
                            "pages": pdf_res["num_pages"],
                            "avg_chars_per_page": pdf_res["avg_chars_per_page"],
                        })
                    continue

                emitted = _emit_segments(name, "pdf", pdf_res["text"])
                processed_docs.append({
                    "file": name,
                    "type": "pdf",
                    "pages": pdf_res["num_pages"],
                    "kept_pages": pdf_res["kept_pages"],
                    "segments": emitted,
                    "chars": len(pdf_res["text"]),
                })
            elif ext == ".pptx":
                pptx_res = extract_pptx_text(path)
                emitted = _emit_segments(name, "pptx", pptx_res["text"])
                processed_docs.append({
                    "file": name,
                    "type": "pptx",
                    "slides": pptx_res["num_slides"],
                    "kept_slides": pptx_res["kept_slides"],
                    "segments": emitted,
                    "chars": len(pptx_res["text"]),
                })
            elif ext == ".txt":
                txt_content = extract_txt_text(path)
                emitted = _emit_segments(name, "txt", txt_content)
                processed_docs.append({
                    "file": name,
                    "type": "txt",
                    "segments": emitted,
                    "chars": len(txt_content),
                })
            else:
                excluded_docs.append({"file": name, "reason": f"unsupported_extension:{ext}"})

        # Include any standalone OCR .txt files that did not match a scanned PDF stem in kb_dir
        for stem, ocr_path in sorted(ocr_files_by_stem.items()):
            if stem in used_ocr_stems:
                continue
            ocr_text = extract_txt_text(ocr_path)
            emitted = _emit_segments(ocr_path.name, "ocr_txt", ocr_text)
            processed_docs.append({
                "file": ocr_path.name,
                "type": "ocr_txt",
                "segments": emitted,
                "chars": len(ocr_text),
            })

    manifest = {
        "kb_dir": str(kb_dir),
        "output_jsonl": str(output_jsonl),
        "processed_count": len(processed_docs),
        "excluded_count": len(excluded_docs),
        "needs_ocr_count": len(needs_ocr_docs),
        "segments_written": segments_written,
        "dedup_skipped_segments": dedup_skipped_segments,
        "total_chars": total_chars,
        "approx_tokens": total_chars // 4,
        "processed": processed_docs,
        "excluded": excluded_docs,
        "needs_ocr": needs_ocr_docs,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
