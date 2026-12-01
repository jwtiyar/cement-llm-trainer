#!/usr/bin/env python3
"""Resumable parallel OCR pipeline for scanned cement engineering handbooks (Duda & Alsop)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pypdf import PdfReader

from cement_llm_trainer.corpus import DEFAULT_KB_DIR, clean_extracted_text

DEFAULT_SCANNED_PDFS = [
    "cement data book-1-duda - Complete.pdf",
    "The Cement Plant Operations Handbook by Philip A. Alsop (z-lib.org).pdf",
]


def _ocr_single_page(
    pdf_path: Path,
    page_num: int,
    cache_file: Path,
    dpi: int,
    lang: str,
) -> tuple[int, str]:
    if cache_file.exists():
        return page_num, "cached"

    with tempfile.TemporaryDirectory(prefix="cement_ocr_") as tmpdir:
        prefix = Path(tmpdir) / f"page_{page_num:04d}"
        render_cmd = [
            "pdftoppm",
            "-png",
            "-r",
            str(dpi),
            "-f",
            str(page_num),
            "-l",
            str(page_num),
            "-singlefile",
            str(pdf_path),
            str(prefix),
        ]
        subprocess.run(render_cmd, check=True, capture_output=True)
        img_path = Path(f"{prefix}.png")
        if not img_path.exists():
            raise RuntimeError(f"pdftoppm failed to produce {img_path}")

        tess_cmd = [
            "tesseract",
            str(img_path),
            "stdout",
            "-l",
            lang,
            "--psm",
            "6",
        ]
        proc = subprocess.run(tess_cmd, check=True, capture_output=True, text=True)
        cleaned = clean_extracted_text(proc.stdout)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_cache = cache_file.with_suffix(".tmp")
    tmp_cache.write_text(cleaned, encoding="utf-8")
    tmp_cache.replace(cache_file)
    return page_num, "ocr"


def _merge_cached_pages(cache_dir: Path, out_file: Path, start_page: int, end_page: int) -> int:
    pages_written = 0
    chunks: list[str] = []
    for p in range(start_page, end_page + 1):
        p_file = cache_dir / f"page_{p:04d}.txt"
        if p_file.exists():
            txt = p_file.read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                chunks.append(f"[Page {p}]\n{txt}")
                pages_written += 1
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n\n".join(chunks), encoding="utf-8")
    return pages_written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resumable OCR for scanned cement handbooks using pdftoppm + tesseract."
    )
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB_DIR)
    parser.add_argument(
        "--pdf",
        action="append",
        help="Specific PDF filename(s) inside --kb-dir (defaults to Duda & Alsop handbooks).",
    )
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--end-page", type=int, default=None)
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lang", type=str, default="eng")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/ocr_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/ocr_text"))
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Force merge of the processed page range into --output-dir even on partial ranges.",
    )
    args = parser.parse_args()

    for tool in ("pdftoppm", "tesseract"):
        if shutil.which(tool) is None:
            raise SystemExit(f"Required system binary '{tool}' not found in PATH.")

    pdf_names = args.pdf if args.pdf else DEFAULT_SCANNED_PDFS

    for name in pdf_names:
        pdf_path = args.kb_dir / name if not Path(name).is_absolute() else Path(name)
        if not pdf_path.exists():
            raise SystemExit(f"PDF not found: {pdf_path}")

        reader = PdfReader(str(pdf_path))
        total_pages = len(reader.pages)
        start_p = max(1, args.start_page)
        end_p = min(total_pages, args.end_page) if args.end_page else total_pages
        if args.max_pages is not None:
            end_p = min(end_p, start_p + args.max_pages - 1)

        if end_p < start_p:
            print(f"Skipping {pdf_path.name}: empty range {start_p}..{end_p}")
            continue

        stem = pdf_path.stem
        pdf_cache = args.cache_dir / stem
        pdf_cache.mkdir(parents=True, exist_ok=True)

        print(f"OCR {pdf_path.name}: pages {start_p}..{end_p} of {total_pages} (dpi={args.dpi}, workers={args.workers})")
        done_ocr = 0
        done_cached = 0

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    _ocr_single_page,
                    pdf_path,
                    p,
                    pdf_cache / f"page_{p:04d}.txt",
                    args.dpi,
                    args.lang,
                ): p
                for p in range(start_p, end_p + 1)
            }
            for idx, fut in enumerate(as_completed(futures), 1):
                _, mode = fut.result()
                if mode == "ocr":
                    done_ocr += 1
                else:
                    done_cached += 1
                if idx % 25 == 0 or idx == len(futures):
                    print(f"  progress: {idx}/{len(futures)} (new={done_ocr}, cached={done_cached})")

        is_full_range = start_p == 1 and end_p == total_pages
        if is_full_range or args.merge:
            out_file = args.output_dir / f"{stem}.txt"
            merged = _merge_cached_pages(pdf_cache, out_file, 1 if is_full_range else start_p, end_p)
            print(f"  merged {merged} non-empty pages -> {out_file}")
        else:
            print(
                f"  cached pages {start_p}..{end_p} under {pdf_cache}; "
                "re-run for full range or pass --merge to write output .txt."
            )


if __name__ == "__main__":
    main()
