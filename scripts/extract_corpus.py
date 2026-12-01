#!/usr/bin/env python3
"""CLI entrypoint to extract, clean, deduplicate, and segment the cement KB into CPT JSONL."""

from __future__ import annotations

import argparse
from pathlib import Path

from cement_llm_trainer.corpus import DEFAULT_KB_DIR, build_cpt_corpus


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract clean textbook/manual corpus (excluding plant CSV/daily logs) into CPT JSONL."
    )
    parser.add_argument(
        "--kb-dir",
        type=Path,
        default=DEFAULT_KB_DIR,
        help="Path to read-only knowledge_base directory.",
    )
    parser.add_argument(
        "--ocr-dir",
        type=Path,
        default=Path("data/ocr_text"),
        help="Directory containing optional OCR .txt outputs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/cpt_corpus.jsonl"),
        help="Output CPT JSONL path.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/corpus_manifest.json"),
        help="Output manifest JSON path.",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep superseded editions (e.g., Taylor 1990 alongside 2nd Edition).",
    )
    parser.add_argument("--target-chars", type=int, default=6000)
    parser.add_argument("--overlap-chars", type=int, default=300)
    args = parser.parse_args()

    manifest = build_cpt_corpus(
        kb_dir=args.kb_dir,
        output_jsonl=args.output,
        manifest_path=args.manifest,
        ocr_dir=args.ocr_dir,
        keep_duplicates=args.keep_duplicates,
        target_chars=args.target_chars,
        overlap_chars=args.overlap_chars,
    )

    print("=== Cement KB Corpus Extraction Summary ===")
    print(f"KB directory        : {manifest['kb_dir']}")
    print(f"Processed documents : {manifest['processed_count']}")
    print(f"Excluded documents  : {manifest['excluded_count']}")
    print(f"Needs OCR           : {manifest['needs_ocr_count']}")
    print(f"Segments written    : {manifest['segments_written']}")
    print(f"Dedup skipped segs  : {manifest['dedup_skipped_segments']}")
    print(f"Approx tokens       : {manifest['approx_tokens']:,}")
    print(f"Output JSONL        : {manifest['output_jsonl']}")
    if manifest["excluded"]:
        print("\nExcluded:")
        for item in manifest["excluded"]:
            print(f"  - {item['file']} ({item['reason']})")
    if manifest["needs_ocr"]:
        print("\nNeeds OCR (skipped from raw PDF; run scripts/ocr_handbooks.py if desired):")
        for item in manifest["needs_ocr"]:
            print(f"  - {item['file']} ({item['pages']} pages, {item['avg_chars_per_page']} chars/page)")


if __name__ == "__main__":
    main()
