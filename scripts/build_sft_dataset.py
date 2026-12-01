#!/usr/bin/env python3
"""CLI entrypoint to build verified SFT train/val JSONL and held-out eval benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from cement_llm_trainer.corpus import DEFAULT_KB_DIR
from cement_llm_trainer.sft_generator import generate_sft_and_eval_datasets


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic, math-verified cement SFT datasets and eval benchmark."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=9999)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument(
        "--kb-sft",
        type=Path,
        default=None,
        help="Optional path to data/kb_sft.jsonl to build the knowledge-first dataset.",
    )
    parser.add_argument("--train-name", type=str, default=None)
    parser.add_argument("--val-name", type=str, default=None)
    args = parser.parse_args()

    train_name = args.train_name or ("sft_v4_train.jsonl" if args.kb_sft else "sft_train.jsonl")
    val_name = args.val_name or ("sft_v4_val.jsonl" if args.kb_sft else "sft_val.jsonl")

    summary = generate_sft_and_eval_datasets(
        output_dir=args.output_dir,
        kb_dir=args.kb_dir,
        seed=args.seed,
        eval_seed=args.eval_seed,
        val_ratio=args.val_ratio,
        kb_sft_path=args.kb_sft,
        train_filename=train_name,
        val_filename=val_name,
    )

    print("=== Deterministic Cement SFT Dataset Summary ===")
    print(f"Train examples : {summary['train_count']} -> {summary['train_path']}")
    print(f"Val examples   : {summary['val_count']} -> {summary['val_path']}")
    print(f"Eval benchmark : {summary['eval_count']} -> {summary['eval_path']}")
    print("\nBreakdown by category:")
    for cat, counts in summary["categories"].items():
        print(f"  - {cat:30s} train={counts['train']:4d}  val={counts['val']:3d}  eval={counts['eval']:2d}")


if __name__ == "__main__":
    main()
