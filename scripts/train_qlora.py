#!/usr/bin/env python3
"""Portable Unsloth QLoRA fine-tuning + GGUF/Ollama export script.

Heavy GPU dependencies (unsloth, torch, trl, datasets) are imported lazily inside
training functions so CLI help and config inspection work on CPU-only machines.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cement_llm_trainer.sft_generator import SYSTEM_PROMPT


def write_ollama_modelfile(output_dir: Path, gguf_filename: str) -> Path:
    """Create a ready-to-use Ollama Modelfile with Qwen2.5 ChatML template and stop tokens."""
    modelfile_path = output_dir / "Modelfile"
    template_block = '''TEMPLATE """{{- if .Messages }}
{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ .Content }}{{ if not $last }}<|im_end|>
{{ end }}
{{- end }}
{{- end }}<|im_start|>assistant
{{ else }}
{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ end }}"""'''
    content = (
        f"FROM ./{gguf_filename}\n\n"
        f"{template_block}\n\n"
        f'SYSTEM """{SYSTEM_PROMPT}"""\n\n'
        'PARAMETER stop "<|im_start|>"\n'
        'PARAMETER stop "<|im_end|>"\n'
        "PARAMETER temperature 0.2\n"
        "PARAMETER top_p 0.9\n"
        "PARAMETER num_ctx 4096\n"
    )
    modelfile_path.write_text(content, encoding="utf-8")
    return modelfile_path


def run_training(args: argparse.Namespace) -> None:
    import torch
    from datasets import load_dataset
    from transformers import TrainingArguments
    from trl import SFTTrainer
    from unsloth import FastLanguageModel, is_bfloat16_supported

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Run this script on a GPU machine (Colab, Kaggle, RunPod, Modal)."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=target_modules,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    use_bf16 = is_bfloat16_supported()

    if args.stage in ("cpt", "both"):
        cpt_path = Path(args.cpt_data)
        if not cpt_path.exists():
            raise FileNotFoundError(f"CPT corpus not found: {cpt_path}")
        cpt_ds = load_dataset("json", data_files=str(cpt_path), split="train")
        eos = tokenizer.eos_token or ""
        cpt_ds = cpt_ds.map(lambda row: {"text": row["text"] + eos})

        cpt_trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=cpt_ds,
            dataset_text_field="text",
            max_seq_length=args.max_seq_length,
            packing=True,
            args=TrainingArguments(
                output_dir=str(output_dir / "cpt_checkpoints"),
                per_device_train_batch_size=args.batch_size,
                gradient_accumulation_steps=args.grad_accum,
                warmup_steps=10,
                num_train_epochs=args.cpt_epochs,
                learning_rate=args.lr_cpt,
                fp16=not use_bf16,
                bf16=use_bf16,
                logging_steps=10,
                optim="adamw_8bit",
                weight_decay=0.01,
                lr_scheduler_type="cosine",
                seed=args.seed,
                save_strategy="no",
                report_to="none",
            ),
        )
        print("=== Stage 1: Continued Pretraining (CPT) ===")
        cpt_trainer.train()
        import gc
        del cpt_trainer
        gc.collect()
        torch.cuda.empty_cache()

    if args.stage in ("sft", "both"):
        train_path = Path(args.sft_train)
        val_path = Path(args.sft_val)
        if not train_path.exists():
            raise FileNotFoundError(f"SFT train dataset not found: {train_path}")

        data_files = {"train": str(train_path)}
        if val_path.exists():
            data_files["validation"] = str(val_path)
        ds = load_dataset("json", data_files=data_files)

        def _format_chat(batch):
            texts = [
                tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                for msgs in batch["messages"]
            ]
            return {"text": texts}

        ds = ds.map(_format_chat, batched=True)
        has_val = "validation" in ds

        sft_trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=ds["train"],
            eval_dataset=ds["validation"] if has_val else None,
            dataset_text_field="text",
            max_seq_length=args.max_seq_length,
            packing=False,
            args=TrainingArguments(
                output_dir=str(output_dir / "sft_checkpoints"),
                per_device_train_batch_size=args.batch_size,
                gradient_accumulation_steps=args.grad_accum,
                warmup_steps=10,
                num_train_epochs=args.sft_epochs,
                learning_rate=args.lr_sft,
                fp16=not use_bf16,
                bf16=use_bf16,
                logging_steps=10,
                eval_strategy="epoch" if has_val else "no",
                save_strategy="epoch" if has_val else "no",
                load_best_model_at_end=has_val,
                optim="adamw_8bit",
                weight_decay=0.01,
                lr_scheduler_type="cosine",
                seed=args.seed,
                report_to="none",
            ),
        )
        try:
            from unsloth.chat_templates import train_on_responses_only
            sft_trainer = train_on_responses_only(
                sft_trainer,
                instruction_part="<|im_start|>user\n",
                response_part="<|im_start|>assistant\n",
            )
        except ImportError:
            pass

        print("=== Stage 2: Supervised Fine-Tuning (SFT) ===")
        sft_trainer.train()

    lora_dir = output_dir / "lora_adapter"
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    print(f"Saved LoRA adapter to {lora_dir}")

    if args.export_gguf.lower() != "none":
        gguf_dir = output_dir / "gguf"
        gguf_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained_gguf(
            str(gguf_dir),
            tokenizer,
            quantization_method=args.export_gguf,
        )
        gguf_alt_dir = output_dir / "gguf_gguf"
        gguf_files = sorted(gguf_dir.glob("*.gguf")) + (
            sorted(gguf_alt_dir.glob("*.gguf")) if gguf_alt_dir.exists() else []
        )
        target_dir = gguf_files[0].parent if gguf_files else gguf_dir
        gguf_name = gguf_files[0].name if gguf_files else f"unsloth.{args.export_gguf.upper()}.gguf"
        modelfile = write_ollama_modelfile(target_dir, gguf_name)
        print(f"Exported GGUF -> {target_dir} and wrote {modelfile}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train an open-weight 3B-4B cement engineering model with Unsloth QLoRA."
    )
    parser.add_argument("--stage", choices=["sft", "cpt", "both"], default="sft")
    parser.add_argument(
        "--model",
        type=str,
        default="unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
        help="Base HF model (e.g. unsloth/Qwen2.5-3B-Instruct-bnb-4bit or unsloth/Qwen3-4B-bnb-4bit).",
    )
    parser.add_argument("--cpt-data", type=Path, default=Path("data/cpt_corpus.jsonl"))
    parser.add_argument("--sft-train", type=Path, default=Path("data/sft_train.jsonl"))
    parser.add_argument("--sft-val", type=Path, default=Path("data/sft_val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cement-qwen2.5-3b"))
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--cpt-epochs", type=int, default=1)
    parser.add_argument("--sft-epochs", type=int, default=3)
    parser.add_argument("--lr-cpt", type=float, default=5e-5)
    parser.add_argument("--lr-sft", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--export-gguf",
        type=str,
        default="q4_k_m",
        help="GGUF quantization method (e.g. q4_k_m, q8_0, f16) or 'none'.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
