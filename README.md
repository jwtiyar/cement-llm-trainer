# Cement LLM Trainer

Standalone toolkit to build a clean, math-verified cement engineering dataset and fine-tune an open-weight **3B–4B** language model (default `Qwen2.5-3B-Instruct`, easily switchable to `Qwen3-4B`) using portable **QLoRA + GGUF** export for local CPU inference via **Ollama**.

## Why This Project Exists (and Why Plant CSVs Are Excluded)

Historical plant spreadsheets (`ALL_CEMENT_DATA.csv` and `latest_daily_results.txt`) contain real-world laboratory measurement drift, flat-banded 28-day entries, and instrument contradictions (such as high Blaine paired with coarse 80 µm sieve residue and low strength). Training an LLM directly on those logs would bake faulty physics into the model weights.

Instead, this repository reads **only** the textbook/standard/manual files in `cement_app/knowledge_base/` (read-only) and combines them with **synthetic, mathematically verified** chemistry, raw-mix, and lab-QC audit datasets:

- **Zero contamination**: `ALL_CEMENT_DATA.csv`, `.xlsx`/`.xls` files, `latest_daily_results.txt`, and `rag_index.pkl` are strictly excluded.
- **First-principles verification**: Every LSF, SM, AM, Bogue phase, Lea & Parker liquid phase, and 4×4 FLS raw-mix example is computed by `cement_llm_trainer.physics`.
- **Lab-error detection**: Synthetic single-sample and 10-day series audits teach the model to **flag** calibration drift, strength inversions, negative Bogue phases, flat-band 28D reporting, and Blaine vs. `%R,80` contradictions.

## Project Layout

```
cement-llm-trainer/
├── pyproject.toml
├── requirements-local.txt        # Lightweight CPU dependencies (pypdf, scipy, pytest)
├── requirements-gpu.txt          # Cloud GPU training dependencies (unsloth, trl, peft)
├── src/cement_llm_trainer/
│   ├── physics.py                # FLS chemistry, 4x4 raw-mix solver, lab QC auditor
│   ├── corpus.py                 # Clean PDF/PPTX/TXT extractor, deduplicator, segmenter
│   └── sft_generator.py          # Deterministic ChatML SFT + eval benchmark builder
├── scripts/
│   ├── extract_corpus.py         # Builds data/cpt_corpus.jsonl + data/corpus_manifest.json
│   ├── ocr_handbooks.py          # Optional resumable OCR for scanned Duda & Alsop PDFs
│   ├── build_sft_dataset.py      # Builds data/sft_train.jsonl, sft_val.jsonl, eval_benchmark.jsonl
│   ├── train_qlora.py            # Portable Unsloth QLoRA trainer + GGUF/Modelfile export
│   └── eval_model.py             # Benchmarks Ollama models against data/eval_benchmark.jsonl
├── notebooks/
│   └── train_colab.ipynb         # Ready-to-run Colab / Kaggle notebook
└── tests/                        # Offline unit tests
```

## 1. Local Setup & Data Preparation (CPU)

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-local.txt -e .
.venv/bin/pytest -v
```

### Extract Clean Textbook/Manual Corpus (CPT)

```bash
.venv/bin/python scripts/extract_corpus.py
```

By default this reads `/home/jwty/My-projects-Vibe/Cement Data, ML and Rawmix Solver/cement_app/knowledge_base` (override via `--kb-dir` or `CEMENT_KB_DIR`), skips `rag_index.pkl`, `latest_daily_results.txt`, any `.csv`/`.xlsx` files, and Taylor's superseded 1st edition, extracts `187529762-Kiln.pptx`, and writes `data/cpt_corpus.jsonl` and `data/corpus_manifest.json`.

### Optional: OCR the Two Scanned Handbooks (Duda & Alsop)

`cement data book-1-duda - Complete.pdf` and `The Cement Plant Operations Handbook by Philip A. Alsop (z-lib.org).pdf` are scanned PDFs. Whenever you want to include them, run the resumable OCR pipeline (`pdftoppm` + `tesseract` required):

```bash
.venv/bin/python scripts/ocr_handbooks.py --workers 4 --dpi 200
# Re-run extract_corpus.py afterwards; it automatically picks up data/ocr_text/*.txt
.venv/bin/python scripts/extract_corpus.py
```

You can also OCR in page batches (`--start-page 1 --end-page 200`, etc.); cached pages under `data/ocr_cache/` are never re-processed.

### Build Verified SFT & Benchmark Datasets

```bash
.venv/bin/python scripts/build_sft_dataset.py
```

Outputs:
- `data/sft_train.jsonl` (~1,395 ChatML examples across 6 categories)
- `data/sft_val.jsonl` (~155 stratified validation examples)
- `data/eval_benchmark.jsonl` (60 held-out examples with ground-truth numeric/QC targets)

## 2. GPU Training (Colab, Kaggle, RunPod, Modal)

Upload `data/` (`sft_train.jsonl`, `sft_val.jsonl`, and optionally `cpt_corpus.jsonl`) to your GPU environment:

- **Notebook**: Open `notebooks/train_colab.ipynb` in Google Colab or Kaggle (T4 16 GB or better).
- **CLI** (RunPod / Modal / SSH GPU box):

```bash
pip install -r requirements-gpu.txt
# Recommended SFT-only run (~15-25 min on T4/L4):
python scripts/train_qlora.py --stage sft --model unsloth/Qwen2.5-3B-Instruct-bnb-4bit --export-gguf q4_k_m

# Or 2-stage CPT + SFT, or switch to Qwen3-4B:
python scripts/train_qlora.py --stage both --model unsloth/Qwen3-4B-bnb-4bit --export-gguf q4_k_m
```

## 3. Run Locally on CPU with Ollama & Benchmark

After downloading `outputs/.../gguf/` (`*.gguf` + `Modelfile`) back to your machine:

```bash
cd outputs/cement-expert/gguf
ollama create cement-expert -f Modelfile
```

Compare the base model vs. your fine-tuned model on the held-out benchmark:

```bash
.venv/bin/python scripts/eval_model.py --model qwen2.5:3b-instruct
.venv/bin/python scripts/eval_model.py --model cement-expert
```
