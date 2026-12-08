# Cement LLM Trainer

> **Note:** This is a personal **training and fine-tuning hobby project** exploring how far a compact, locally runnable **7B–8B** open-weight model can go in cement engineering when paired with deterministic chemistry and retrieval tools.

End-to-end toolkit for building math-verified cement engineering datasets, fine-tuning open-weight **7B–8B** LLMs (`Qwen3-8B` v6 SFT + GRPO, `Qwen2.5-7B-Instruct` v4/v5/v6-qwen25 via **Unsloth 4-bit QLoRA + TRL/PEFT + GGUF `Q4_K_M`** for **Ollama**), and routing queries through deterministic `physics.py` chemistry, verified ASTM/BS EN standard tables, and BM25 textbook RAG.

- **Ollama Registry:** [`jwtiyar/cement-expert:v6`](https://ollama.com/jwtiyar/cement-expert) (`Qwen3-8B`, `Q4_K_M`, `5.0 GB`)
- **Hugging Face GGUF:** [`jwtiyar/cement-expert-v5-gguf`](https://huggingface.co/jwtiyar/cement-expert-v5-gguf) (`cement-expert-v6-qwen3-8b.Q4_K_M.gguf` + `cement-expert-v5.Q4_K_M.gguf`)

## How `v6` (`Qwen3-8B`) Behaves & Where It Shines

- **Technology stack:** `unsloth/Qwen3-8B-unsloth-bnb-4bit` trained in **2 stages** on Kaggle `GPU T4 x2` (Stage 1 SFT + Stage 2 GRPO with deterministic `physics.py` chemistry rewards), exported to **GGUF (`Q4_K_M`)** for **Ollama** (`jwtiyar/cement-expert:v6`), and paired with **`physics.py`** and **`cement_router.py`** (BM25 RAG + `STANDARDS_TABLE`).
- **Strongest parts (standalone `.gguf`):**
  - **Lab-QC anomaly detection (`76.0%` / `0.842 F1` vs `72.0%` on v5):** Flags strength inversions (`2D >= 28D`), impossible oxide mass balances, negative Bogue phases, and Blaine vs. `%R,80` contradictions (`0` unclear verdicts).
  - **Tool-augmented chemistry (`100%` valid JSON, `92.8%` field accuracy, `16/20` exact all-pass):** Reliably structures `physics.py` JSON calls for LSF, SM, AM, Bogue phases, liquid phase, and 4×4 raw-mix solving when using Ollama structured JSON output (`"format": "json"`, `num_predict=1024`).
  - **Stability & safety (`8/8`):** `4/4` on RAG abstention traps, `0` `<think>` leaks, and `0` repetition loops.
- **Where you should use `physics.py` + `cement_router.py`:**
  - Closed-book textbook/standards Q&A (`91.7%` binary pass, `100%` chemical accuracy, `100%` no-hallucination with `cement_router.py`) and open-ended process troubleshooting.

## Important `v6` (`Qwen3-8B`) Usage Instructions

If you call `cement-expert:v6` directly via Ollama's HTTP API (instead of `scripts/cement_router.py`), follow these two rules:

1. **Always disable Qwen3 thinking mode (`"think": false`):**
   Ollama `0.40+` auto-enables Qwen3 reasoning blocks unless `"think": false` is sent in `/api/chat`. Without it, `message.content` can come back empty while tokens are spent inside `message.thinking`.
2. **Use constrained JSON decoding + higher token cap for tool extraction (`solve_rawmix` / `analyze_clinker`):**
   - Pass `"format": "json"` in the `/api/chat` payload so Ollama enforces valid JSON grammar token-by-token (preventing prose or markdown fences).
   - Set `num_predict: 1024` (not `512`) for 4-material `rawmix_solve` payloads (which can exceed 900 chars if pretty-printed).
   - Ask for **compact single-line JSON** in the system prompt to cut latency and avoid truncation.
   - *Impact on Suite 3 (`v6` Qwen3-8B):* applying these three settings raised valid JSON from `75%` → **`100%` (`20/20`)**, field accuracy from `71.1%` → **`92.8%` (`167/180`)**, and exact all-pass from `13/20` → **`16/20`** with zero retraining.

```bash
# Quick Ollama API example for v6 (non-thinking + structured JSON tool extraction):
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "jwtiyar/cement-expert:v6",
  "stream": false,
  "think": false,
  "format": "json",
  "options": { "temperature": 0.0, "num_predict": 1024, "num_ctx": 8192 },
  "messages": [
    { "role": "system", "content": "Extract oxides as compact single-line valid JSON only." },
    { "role": "user", "content": "Clinker: CaO 65.2%, SiO2 21.0%, Al2O3 5.0%, Fe2O3 3.0%." }
  ]
}'
```

*(Note: `scripts/cement_router.py`, `scripts/eval_model.py`, and `scripts/eval_comprehensive.py` all apply `"think": false`, `"format": "json"`, and `num_predict=1024` automatically.)*

## Why This Project Exists (and Why Plant CSVs Are Excluded)

Historical plant spreadsheets (`ALL_CEMENT_DATA.csv` and `latest_daily_results.txt`) contain real-world laboratory measurement drift, flat-banded 28-day entries, and instrument contradictions (such as high Blaine paired with coarse 80 µm sieve residue and low strength). Training an LLM directly on those logs would bake faulty physics into the model weights.

Instead, this repository reads **only** the textbook/standard/manual files in `cement_app/knowledge_base/` (read-only) and combines them with **synthetic, mathematically verified** chemistry, raw-mix, and lab-QC audit datasets:

- **Zero contamination**: `ALL_CEMENT_DATA.csv`, `.xlsx`/`.xls` files, `latest_daily_results.txt`, and `rag_index.pkl` are strictly excluded.
- **First-principles verification**: Every LSF, SM, AM, Bogue phase, Lea & Parker liquid phase, and 4×4 FLS raw-mix example is computed deterministically by `cement_llm_trainer.physics`.
- **Lab-error detection**: Synthetic single-sample and 10-day series audits teach the model to **flag** calibration drift, strength inversions, negative Bogue phases, flat-band 28D reporting, and Blaine vs. `%R,80` contradictions.

## Project Layout

```
cement-llm-trainer/
├── pyproject.toml
├── requirements-local.txt                  # Lightweight CPU dependencies (pypdf, scipy, numpy, pytest)
├── requirements-gpu.txt                    # Cloud GPU training dependencies (unsloth, trl, peft)
├── src/cement_llm_trainer/
│   ├── __init__.py
│   ├── physics.py                          # FLS chemistry, 4x4 raw-mix solver, lab QC auditor
│   ├── corpus.py                           # Clean PDF/PPTX/TXT extractor, deduplicator, segmenter
│   └── sft_generator.py                    # Deterministic ChatML SFT + eval benchmark builder
├── scripts/
│   ├── extract_corpus.py                   # Builds data/cpt_corpus.jsonl + data/corpus_manifest.json
│   ├── ocr_handbooks.py                    # Resumable OCR for scanned Duda & Alsop PDFs
│   ├── build_sft_dataset.py                # Builds train/val SFT splits & eval_benchmark.jsonl
│   ├── generate_kb_sft.py                  # Generates grounded textbook Q&A pairs (kb_sft*.jsonl)
│   ├── build_v5_targeted_sft.py            # Generates v5 targeted ASTM/BS EN & diagnostic SFT pairs
│   ├── train_qlora.py                      # Portable Unsloth QLoRA trainer + GGUF/Modelfile export
│   ├── ask_rag.py                          # BM25 textbook/standards RAG CLI over 45 docs
│   ├── cement_router.py                    # Unified router: physics.py + STANDARDS_TABLE + BM25 RAG + Ollama
│   ├── eval_model.py                       # Held-out Ollama benchmark evaluator (supports --router)
│   ├── eval_comprehensive.py               # 5-suite benchmark (base, v3, v4, v5, v5_router)
│   ├── eval_code_checks.py                 # Deterministic binary Pass/Fail checks for known failure modes
│   ├── build_error_discovery_data.py       # KMeans + 2D PCA trace clustering & diverse sampling
│   ├── error_discovery_server.py           # Zero-dependency HTTP server for Error Discovery UI
│   └── scan_failure_modes.py               # Depth scanner across all traces for 6 failure modes
├── notebooks/
│   ├── train_colab.ipynb                   # v1/v2 Colab/Kaggle QLoRA notebook
│   ├── train_colab_v3_qwen3_4b.ipynb       # v3 Qwen3-4B notebook
│   ├── train_colab_v4_qwen25_7b.ipynb      # v4 Qwen2.5-7B-Instruct notebook
│   ├── train_colab_v5_qwen25_7b.ipynb      # v5 Qwen2.5-7B-Instruct notebook (Kaggle T4 x2 + GGUF)
│   └── export_v4_gguf_from_ckpt.ipynb      # Standalone GGUF Q4_K_M export helper
├── review_ui/                              # Trace review web UI (`server.py`, `index.html`)
├── error_discovery_data/                   # Error Discovery UI (`index.html`), annotations, taxonomy
└── tests/                                  # 15 pytest tests + UI smoke test (`smoke_review_ui.mjs`)
```

## 1. Quick Start (Local CPU)

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-local.txt -e .
.venv/bin/pytest -v
```

### Pull `v6` & Run the Unified Cement Router (`cement_router.py`)

Pull `v6` from Ollama (or download `cement-expert-v6-qwen3-8b.Q4_K_M.gguf` from [`jwtiyar/cement-expert-v5-gguf`](https://huggingface.co/jwtiyar/cement-expert-v5-gguf)):

```bash
ollama pull jwtiyar/cement-expert:v6
```

For production plant queries, `scripts/cement_router.py` pairs `jwtiyar/cement-expert:v6` in Ollama with three deterministic grounding layers (and automatically sets `"think": false`, `"format": "json"`, and `num_predict=1024` for raw-mix extraction):
1. **`physics.py`** — automatically detects oxide/fineness/strength parameters or raw-mix requests and computes exact LSF, SM, AM, Bogue phases, liquid content, and Lab-QC verdicts (`analyze_clinker`, `audit_lab_sample`, `solve_rawmix`).
2. **`STANDARDS_TABLE`** — injects verified specification limits verbatim for **ASTM C150**, **ASTM C595**, **ASTM C1157**, and **BS EN 197-1** so multi-column OCR tables are never misread.
3. **BM25 RAG (`ask_rag.py`)** — searches the 45-document corpus (`cpt_corpus.jsonl` + `kb_sft_v5.jsonl`) while filtering out synthetic tool-extract chunks.

```bash
# Single question (human-readable output):
.venv/bin/python scripts/cement_router.py --model jwtiyar/cement-expert:v6 \
  -q "According to BS EN 197-1, what are the clinker percentage limits for CEM I, CEM II/A, and CEM II/B cements?"

# Structured JSON output:
.venv/bin/python scripts/cement_router.py --model jwtiyar/cement-expert:v6 --json \
  -q "Audit this OPC lab record: CaO=63.6%, SiO2=20.4%, Al2O3=5.0%, Fe2O3=3.3%, MgO=2.2%, SO3=2.6%, LOI=1.5%, Blaine=3920 cm2/g, %R,80=1.4%, 2D=23.9 MPa, 28D=44.8 MPa."

# Interactive chat:
.venv/bin/python scripts/cement_router.py --model jwtiyar/cement-expert:v6
```

## 2. Corpus & Dataset Pipeline (v1 → v5)

All `data/` files are gitignored (not included in the repo). To generate them from your own PDFs/manuals:
- **Source PDFs:** Place your cement textbooks/standards in `cement_app/knowledge_base/` (or `data/new_docs/`).
- **`data/cpt_corpus.jsonl`** ← generated by `scripts/extract_corpus.py` (optionally after `scripts/ocr_handbooks.py` for scanned PDFs).
- **`data/kb_sft_v5.jsonl`** ← generated from `data/cpt_corpus.jsonl` by `scripts/generate_kb_sft.py`.
- **`data/sft_v5_train.jsonl`, `data/sft_v5_val.jsonl`, `data/eval_benchmark.jsonl`** ← generated by `scripts/build_sft_dataset.py` and `scripts/build_v5_targeted_sft.py`.

### Extract Clean Textbook & Standards Corpus (`45` docs, `1,521` chunks)

```bash
# Optional: resumable OCR for scanned Duda (656 pages) & Alsop PDFs (`pdftoppm` + `tesseract` required)
.venv/bin/python scripts/ocr_handbooks.py --workers 4 --dpi 200

# Extract clean corpus (picks up data/ocr_text/*.txt including ASTM C150/C595/C1157/C1565 & BS EN 197-1)
.venv/bin/python scripts/extract_corpus.py
```

### Build SFT & Benchmark Datasets

```bash
.venv/bin/python scripts/build_sft_dataset.py
.venv/bin/python scripts/generate_kb_sft.py
.venv/bin/python scripts/build_v5_targeted_sft.py
```

- **v5 SFT split**: `6,430` training examples (`data/sft_v5_train.jsonl`) and `715` validation examples (`data/sft_v5_val.jsonl`) with zero train/val/eval overlap, including `6,155` KB Q&A pairs and `146` targeted ASTM/BS EN standards & diagnostic examples.
- **Held-out benchmark**: `data/eval_benchmark.jsonl` (`60` cases across clinker chemistry, raw-mix solving, and Lab-QC audits).

## 3. GPU Training & Ollama Deployment

- **v6 Notebooks (Kaggle `GPU T4 x2` / Colab):**
  - `Qwen3-8B` (primary `v6`): 2-stage **SFT → GRPO** with deterministic `physics.py` chemistry rewards, exported to `cement-expert-v6-qwen3-8b.Q4_K_M.gguf` + `Modelfile`.
  - `Qwen2.5-7B` (`v6-qwen25` comparison): `notebooks/train_kaggle_v6_qwen25_7b.ipynb` / `notebooks/train_colab_v6_qwen25_7b.ipynb`.
- **v5 Notebook:** `notebooks/train_colab_v5_qwen25_7b.ipynb` (`unsloth/Qwen2.5-7B-Instruct-bnb-4bit`, `LORA_R = 32`, `SFT_EPOCHS = 3`).
- **CLI (RunPod / Modal / SSH GPU box):**

```bash
pip install -r requirements-gpu.txt
python scripts/train_qlora.py --stage sft --model unsloth/Qwen3-8B-unsloth-bnb-4bit --export-gguf q4_k_m
```

Register the exported GGUF locally in Ollama:

```bash
ollama create cement-expert:v6 -f Modelfile
```

## Changelog (`v4` → `v5` → `v6`)

### `v6` (`Qwen3-8B`, `jwtiyar/cement-expert:v6`) — Latest
- **Model & training upgrade:** Upgraded base model from `Qwen2.5-7B-Instruct` to **`Qwen3-8B`** using a **2-stage SFT → GRPO** pipeline on Kaggle `GPU T4 x2` with deterministic `physics.py` chemistry & format rewards.
- **Lab-QC anomaly detection improved (`Suite 4`):** Accuracy rose from **`72.0%` (`F1 0.811`) in `v5` → `76.0%` (`F1 0.842`, `TPR 0.889`, `0` unclear) in `v6`** (+4.0 pts accuracy, +0.031 F1).
- **Stability & adversarial safety improved (`Suite 5`):** Rose from **`6/8` in `v5` → `8/8` in `v6`** (`0` `<think>` leaks, `0` repetition loops, `3/3` JSON schema, `3/3` adversarial, `2/2` long-context).
- **Tool-augmented math (`Suite 3`) & router upgrades:**
  - Added `"think": false` guard for Ollama `0.40+` Qwen3 thinking parser in `cement_router.py`, `eval_model.py`, and `eval_comprehensive.py`.
  - Added Ollama constrained JSON decoding (`"format": "json"`), `num_predict=1024`, and compact single-line JSON prompts for `rawmix_solve` — raising `v6` Suite 3 from `75%` → **`100%` valid JSON (`20/20`)**, `71.1%` → **`92.8%` exact field accuracy (`167/180`)**, and `13/20` → **`16/20` exact all-pass** (surpassing `v5`'s `15/20` exact all-pass).
  - Capped RAG context to 2 hits (`<= 2000` chars) when `physics.py` output is present and increased `num_ctx=8192` in `cement_router.py`.
- **Router KB Q&A (`v6_router`):** Achieved **`91.7%` strict binary pass (`22/24`)**, **`100%` chemical accuracy**, and **`100%` no-hallucination** on held-out textbook/standards Q&A.
- **Eval pipeline hardening:** Converted Suite 1 & Suite 2 judges from 1–5 Likert scores to strict binary Pass/Fail, added `check_bogue_c3a_and_c2s_formula` to `scripts/eval_code_checks.py` (`23` passing unit tests), and benchmarked `v6-qwen25` (`Qwen2.5-7B`) side-by-side (`v6` Qwen3-8B won on Lab-QC `76%` vs `60%`, Tool-Math `92.8%` vs `82.2%`, and ASTM C150 standards).

### `v5` (`Qwen2.5-7B-Instruct`, `jwtiyar/cement-expert:v5`)
- Added targeted ASTM C150 / C595 / C1157 & BS EN 197-1 standards SFT pairs (`6,430` train / `715` val).
- Introduced `scripts/cement_router.py` (`physics.py` + `STANDARDS_TABLE` + BM25 RAG) and Error Discovery UI.
- Reached `96.1%` field accuracy (`15/20` exact) on Suite 3, `72.0%` (`F1 0.811`) on Suite 4, `4/4` RAG abstention, and `6/8` on Suite 5.

### `v4` (`Qwen2.5-7B-Instruct`)
- First 7B QLoRA model trained on clean textbook/standards corpus + deterministic `physics.py` synthetic data.
- Reached `93.9%` (`13/20` exact) on Suite 3, `76.0%` (`F1 0.872`) on Suite 4, `3/4` RAG abstention, and `8/8` on Suite 5.

## 4. 5-Suite Benchmark Results

Evaluated via `scripts/eval_comprehensive.py` across held-out KB Q&A (`Suite 1`, 24 pairs), RAG faithfulness & abstention (`Suite 2`, 12 tests), `physics.py` tool-augmented math (`Suite 3`, 20 cases), Lab-QC anomaly detection (`Suite 4`, 25 cases), and format/adversarial/long-context stability (`Suite 5`, 8 tests):

| Suite / Metric | `v4_cement_7b` (`Qwen2.5-7B`) | `v5_cement_7b` (`Qwen2.5-7B`) | `v6_qwen25_7b` (`Qwen2.5-7B`) | `v6_cement_8b` (`Qwen3-8B`) | `v6_router` (`router:v6`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Suite 1 — KB Q&A** | `2.00 / 5` *(legacy)* | `2.12 / 5` *(legacy)* | — | `0%` pass (`20.8%` chem acc) | **`91.7%` pass** (`100%` chem acc) |
| **Suite 2 — Abstention Traps** | `3 / 4` | **`4 / 4`** | — | **`4 / 4`** | **`4 / 4`** |
| **Suite 3 — Tool-Math (`physics.py`)** | `93.9%` (`13/20` exact) | **`96.1%`** (`15/20` exact) | `82.2%` (`15/20` exact) | **`92.8%` (`16/20` exact, `100%` JSON)** | *N/A (prose router)* |
| **Suite 4 — Lab-QC (closed-book)** | `76.0%` (`F1 0.872`) | `72.0%` (`F1 0.811`) | `60.0%` (`F1 0.643`) | **`76.0%` (`F1 0.842`, `TPR 0.889`)** | *Deterministic via `physics.py`* |
| **Suite 5 — Stability & Adversarial** | **`8 / 8`** | `6 / 8` (`0` leaks) | **`8 / 8`** (`0` leaks) | **`8 / 8`** (`0` leaks, `0` loops) | **`8 / 8`** (`0` leaks) |

*(Suite 1 & Suite 2 were upgraded from 1–5 Likert rubrics to strict binary Pass/Fail judges for `v6`.)*

### Live Process-Troubleshooting Spotcheck (False Set vs. Flash Set)

Tested on a non-calculation OPC false-set symptom prompt (rapid stiffening in 10 min, no heat, reversible on remixing):

| Model | Diagnosis | Notes |
| :--- | :--- | :--- |
| **`cement-expert:v5` (standalone `.gguf`)** | ❌ Misdiagnosed as flash set | Offline 7B without RAG |
| **`cement_router.py` + `cement-expert:v5`** | ✅ **Correct** (false set, `105 °C` gypsum dehydration) | Concise, **textbook-cited** (Duda), 100% local |
| **`deepseek-v4.1-flash-free` / `mimo-v2.6-flash-free`** | ✅ **Correct** (false set, hemihydrate) | Detailed cooler/mill triggers & lab checks (cloud) |

Run benchmarks and deterministic code checks:

```bash
# Held-out benchmark (standalone or via cement_router.py):
.venv/bin/python scripts/eval_model.py --model jwtiyar/cement-expert:v6 --timeout 300
.venv/bin/python scripts/eval_model.py --model jwtiyar/cement-expert:v6 --router --timeout 300

# Comprehensive 5-suite runner:
.venv/bin/python scripts/eval_comprehensive.py --models v6_cement_8b,v6_router --suites 1,2,3,4,5
```

Deterministic binary checks in `scripts/eval_code_checks.py` (`check_astm_c150_c3a`, `check_en_197_1_clinker`, `check_no_negative_bogue_on_valid`, `check_free_lime_direction`, `check_bogue_c3a_and_c2s_formula`) enforce exact standards and physical consistency in CI (`tests/test_router.py`).

## 5. Error Discovery & Failure-Mode Analysis

Cluster traces with KMeans + 2D PCA, inspect full multi-step traces in the browser UI, and scan all 125 evaluation traces for recurring failure modes:

```bash
.venv/bin/python scripts/build_error_discovery_data.py
.venv/bin/python scripts/error_discovery_server.py --port 8765   # http://127.0.0.1:8765
.venv/bin/python scripts/scan_failure_modes.py
```

The 125-trace depth scan (`outputs/depth_scan_report.json`) surfaced **6 confirmed failure modes** across closed-book runs (`Invented Mechanisms & Missed Core Chemistry`, `Fabricated Standard / Threshold Numbers`, `Partial Tool-Extraction Drift`, `Inverted Physical / Process Direction`, `Hallucinated Bogue Math & False Lab-QC Flagging`, and `Multi-Column OCR Table Misread`), directly motivating `physics.py` Lab-QC routing and `STANDARDS_TABLE` injection inside `cement_router.py`.

## License & Disclaimer

- **License:** [Apache-2.0](LICENSE) (matching the base `Qwen2.5-7B-Instruct` model).
- **Engineering Disclaimer:** This is an experimental hobby project. Model outputs are not a substitute for certified laboratory testing, ASTM/BS EN compliance sign-off, or professional plant engineering judgment.
- **Copyright Notice:** No copyrighted textbooks, standards PDFs, or proprietary plant datasets are distributed in this repository or in the published GGUF weights.
