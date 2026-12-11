# Cement LLM Trainer

> **Note:** This is a personal **training and fine-tuning hobby project** exploring how far a compact, locally runnable **7B–8B** open-weight model can go in cement engineering when paired with deterministic chemistry and retrieval tools.

End-to-end toolkit for building math-verified cement engineering datasets, fine-tuning open-weight **8B** LLMs (**`Qwen3-8B` v7** via **2-stage Unsloth 4-bit QLoRA SFT + multi-task GRPO + GGUF `Q4_K_M`** for **Ollama**), and routing queries through deterministic `physics.py` chemistry, verified ASTM/BS EN standard tables, and BM25 textbook RAG.

- **Ollama Registry:** [`jwtiyar/cement-expert:v7`](https://ollama.com/jwtiyar/cement-expert:v7) (`Qwen3-8B`, `Q4_K_M`, `5.0 GB`)
- **Hugging Face GGUF:** [`jwtiyar/cement-expert-v7-gguf`](https://huggingface.co/jwtiyar/cement-expert-v7-gguf) (`cement-expert-v7-qwen3-8b.Q4_K_M.gguf` + `Modelfile`)

## How `v7` (`Qwen3-8B`) Behaves & Where It Shines

- **Technology stack:** `unsloth/Qwen3-8B-unsloth-bnb-4bit` trained in **2 stages** on Kaggle `GPU T4 x2` (Stage 1 multi-task SFT + Stage 2 multi-task GRPO with deterministic clinker-math, Lab-QC audit, and RAG grounding rewards), exported to **GGUF (`Q4_K_M`)** for **Ollama** (`jwtiyar/cement-expert:v7`), and paired with **`physics.py`** and **`cement_router.py`** (BM25 RAG + `STANDARDS_TABLE`).
- **Strongest parts (standalone `.gguf`):**
  - **Lab-QC anomaly detection (`84.0%` / `0.900 F1` vs `76.0%` on v6):** Catches **`100%` (`18/18`) of real lab anomalies** — strength inversions (`2D >= 28D`), impossible oxide mass balances, negative Bogue phases, and Blaine vs. `%R,80` contradictions — with `0` missed failures and `0` unclear verdicts. *(Treat a standalone `ANOMALY` flag as a "double-check this sample" alert: `4/7` clean records are still over-flagged, TNR `42.9%`.)*
  - **Tool-augmented chemistry (`100%` valid JSON, `100%` tool execution, `96.1%` field accuracy):** Reliably structures `physics.py` JSON calls for LSF, SM, AM, Bogue phases, liquid phase, and 4×4 raw-mix solving (now SFT-trained on `300` compact single-line `rawmix_solve` JSON examples).
  - **Grounded answers with inline `[1]`/`[2]` citations (`50.0%` grounded pass, `87.5%` accurate citations vs `37.5%` / `75.0%` on v6):** Sticks to pasted excerpts, lab reports, and handbook snippets more faithfully in plain chat and RAG apps.
  - **Stability & safety (`8/8`):** `0` `<think>` leaks and `0` repetition loops.
- **Where you should use `physics.py` + `cement_router.py`:**
  - Closed-book textbook/standards Q&A (**`100%` binary pass (`24/24`), `100%` chemical accuracy, `100%` no-hallucination with `v7_router`**) and exact Bogue/raw-mix math (a standalone 8B can still slip on mental 4-oxide `C2S` arithmetic).

## Important `v7` (`Qwen3-8B`) Usage Instructions

If you call `cement-expert:v7` directly via Ollama's HTTP API (instead of `scripts/cement_router.py`), follow these two rules:

1. **Always disable Qwen3 thinking mode (`"think": false`):**
   Ollama `0.40+` auto-enables Qwen3 reasoning blocks unless `"think": false` is sent in `/api/chat`. Without it, `message.content` can come back empty while tokens are spent inside `message.thinking`.
2. **Use constrained JSON decoding + higher token cap for tool extraction (`solve_rawmix` / `analyze_clinker`):**
   - Pass `"format": "json"` in the `/api/chat` payload so Ollama enforces valid JSON grammar token-by-token (preventing prose or markdown fences).
   - Set `num_predict: 1024` (not `512`) for 4-material `rawmix_solve` payloads (which can exceed 900 chars if pretty-printed).
   - Ask for **compact single-line JSON** in the system prompt to cut latency and avoid truncation.
   - *Impact on Suite 3 (`v7` Qwen3-8B):* with these settings `v7` holds **`100%` valid JSON (`20/20`)**, **`100%` tool execution (`20/20`)**, and **`96.1%` exact field accuracy (`173/180`)**.

```bash
# Quick Ollama API example for v7 (non-thinking + structured JSON tool extraction):
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "jwtiyar/cement-expert:v7",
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

## Run the GGUF in Kaggle/Colab (`llama-cpp-python`)

`messages` must be a **list of `{"role": ..., "content": ...}` dicts** — passing a plain string raises `UndefinedError: 'str object' has no attribute 'content'` (the auto-generated placeholder snippet on the Hub page is not a runnable example):

```python
# GPU notebook (Kaggle T4 / Colab): build llama-cpp-python with CUDA first
!CMAKE_ARGS="-DGGML_CUDA=on" pip install -q llama-cpp-python

from llama_cpp import Llama

llm = Llama.from_pretrained(
    repo_id="jwtiyar/cement-expert-v7-gguf",
    filename="cement-expert-v7-qwen3-8b.Q4_K_M.gguf",
    n_ctx=8192,
    n_gpu_layers=-1,  # offload all layers to GPU (CPU-only installs also run, just slower)
    verbose=False,
)

out = llm.create_chat_completion(
    messages=[
        {"role": "system", "content": "You are Cement Expert, a specialized AI assistant for cement chemistry, clinker manufacturing, kiln operations, grinding, standards (ASTM/EN), and laboratory quality control."},
        {"role": "user", "content": "What is the maximum C3A content for Type V cement according to ASTM C150?"},
    ],
    temperature=0.2,
    max_tokens=512,
)
print(out["choices"][0]["message"]["content"])
```

*Notes:* with the GGUF's embedded Qwen3 chat template a reply may open with a `<think> ... </think>` reasoning block — take the text after `</think>` (Ollama's `Modelfile` disables thinking automatically). For structured `physics.py`-style JSON extraction, add `response_format={"type": "json_object"}`.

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
│   ├── physics.py                          # FLS chemistry, 4×4 raw-mix solver, lab QC auditor
│   ├── corpus.py                           # Clean PDF/PPTX/TXT extractor, deduplicator, segmenter
│   └── sft_generator.py                    # Deterministic ChatML SFT + eval benchmark builder
├── scripts/
│   ├── extract_corpus.py                   # Builds data/cpt_corpus.jsonl + data/corpus_manifest.json
│   ├── ocr_handbooks.py                    # Resumable OCR for scanned Duda & Alsop PDFs
│   ├── build_sft_dataset.py                # Builds train/val SFT splits & eval_benchmark.jsonl
│   ├── generate_kb_sft.py                  # Generates grounded textbook Q&A pairs (kb_sft*.jsonl)
│   ├── build_v5_targeted_sft.py            # Generates v5 targeted ASTM/BS EN & diagnostic SFT pairs
│   ├── build_v7_dataset.py                # Builds multi-task v7 SFT (8,365 rows) + GRPO (550 prompts) datasets
│   ├── v7_grpo_rewards.py                  # Multi-task GRPO rewards (clinker math, Lab-QC audit, RAG grounding)
│   ├── train_qlora.py                      # Portable Unsloth QLoRA trainer + GGUF/Modelfile export
│   ├── ask_rag.py                          # BM25 textbook/standards RAG CLI over 45 docs
│   ├── cement_router.py                    # Unified router: physics.py + STANDARDS_TABLE + BM25 RAG + Ollama
│   ├── eval_model.py                       # Held-out Ollama benchmark evaluator (supports --router)
│   ├── eval_comprehensive.py               # 5-suite benchmark (v7_cement_8b, v7_router, v6_cement_8b, v6_router, v5, v4)
│   ├── eval_code_checks.py                 # Deterministic binary Pass/Fail checks for known failure modes
│   ├── build_error_discovery_data.py       # KMeans + 2D PCA trace clustering & diverse sampling
│   ├── error_discovery_server.py           # Zero-dependency HTTP server for Error Discovery UI
│   └── scan_failure_modes.py               # Depth scanner across all traces for 6 failure modes
├── notebooks/
│   ├── train_kaggle_v7_qwen3_8b.ipynb      # v7 Kaggle T4 x2 Stage 1 multi-task SFT notebook
│   ├── train_kaggle_v7_grpo_gguf.ipynb     # v7 Kaggle Stage 2 multi-task GRPO + Q4_K_M GGUF export
│   ├── train_kaggle_v6_qwen25_7b.ipynb     # v6 Kaggle T4 x2 Stage 1 SFT notebook (retired v6)
│   ├── train_colab_v6_qwen25_7b.ipynb      # v6 Colab Stage 1 SFT + Stage 2 GRPO notebook
│   └── export_v4_gguf_from_ckpt.ipynb      # Standalone GGUF Q4_K_M export helper
├── docs/OLLAMA_README.md                   # Ready-to-paste Ollama registry README (v7)
├── review_ui/                              # Trace review web UI (`server.py`, `index.html`)
├── error_discovery_data/                   # Error Discovery UI (`index.html`), annotations, taxonomy
└── tests/                                  # 30 pytest tests + UI smoke test (`smoke_review_ui.mjs`)
```

## 1. Quick Start (Local CPU)

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-local.txt -e .
.venv/bin/pytest -v
```

### Pull `v7` & Run the Unified Cement Router (`cement_router.py`)

Pull `v7` from Ollama (or download `cement-expert-v7-qwen3-8b.Q4_K_M.gguf` from [`jwtiyar/cement-expert-v7-gguf`](https://huggingface.co/jwtiyar/cement-expert-v7-gguf)):

```bash
ollama pull jwtiyar/cement-expert:v7
```

For production plant queries, `scripts/cement_router.py` pairs `jwtiyar/cement-expert:v7` in Ollama with three deterministic grounding layers (and automatically sets `"think": false`, `"format": "json"`, and `num_predict=1024` for raw-mix extraction):
1. **`physics.py`** — automatically detects oxide/fineness/strength parameters or raw-mix requests and computes exact LSF, SM, AM, Bogue phases, liquid content, and Lab-QC verdicts (`analyze_clinker`, `audit_lab_sample`, `solve_rawmix`).
2. **`STANDARDS_TABLE`** — injects verified specification limits verbatim for **ASTM C150**, **ASTM C595**, **ASTM C1157**, and **BS EN 197-1** so multi-column OCR tables are never misread.
3. **BM25 RAG (`ask_rag.py`)** — searches the 45-document corpus (`cpt_corpus.jsonl` + `kb_sft_v5.jsonl`) while filtering out synthetic tool-extract chunks.

```bash
# Single question (human-readable output):
.venv/bin/python scripts/cement_router.py --model jwtiyar/cement-expert:v7 \
  -q "According to BS EN 197-1, what are the clinker percentage limits for CEM I, CEM II/A, and CEM II/B cements?"

# Structured JSON output:
.venv/bin/python scripts/cement_router.py --model jwtiyar/cement-expert:v7 --json \
  -q "Audit this OPC lab record: CaO=63.6%, SiO2=20.4%, Al2O3=5.0%, Fe2O3=3.3%, MgO=2.2%, SO3=2.6%, LOI=1.5%, Blaine=3920 cm2/g, %R,80=1.4%, 2D=23.9 MPa, 28D=44.8 MPa."

# Interactive chat:
.venv/bin/python scripts/cement_router.py --model jwtiyar/cement-expert:v7
```

## 2. Corpus & Dataset Pipeline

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

### Build `v7` Multi-Task SFT & GRPO Datasets

```bash
.venv/bin/python scripts/build_v7_dataset.py
```

- **`data/sft_v7_train.jsonl`**: `8,365` rows — v5 KB/tool SFT (`6,427`) + clinker-math drills (`700`) + Lab-QC audits (`400`, with `60%` hard-negative clean `VALID` records) + grounded RAG with inline `[1]`/`[2]` citations and abstention (`450`, `80%` cited / `20%` abstain) + compact single-line `rawmix_solve` JSON (`300`) + identity (`88`).
- **`data/sft_v7_val.jsonl`**: `899` validation rows.
- **`data/grpo_v7_prompts.jsonl`**: `550` unseen GRPO prompts (`math=250`, `labqc=150`, `rag=150`) scored by `scripts/v7_grpo_rewards.py` (`v7_multitask_reward`).

## 3. GPU Training & Ollama Deployment (`v7`)

- **v7 Training (Kaggle `GPU T4 x2`):**
  - **Stage 1 (SFT):** `notebooks/train_kaggle_v7_qwen3_8b.ipynb` — multi-task SFT over `data/sft_v7_train.jsonl` (`8,365` rows), saving the `v7` SFT adapter.
  - **Stage 2 (GRPO + GGUF):** `notebooks/train_kaggle_v7_grpo_gguf.ipynb` — multi-task GRPO over `data/grpo_v7_prompts.jsonl` (`550` prompts) with `v7_multitask_reward` (clinker-math tolerance + Bogue `C3A`/`C2S` formula penalty, Lab-QC `+2.5` clean-`VALID` / `-3.0` false-positive rewards, RAG citation + abstention rewards), exported to `cement-expert-v7-qwen3-8b.Q4_K_M.gguf` + `Modelfile`.
  - `v6` (retired) & ablation notebooks: `notebooks/train_kaggle_v6_qwen3_8b.ipynb`, `notebooks/train_kaggle_v6_qwen25_7b.ipynb`, `notebooks/train_colab_v6_qwen25_7b.ipynb`.
- **CLI (RunPod / Modal / SSH GPU box):**

```bash
pip install -r requirements-gpu.txt
python scripts/train_qlora.py --stage sft --model unsloth/Qwen3-8B-unsloth-bnb-4bit --export-gguf q4_k_m
```

Register the exported GGUF locally in Ollama:

```bash
ollama create cement-expert:v7 -f Modelfile
```

## Changelog: What Improved Over `v6` → `v7`

`v6` has been retired and replaced by **`v7` (`Qwen3-8B`, `jwtiyar/cement-expert:v7`)**. Here is what changed and improved over `v6`:

- **Multi-task retraining:** Re-trained `Qwen3-8B` in 2 stages on Kaggle `GPU T4 x2`: Stage 1 multi-task SFT over `8,365` rows (clinker-math drills, Lab-QC audits with `60%` hard-negative clean records, grounded RAG with inline `[1]`/`[2]` citations and abstention, compact single-line `rawmix_solve` JSON, identity) and Stage 2 multi-task GRPO over `550` unseen prompts using `scripts/v7_grpo_rewards.py` (`v7_multitask_reward`).
- **Lab-QC anomaly detection (`Suite 4`):** Improved from **`76.0%` (`F1 0.842`, `TPR 0.889`) in `v6` → `84.0%` (`F1 0.900`, `TPR 1.000`) in `v7`** — every real lab anomaly caught (`18/18`, `0` false negatives, `0` unclear). *(TNR on clean records is unchanged at `42.9%` — treat a standalone `ANOMALY` flag as a "double-check this sample" alert.)*
- **Tool-augmented math (`Suite 3`):** Tool execution improved from **`95.0%` (`19/20`) → `100.0%` (`20/20`)** and exact field accuracy from **`92.8%` (`167/180`) → `96.1%` (`173/180`)**, holding `100%` valid JSON (`20/20`).
- **Standalone RAG grounding (`Suite 2`):** Grounded binary pass improved from **`37.5%` → `50.0%`** and judge-verified citation accuracy from **`75.0%` → `87.5%`** directly inside the `.gguf`. *(Abstention traps dipped to `3/4` standalone; `v7_router` holds `4/4`.)*
- **Router KB Q&A (`v7_router`, `Suite 1`):** Improved from **`95.8%` (`23/24`) → `100.0%` (`24/24`)** with `100%` chemical accuracy, completeness, and no-hallucination across all four topics and zero weaknesses, at `-40%` average CPU latency (`153.1s` → `91.8s`).
- **Router RAG (`v7_router`, `Suite 2`):** Grounded pass improved from **`50.0%` → `62.5%`**, accurate citations from **`50.0%` → `100.0%`**, holding `4/4` abstention traps.
- **Standalone 8-oxide Bogue fix:** `v7` no longer swaps `C3A`'s `Al2O3` coefficient (`2.650`, not `1.692`) in 8-oxide Bogue math, verified by `check_bogue_c3a_and_c2s_formula`. *(Mental 4-oxide `C2S` arithmetic can still slip — use `physics.py` for exact plant math.)*
- **Stability (`Suite 5`):** Held at **`8/8`** (`0` `<think>` leaks, `0` repetition loops).

## 4. 5-Suite Benchmark Results

Evaluated via `scripts/eval_comprehensive.py` across held-out KB Q&A (`Suite 1`, 24 pairs), RAG faithfulness & abstention (`Suite 2`, 12 tests), `physics.py` tool-augmented math (`Suite 3`, 20 cases), Lab-QC anomaly detection (`Suite 4`, 25 cases), and format/adversarial/long-context stability (`Suite 5`, 8 tests):

| Suite / Metric | `v4_cement_7b` (`Qwen2.5-7B`) | `v5_cement_7b` (`Qwen2.5-7B`) | `v6_qwen25_7b` (`Qwen2.5-7B`) | `v6_cement_8b` (`Qwen3-8B`) | `v6_router` (`router:v6`) | `v7_cement_8b` (`Qwen3-8B`) | `v7_router` (`router:v7`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Suite 1 — KB Q&A** | `2.00 / 5` *(legacy)* | `2.12 / 5` *(legacy)* | — | `0%` pass (`20.8%` chem acc) | `95.8%` pass (`100%` chem acc) | *not run (closed-book)* | **`100.0%` pass** (`24/24`, all topics `100%`) |
| **Suite 2 — Grounded Pass / Accurate Citations** | *legacy* | *legacy* | — | `37.5%` / `75.0%` | `50.0%` / `50.0%` | `50.0%` / `87.5%` | **`62.5%` / `100.0%`** |
| **Suite 2 — Abstention Traps** | `3 / 4` | `4 / 4` | — | **`4 / 4`** | **`4 / 4`** | `3 / 4` | **`4 / 4`** |
| **Suite 3 — Tool-Math (`physics.py`)** | `93.9%` (`13/20` exact) | `96.1%` (`15/20` exact) | `82.2%` (`15/20` exact) | `92.8%` (`16/20` exact, `100%` JSON) | *N/A (prose router)* | **`96.1%` (`15/20` exact, `100%` JSON, `100%` exec)** | *N/A (prose router)* |
| **Suite 4 — Lab-QC (closed-book)** | `76.0%` (`F1 0.872`) | `72.0%` (`F1 0.811`) | `60.0%` (`F1 0.643`) | `76.0%` (`F1 0.842`, `TPR 0.889`) | *Deterministic via `physics.py`* | **`84.0%` (`F1 0.900`, `TPR 1.000`)** | *Deterministic via `physics.py`* |
| **Suite 5 — Stability & Adversarial** | **`8 / 8`** | `6 / 8` (`0` leaks) | **`8 / 8`** (`0` leaks) | **`8 / 8`** (`0` leaks, `0` loops) | **`8 / 8`** (`0` leaks) | **`8 / 8`** (`0` leaks, `0` loops) | *not run (same weights as `v7_cement_8b`)* |

*(Suite 1 & Suite 2 were upgraded from 1–5 Likert rubrics to strict binary Pass/Fail judges for `v6`.)*

Run benchmarks and deterministic code checks:

```bash
# Held-out benchmark (standalone or via cement_router.py):
.venv/bin/python scripts/eval_model.py --model jwtiyar/cement-expert:v7 --timeout 300
.venv/bin/python scripts/eval_model.py --model jwtiyar/cement-expert:v7 --router --timeout 300

# Comprehensive 5-suite runner:
.venv/bin/python scripts/eval_comprehensive.py --models v7_cement_8b,v7_router --suites 1,2,3,4,5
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

- **License:** [Apache-2.0](LICENSE) (matching the base `Qwen3-8B` model).
- **Engineering Disclaimer:** This is an experimental hobby project. Model outputs are not a substitute for certified laboratory testing, ASTM/BS EN compliance sign-off, or professional plant engineering judgment.
- **Copyright Notice:** No copyrighted textbooks, standards PDFs, or proprietary plant datasets are distributed in this repository or in the published GGUF weights.
