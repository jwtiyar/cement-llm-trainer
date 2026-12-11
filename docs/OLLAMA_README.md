# Cement Expert `v7` (`jwtiyar/cement-expert:v7`)

Compact, locally runnable **8B** open-weight LLM (`Qwen3-8B`, GGUF `Q4_K_M`, `5.0 GB`) fine-tuned for **cement chemistry, Lab-QC anomaly detection, raw-mix JSON tool extraction, grounded Q&A with inline citations, and ASTM/BS EN standards**, designed to work standalone or paired with deterministic `physics.py` + BM25 textbook RAG (`cement_router.py`).

- **Ollama Tag:** `jwtiyar/cement-expert:v7` (`Qwen3-8B`, `Q4_K_M`, `5.0 GB`)
- **GitHub (Code, Router & Benchmarks):** https://github.com/jwtiyar/cement-llm-trainer
- **Hugging Face (GGUF Weights):** https://huggingface.co/jwtiyar/cement-expert-v7-gguf (`cement-expert-v7-qwen3-8b.Q4_K_M.gguf`)

## Quick Start

```bash
ollama pull jwtiyar/cement-expert:v7
```

### What `v7` Does Best (Standalone)

- **Lab-QC audits:** Catches **`18/18` real lab anomalies (`100%` recall, `84.0%` accuracy, `F1 0.900`)** — strength inversions (`2D >= 28D`), impossible oxide mass balances, negative Bogue phases, Blaine vs. `%R,80` contradictions — with `0` unclear verdicts. *(Treat a standalone `ANOMALY` flag as a "double-check this sample" alert; `4/7` clean records are still over-flagged.)*
- **Raw-mix / clinker JSON extraction:** `100%` valid JSON, `100%` tool execution, `96.1%` exact field accuracy (SFT-trained on compact single-line JSON).
- **Grounded Q&A over pasted excerpts:** inline `[1]`/`[2]` citations with `87.5%` judge-verified accuracy (`50.0%` strictly grounded pass).
- **ASTM C150 / BS EN 197-1 essentials:** e.g. Type II `<= 8.0%` / Type V `<= 5.0%` C3A limits, CEM I/II clinker percentages.
- **Clean persona & stability:** `0` `<think>` leaks, `0` repetition loops, adversarial-resistant.

### Important `v7` (`Qwen3-8B`) Usage Rules

1. **Always pass `"think": false` in Ollama `/api/chat`:**
   Ollama `0.40+` auto-enables Qwen3 thinking blocks unless `"think": false` is set (otherwise `message.content` can return empty).
2. **Use `"format": "json"` + `num_predict: 1024` for tool extraction (`solve_rawmix` / `analyze_clinker`):**
   Constrained JSON decoding + `1024` token budget + compact single-line JSON keeps `v7` at **`100%` valid JSON (`20/20`)**, **`100%` tool execution (`20/20`)**, and **`96.1%` exact field accuracy (`173/180`)**.

```bash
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

For full plant Q&A with exact Bogue/raw-mix math, verified ASTM/BS EN tables, and textbook RAG, use [`cement_router.py`](https://github.com/jwtiyar/cement-llm-trainer):

```bash
.venv/bin/python scripts/cement_router.py --model jwtiyar/cement-expert:v7 \
  -q "Audit this OPC lab record: CaO=63.6%, SiO2=20.4%, Al2O3=5.0%, Fe2O3=3.3%, MgO=2.2%, SO3=2.6%, LOI=1.5%, Blaine=3920 cm2/g, %R,80=1.4%, 2D=23.9 MPa, 28D=44.8 MPa."
```

## Changelog: What Improved Over `v6` → `v7`

`v6` has been retired and replaced by **`v7` (`Qwen3-8B`)**:

- **Multi-task GRPO upgrade:** Re-trained with Stage 1 multi-task SFT (`8,365` rows) + Stage 2 multi-task GRPO (`550` prompts) using clinker-math, Lab-QC audit, and RAG grounding rewards.
- **Lab-QC (`Suite 4`):** Improved from `76.0%` (`F1 0.842`, `TPR 0.889`) → **`84.0%` (`F1 0.900`, `TPR 1.000` — `18/18` anomalies caught, `0` unclear)**.
- **Tool-Augmented Math (`Suite 3`):** Tool execution `95.0%` → **`100.0%` (`20/20`)**, exact field accuracy `92.8%` (`167/180`) → **`96.1%` (`173/180`)**, valid JSON held at **`100%`**.
- **Grounded RAG (`Suite 2`):** Grounded pass `37.5%` → **`50.0%`**, accurate citations `75.0%` → **`87.5%`**. *(Abstention `4/4` → `3/4` standalone; `v7_router` holds `4/4`.)*
- **8-oxide Bogue fix:** No longer swaps `C3A`'s `Al2O3` coefficient (`2.650`) in 8-oxide Bogue math. *(Use `physics.py` for exact 4-oxide plant math.)*
- **Router KB Q&A (`v7_router`):** **`100.0%` (`24/24`)** binary pass with zero weaknesses (v6: `95.8%`); router RAG accurate citations `50.0%` → **`100.0%`** at `-40%` latency.
- **Stability (`Suite 5`):** Held at **`8/8`** (`0` `<think>` leaks, `0` repetition loops).

## 5-Suite Benchmark Comparison (`v6` vs `v7`)

| Suite / Metric | `v6` *(retired, `Qwen3-8B`)* | `v6_router` (`router:v6`) | `v7` (`Qwen3-8B`) | `v7_router` (`router:v7`) |
| :--- | :---: | :---: | :---: | :---: |
| **Suite 1 — KB Q&A** | `0%` pass (`20.8%` chem acc) | `95.8%` pass (`100%` chem acc) | *not run (closed-book)* | **`100.0%` pass** (`24/24`, all topics `100%`) |
| **Suite 2 — Grounded Pass / Accurate Citations** | `37.5%` / `75.0%` | `50.0%` / `50.0%` | `50.0%` / `87.5%` | **`62.5%` / `100.0%`** |
| **Suite 2 — Abstention Traps** | **`4 / 4`** | **`4 / 4`** | `3 / 4` | **`4 / 4`** |
| **Suite 3 — Tool-Math (`physics.py`)** | `92.8%` (`16/20` exact, `100%` JSON) | *N/A (prose router)* | **`96.1%` (`15/20` exact, `100%` JSON, `100%` exec)** | *N/A (prose router)* |
| **Suite 4 — Lab-QC (closed-book)** | `76.0%` (`F1 0.842`, `TPR 0.889`) | *Deterministic via `physics.py`* | **`84.0%` (`F1 0.900`, `TPR 1.000`)** | *Deterministic via `physics.py`* |
| **Suite 5 — Stability & Adversarial** | **`8 / 8`** (`0` leaks, `0` loops) | **`8 / 8`** (`0` leaks) | **`8 / 8`** (`0` leaks, `0` loops) | *not run (same weights as `v7`)* |

## Disclaimer

Experimental hobby project. Outputs are not a substitute for certified lab testing, ASTM/BS EN compliance sign-off, or professional plant engineering judgment.
