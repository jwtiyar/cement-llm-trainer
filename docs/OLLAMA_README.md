# Cement Expert (`jwtiyar/cement-expert`)

Compact, locally runnable **7B–8B** open-weight LLM fine-tuned for **cement chemistry, Lab-QC anomaly detection, raw-mix JSON tool extraction, and ASTM/BS EN standards**, designed to work standalone or paired with deterministic `physics.py` + BM25 textbook RAG (`cement_router.py`).

- **GitHub (Code, Router & Benchmarks):** https://github.com/jwtiyar/cement-llm-trainer
- **Hugging Face (GGUF Weights):** https://huggingface.co/jwtiyar/cement-expert-v5-gguf

## Available Tags

| Tag | Base Model | Training | Size | Recommended Use |
| :--- | :--- | :--- | :---: | :--- |
| **`v6`** *(latest)* | `Qwen3-8B` | 2-stage SFT + GRPO (`physics.py` rewards) | `5.0 GB` | **Default** — best Lab-QC (`76%`, `F1 0.842`), `8/8` stability, `100%` JSON tool extraction |
| **`v5`** | `Qwen2.5-7B-Instruct` | 4-bit QLoRA SFT (targeted ASTM/EN) | `4.7 GB` | Previous release (`Qwen2.5` architecture) |

## Quick Start

```bash
ollama pull jwtiyar/cement-expert:v6
```

### Important `v6` (`Qwen3-8B`) Usage Rules

1. **Always pass `"think": false` in Ollama `/api/chat`:**
   Ollama `0.40+` auto-enables Qwen3 thinking blocks unless `"think": false` is set (otherwise `message.content` can return empty).
2. **Use `"format": "json"` + `num_predict: 1024` for tool extraction (`solve_rawmix` / `analyze_clinker`):**
   Constrained JSON decoding + `1024` token budget + compact single-line JSON instructions raises `v6` Suite 3 JSON validity from `75%` → **`100%` (`20/20`)**, field accuracy from `71.1%` → **`92.8%`**, and exact all-pass to **`16/20`**.

```bash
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

For full plant Q&A with exact Bogue/raw-mix math, verified ASTM/BS EN tables, and textbook RAG, use [`cement_router.py`](https://github.com/jwtiyar/cement-llm-trainer):

```bash
.venv/bin/python scripts/cement_router.py --model jwtiyar/cement-expert:v6 \
  -q "Audit this OPC lab record: CaO=63.6%, SiO2=20.4%, Al2O3=5.0%, Fe2O3=3.3%, MgO=2.2%, SO3=2.6%, LOI=1.5%, Blaine=3920 cm2/g, %R,80=1.4%, 2D=23.9 MPa, 28D=44.8 MPa."
```

## Changelog (`v5` → `v6`)

- **Base model & RL upgrade:** Moved from `Qwen2.5-7B-Instruct` SFT (`v5`) to **`Qwen3-8B` 2-stage SFT → GRPO** with deterministic `physics.py` chemistry rewards.
- **Lab-QC (`Suite 4`):** Improved from `72.0%` (`F1 0.811`) → **`76.0%` (`F1 0.842`, `TPR 0.889`, `0` unclear)**.
- **Stability & Adversarial (`Suite 5`):** Improved from `6/8` → **`8/8`** (`0` `<think>` leaks, `0` repetition loops).
- **Tool-Augmented Math (`Suite 3`):** Reached **`100%` valid JSON (`20/20`)**, **`92.8%` exact field accuracy (`167/180`)**, and **`16/20` exact all-pass** (beating `v5`'s `15/20` exact all-pass) with `"format": "json"` + `num_predict=1024`.
- **Router KB Q&A (`v6_router`):** **`91.7%` strict binary pass (`22/24`)**, **`100%` chemical accuracy**, **`100%` no-hallucination**.

## 5-Suite Benchmark Comparison

| Suite / Metric | `v4` (`Qwen2.5-7B`) | `v5` (`Qwen2.5-7B`) | `v6-qwen25` (`Qwen2.5-7B`) | `v6` (`Qwen3-8B`) | `v6_router` (`router:v6`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Suite 1 — KB Q&A** | `2.00 / 5` *(legacy)* | `2.12 / 5` *(legacy)* | — | `0%` pass (`20.8%` chem acc) | **`91.7%` pass** (`100%` chem acc) |
| **Suite 2 — Abstention Traps** | `3 / 4` | **`4 / 4`** | — | **`4 / 4`** | **`4 / 4`** |
| **Suite 3 — Tool-Math (`physics.py`)** | `93.9%` (`13/20` exact) | **`96.1%`** (`15/20` exact) | `82.2%` (`15/20` exact) | **`92.8%` (`16/20` exact, `100%` JSON)** | *N/A (prose router)* |
| **Suite 4 — Lab-QC (closed-book)** | `76.0%` (`F1 0.872`) | `72.0%` (`F1 0.811`) | `60.0%` (`F1 0.643`) | **`76.0%` (`F1 0.842`, `TPR 0.889`)** | *Deterministic via `physics.py`* |
| **Suite 5 — Stability & Adversarial** | **`8 / 8`** | `6 / 8` (`0` leaks) | **`8 / 8`** (`0` leaks) | **`8 / 8`** (`0` leaks, `0` loops) | **`8 / 8`** (`0` leaks) |

## Disclaimer

Experimental hobby project. Outputs are not a substitute for certified lab testing, ASTM/BS EN compliance sign-off, or professional plant engineering judgment.
