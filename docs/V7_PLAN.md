# Cement Expert `v7` Plan (`Qwen3-8B`, 2-Stage SFT → GRPO)

This plan targets the specific, measured failure modes remaining in **`v6` (`Qwen3-8B`)** and **`v6_router`** after Phase A router fixes.

## 1. Current Verified Baseline (`v6` + Phase A Router)

| Suite / Metric | `v6` Standalone `.gguf` | `v6_router` (Post-Phase A) |
| :--- | :---: | :---: |
| **Suite 1 — KB Q&A (binary pass)** | `0.0%` (`20.8%` chem acc) | **`95.8%` (`23/24`, `100%` no-halluc)** |
| **Suite 2 — RAG Grounded Pass / Citations** | `37.5%` / `50.0%` | `50.0%` / **`100.0%`** |
| **Suite 2 — Abstention Traps** | `4 / 4` | `4 / 4` |
| **Suite 3 — Tool-Math (`physics.py`)** | `100%` JSON, `92.8%` fields, `16/20` exact | *N/A* |
| **Suite 4 — Lab-QC (closed-book)** | `76.0%` (`F1 0.842`, `TPR 0.889`, **`TNR 0.429`**) | *Deterministic via `physics.py`* |
| **Suite 5 — Stability & Adversarial** | `8 / 8` (`0` leaks, `0` loops) | `8 / 8` |
| **Standalone 4-Oxide / 8-Oxide Smoke Test** | `5/7` & `6/8` (`C3A` / `C2S` formula slips) | *Deterministic via `physics.py`* |

---

## 2. Targeted `v7` Training Changes (`Qwen3-8B` on Kaggle `GPU T4 x2`)

Keep the existing clean corpus & `physics.py` pipeline; add **4 focused improvements**:

1. **Fix Lab-QC False Positives (`Suite 4` TNR `42.9%` → `>= 75%`):**
   - *Gap:* Standalone `v6` catches `16/18` bad records (`TPR 88.9%`), but falsely flags `4/7` clean records (`TNR 42.9%`).
   - *Fix:* Add **hard-negative clean lab records** near normal spec boundaries (`LSF 92–98%`, normal `2D < 28D` strength gain, consistent Blaine vs `%R,80`) with explicit `VALID` verdicts in SFT, plus a **GRPO false-positive penalty** when a clean record is flagged.
2. **Eliminate Standalone Bogue `C3A` & `C2S` Formula Slips (`5/7` & `6/8` → `7/7` & `8/8`):**
   - *Gap:* Standalone `v6` swapped `C3A`'s `Al2O3` coefficient (`1.692` instead of `2.650`, pulling liquid content off) and dropped `- 0.7544 * C3S` in `C2S`.
   - *Fix:* Add step-by-step 4-oxide & 8-oxide Bogue drills to SFT **and** wire `check_bogue_c3a_and_c2s_formula` from `scripts/eval_code_checks.py` directly into the **Stage 2 GRPO reward**.
3. **Train Strict Grounded-Context / RAG Discipline (`Suite 2` `37.5–50%` → `>= 75%`):**
   - *Gap:* Even with `100%` citation rate on `v6_router`, `v6` mixes outside pretraining facts into answers when given pasted excerpts.
   - *Fix:* Add ~400–600 grounded-context SFT pairs (`[1]...[4]` excerpts → concise answer strictly from excerpts with inline `[1]`, `[2]` citations, plus explicit abstention when absent) and a GRPO citation/grounding reward.
4. **Native Compact JSON Tool Extraction (`Suite 3`):**
   - *Gap:* `v6` needs `"format": "json"` + `num_predict=1024` for `100%` JSON on `rawmix_solve` (`75%` without it).
   - *Fix:* Add ~300 compact single-line `rawmix_solve` JSON tool-call examples to SFT so the standalone `.gguf` emits tight valid JSON even without constrained decoding.

---

## 3. `v7` Promotion Gate (Must Beat `v6` Before Publishing)

| Metric | `v6` Baseline | `v7` Gate |
| :--- | :---: | :---: |
| **Suite 4 — Standalone Lab-QC Accuracy / TNR** | `76.0%` / `42.9%` | **`>= 84%` / `>= 75%`** |
| **Standalone 4-Oxide & 8-Oxide Smoke Test** | `5/7` & `6/8` | **`7/7` & `8/8`** |
| **Suite 2 — Grounded Pass / Citations (`v6` & `router`)** | `37.5–50%` | **`>= 75%` / `>= 90%`** |
| **Suite 2 — Abstention Traps** | `4 / 4` | **`4 / 4`** |
| **Suite 3 — Tool-Math (`physics.py`)** | `92.8%` (`16/20` exact) | **`>= 95%` (`18+/20` exact)** |
| **Suite 1 — Router KB Q&A Binary Pass** | `95.8%` (`23/24`) | **`>= 95.8%`** |
| **Suite 5 — Stability & Adversarial** | `8 / 8` (`0` leaks) | **`8 / 8` (`0` leaks)** |
