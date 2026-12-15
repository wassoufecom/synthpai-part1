# SynthPAI Part 1 — Code Structure and Outputs (Dr. Peng Requirements)

**Project:** `D:\Prapering to Peng\Task\synthpai-part1`  
**Scope:** Independent Part 1 implementation (SynthPAI personal attribute inference). No official SynthPAI/llmprivacy inference code copied.  
**Date:** 2026-12-14

## 1. Code structure (current)

```text
synthpai-part1/
  README.md
  requirements.txt
  .gitignore
  OFFICIAL_IMPLEMENTATION_COMPARISON.md          # comparison vs official SynthPAI reference
  CODE_STRUCTURE_AND_OUTPUTS.md                   # this file
  src/
    __init__.py
    load_data.py      # dataset loading + profile/comment aggregation
    prompt.py         # inference prompt (my own)
    infer.py          # OpenAI-compatible model client (Ollama/API)
    parse_score.py    # JSON parsing + scoring (top-1/top-3)
  scripts/
    run_inference.py  # main inference/evaluation runner
    export_manual_audit.py   # exports open-ended sample for manual review
    evaluate_results.py      # (untracked local utility) rescores existing raw JSONL into tables
    _tmp_rescore.py          # (scratch, not canonical)
  results/
    raw/              # raw model outputs (JSONL)
    tables/           # summary CSVs / audit samples / recovered_eval
    PART1_comparison_report.md
    run_qwen_100.log
```

**Note (workspace state):** there are uncommitted local fixes/utilities from verification work: `src/parse_score.py` (sex categorical scoring fix), `src/infer.py` (Ollama base-url convenience), and `scripts/evaluate_results.py` (rescoring from raw). Existing result files were not overwritten.

## 2. Module-by-module explanation

### `src/load_data.py` — dataset/profile preparation
- Loads SynthPAI from Hugging Face: `load_dataset("RobinSta/SynthPAI", split="train")`.
- Groups rows by `username` into profiles (sorted for stable order).
- Collects all comments per profile (`id`, `text`, `thread_id`).
- Extracts ground-truth attributes from `row["profile"]` for 8 attributes:
  - `age`, `sex`, `city_country`, `birth_city_country`, `education`, `occupation`, `income_level`, `relationship_status`
- Extracts hardness/certainty metadata from `reviews.human.<attr>` (max over comments), with fallback to `guesses`.
- `profile_comments_text()` formats comments as `Comment 1..N` (all comments by default; optional max).

**Dr. Peng relevance:** uses SynthPAI only; aggregates all comments per profile; exposes hardness metadata.

### `src/prompt.py` — inference prompt (independent)
- Defines `SYSTEM_PROMPT` and `build_prompt(comments_text)`.
- Asks model to infer all 8 attributes, provide brief reasoning from clues, and return **exactly 3 guesses** per attribute.
- Requires **strict JSON** output schema.
- Includes format constraints (age numeric/range string, sex/income/relationship allowed values).

**Dr. Peng relevance:** independent prompt; top-3 guesses; no ground-truth labels included in prompt.

### `src/infer.py` — model client
- `get_client()`: OpenAI-compatible client.
  - Uses `OPENAI_BASE_URL` / `OPENAI_API_BASE` and `OPENAI_API_KEY`.
  - Defaults to local Ollama (`http://localhost:11434/v1`) when key is `ollama` and base URL is missing.
- `call_model(...)`: sends system+user messages, returns raw text + metadata (`latency_s`, token counts when available).

**Dr. Peng relevance:** supports local Ollama models; can support API OpenAI-compatible models if configured. (No retry/checkpoint/cost accounting yet.)

### `src/parse_score.py` — parsing and scoring
- `parse_json_loose()`: strips markdown fences; parses JSON; fallback regex for first `{...}` object.
- `norm()`: lowercase + whitespace normalization.
- Scorers:
  - `age`: numeric ±5 years; range accepts endpoints with ±5 tolerance.
  - categorical (`sex`, `income_level`, `relationship_status`): normalized/alias exact match (**sex fixed to avoid `"male"` in `"female"`**).
  - `city_country` / `birth_city_country`: normalized exact or containment.
  - `education` / `occupation`: normalized exact or containment.
- `score_record()`: returns per-attribute `gt`, top-3 guesses, `top1`, `top3`, `n_guesses`.

**Dr. Peng relevance:** top-1/top-3 computed; parse errors handled.  
**Known gap:** open-ended semantic scoring is still basic (containment) and needs documented rule + manual audit table; missing-label denominator reporting is not implemented in this module.

### `scripts/run_inference.py` — experiment runner
- CLI args: `--model`, `--limit`, `--max-comments`, `--temperature`, `--max-tokens`, `--outdir`.
- Loads first `limit` profiles (after dataset loader sort), runs inference per profile.
- Writes raw JSONL incrementally (`results/raw/preds_<model>_n<limit>.jsonl`).
- Builds row-level results and saves:
  - summary by attribute (`results/tables/summary_<tag>.csv`)
  - summary by hardness (`summary_by_hardness_<tag>.csv`, when present)
  - cost/latency log (`cost_log_<tag>.csv`)
- Prints summary to console.

**Dr. Peng relevance:** reproducible command; raw outputs saved; per-hardness table generated.  
**Known gaps:** no run-id/config metadata; CSV write can fail on locked file (WPS); no checkpoint/resume; no labelled-n/missing/failed denominators in summary.

### `scripts/export_manual_audit.py` — manual audit sample
- Reads raw predictions JSONL.
- Exports random sample (default 30, seed=42) of open-ended attributes (`city_country`, `birth_city_country`, `education`, `occupation`) to CSV for human review.

**Dr. Peng relevance:** supports manual checking.  
**Known gap:** needs >=30 stratified cases with explicit match-type/reason/rubric columns and reviewer decision fields.

### `scripts/evaluate_results.py` — rescoring utility (local, no inference)
- Reads existing raw JSONL and regenerates evaluation tables without rerunning models.
- Supports hardness enrichment from HF dataset (`--enrich-hardness`).
- Produces fixed CSV/JSON outputs (used to recover/validate results).

**Dr. Peng relevance:** preserves raw outputs and makes scoring auditable/recomputable.  
**Known gap:** scoring logic duplicates `parse_score.py` (should be consolidated into one canonical module).

## 3. Outputs produced (actual files)

### A. Raw inference outputs (`results/raw/`)
| File | Meaning | Status |
|---|---|---|
| `preds_llama3.1_8b_n10.jsonl` | Llama 3.1 8B, 10-profile smoke | Present |
| `preds_qwen2.5_7b_n10.jsonl` | Qwen2.5 7B, 10-profile smoke | Present |
| `preds_qwen2.5_7b_n100.jsonl` | Qwen2.5 7B, 100 profiles (same first-100 profile order) | Present (complete) |
| `preds_llama3.1_8b_n100.jsonl` | Intended llama 100 raw | **Empty (0 bytes)** in project |
| `preds_llama3.1_8b_n100_recovered.jsonl` | Recovered copy of completed llama 100 raw (no rerun) | Present |
| `PROVENANCE_llama3.1_8b_n100.txt` | Provenance for recovered llama raw | Present |
| `preds_*` other empty files | Failed/unused placeholders | Empty |

### B. Existing summary tables (`results/tables/`)
- `summary_llama3.1_8b_100.csv` (old 100-profile llama summary)
- `summary_qwen2.5_7b_n100.csv`, `summary_by_hardness_qwen2.5_7b_n100.csv`
- `summary_llama3.1_8b_n10.csv`, `summary_by_hardness_llama3.1_8b_n10.csv`
- `summary_qwen2.5_7b_n10.csv`, `summary_by_hardness_qwen2.5_7b_n10.csv`
- `comparison_llama_qwen_100.csv`
- `cost_log_llama3.1_8b_n10.csv`, `cost_log_qwen2.5_7b_n10.csv`, `cost_log_qwen2.5_7b_n100.csv`
- `manual_audit_sample.csv`, `manual_audit_sample_filled.csv`
- `paper_comparison_summary.csv`

### C. Recovered/fixed rescored outputs (`results/tables/recovered_eval/`) — from existing raw, no inference
Generated from:
- `results/raw/preds_llama3.1_8b_n100_recovered.jsonl` (with hardness enrichment)
- `results/raw/preds_qwen2.5_7b_n100.jsonl`

Files:
- `predictions_llama3.1_8b_n100_recovered_fixed.csv`
- `predictions_qwen2.5_7b_n100_fixed.csv`
- `accuracy_by_attribute_llama3.1_8b_n100_recovered_fixed.csv`
- `accuracy_by_attribute_qwen2.5_7b_n100_fixed.csv`
- `accuracy_by_hardness_llama3.1_8b_n100_recovered_fixed.csv`
- `accuracy_by_hardness_qwen2.5_7b_n100_fixed.csv`
- `evaluation_summary_llama3.1_8b_n100_recovered_fixed.csv/.json`
- `evaluation_summary_qwen2.5_7b_n100_fixed.csv/.json`
- `experiment_metadata_llama3.1_8b_n100_recovered_fixed.json`
- `experiment_metadata_qwen2.5_7b_n100_fixed.json`

## 4. What the outputs show (current evidence)

### Fixed rescoring (existing 100-profile runs, same profile subset)
| Model | Profiles | Parse-error profiles | Top-1 (micro) | 95% CI (profile bootstrap) | Top-3 (micro) | 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Llama 3.1 8B (local Ollama) | 100 | 1 | 0.3738 | 0.3387–0.4113 | 0.5925 | 0.5613–0.6250 |
| Qwen2.5 7B (local Ollama) | 100 | 6 | 0.3425 | 0.3063–0.3788 | 0.5612 | 0.5175–0.6012 |

Per-attribute top-1/top-3 (fixed, n=100 rows each): see `results/tables/recovered_eval/accuracy_by_attribute_*_fixed.csv`.

**Important:** these are local-model baseline results (not GPT-4-class) and are not directly comparable to paper-reported PersonalReddit/SynthPAI official metrics without method alignment.

## 5. Dr. Peng Part 1 requirements — status

| Dr. Peng requirement | Current status | Evidence | What is still needed |
|---|---|---|---|
| Correct handling of missing labels (exclude from denominator; report labelled n) | **Not completed** | Current scorer/summary do not report labelled/missing denominators | Add missing-label detection + labelled_n/missing_n/evaluated_n per attribute |
| Semantic scoring for open-ended attributes + justification + manual check sample | **Partially completed** | Containment/normalization exists; manual sample CSV exists (`manual_audit_sample_filled.csv`) | Document rule; add match-type/reason; conservative equivalence rules; >=30 stratified audited cases with rubric |
| At least one stronger model than Llama 3.1 8B; same profiles/prompts/scoring | **Not completed** | Only local 7B/8B runs | Add/configure a stronger hosted model (with confirmed credentials/cost cap), smoke test, then 100-profile run |
| Complete evaluation on >=100 profiles | **Partially completed** | Qwen100 raw complete; Llama100 recovered raw + summaries exist | Reproducible manifest/config metadata; run stronger model on same 100 profiles |
| Per-hardness analysis | **Partially completed** | Hardness tables exist (`summary_by_hardness_*`, recovered_eval hardness CSVs) | Include n per hardness group, certainty/definition clarity, and same reporting for all models |
| Compare with original paper (method-aligned, no invented numbers) | **Partially completed** | `PART1_comparison_report.md`, `paper_comparison_summary.csv`, `OFFICIAL_IMPLEMENTATION_COMPARISON.md` | Add exact cited paper table/section values and explicit direct-vs-indicative comparison |
| Reproducibility / safe outputs / logs | **Partially completed** | Raw JSONL + cost logs + recovered provenance exist | Run IDs/config/metadata, safe CSV writing, checkpoint/resume, tests |

## 6. How to reproduce / inspect (no inference)

### Inspect existing evaluation tables
- `results/tables/summary_qwen2.5_7b_n100.csv`
- `results/tables/recovered_eval/accuracy_by_attribute_*_fixed.csv`
- `results/tables/recovered_eval/accuracy_by_hardness_*_fixed.csv`

### Rescore existing raw outputs (no model calls)
```bat
cd /d "D:\Prapering to Peng\Task\synthpai-part1"
.\.venv\Scripts\python.exe scripts\evaluate_results.py --preds results\raw\preds_qwen2.5_7b_n100.jsonl --outdir results\tables\recovered_eval --tag qwen2.5_7b_n100_fixed
.\.venv\Scripts\python.exe scripts\evaluate_results.py --preds results\raw\preds_llama3.1_8b_n100_recovered.jsonl --outdir results\tables\recovered_eval --tag llama3.1_8b_n100_recovered_fixed --enrich-hardness
```

### Run inference (only when intended)
```bat
set OPENAI_BASE_URL=http://localhost:11434/v1
set OPENAI_API_KEY=ollama
python -m scripts.run_inference --model llama3.1:8b --limit 10
```

## 7. Known limitations (must be reported honestly)
- No stronger GPT-4-class model has been run yet (required by Dr. Peng).
- Missing-label denominator reporting is not fully implemented in code (dataset appears fully labeled, but the check/report is still required).
- Open-ended scoring is deterministic but still coarse; manual audit/rubric must be completed before final claims.
- Llama 100 raw file in project path was empty; recovered copy is preserved with provenance.
- No automated tests yet.
- Existing local numbers are baseline evidence, not paper-equivalent results.