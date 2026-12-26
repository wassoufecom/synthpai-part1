# SynthPAI – Part 1 (Independent Reproduction)

Independent, reproducible implementation of **SynthPAI Part 1** (personal attribute inference) for Dr. Peng.  
No `llmprivacy` / official SynthPAI inference pipeline code is copied or imported. Dataset: `RobinSta/SynthPAI` (synthetic only).

> **Status: INCOMPLETE** — core inference/evaluation runs exist, but human semantic audit decisions are pending and some comparison/verification items remain open. See `results/tables/part1_acceptance_criteria.csv` and `results/PART1_FINAL_REPORT.md`.

## What this project does
- Loads SynthPAI comments grouped by `username` (`src/load_data.py`).
- Runs per-profile inference with a strict JSON prompt (`src/prompt.py`, `scripts/run_inference.py`).
- Scores predictions with canonical deterministic rules (`src/scoring.py`, `scripts/generate_stage2_outputs.py`).
- Reports Top-1/Top-3 per attribute, missing-label exclusion (`labelled_n`), hardness breakdown, and cost/token logs.

## Environment setup (Windows / PowerShell)
```powershell
cd "D:\Prapering to Peng\Task\synthpai-part1"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## API / model configuration
Copy `.env.example` to `.env` (or set env vars in shell). **Never commit secrets.**

- Local Ollama (default): `MODEL_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://127.0.0.1:11434/v1`
- OpenRouter (paid): `MODEL_PROVIDER=openrouter`, `OPENROUTER_API_KEY=...` (rotate any exposed key)

Do not run paid API calls without explicit approval. Run a 10-profile pilot before any 100-profile paid run.

## Commands

### Inference (pilot first)
```powershell
# Local Ollama baseline
$env:MODEL_PROVIDER="ollama"
.\.venv\Scripts\python.exe -m scripts.run_inference --model llama3.1:8b --limit 10 --outdir results\pilot_llama

# OpenRouter paid pilot (requires approval + key)
$env:MODEL_PROVIDER="openrouter"
$env:OPENROUTER_API_KEY="..."
.\.venv\Scripts\python.exe -m scripts.run_inference --model openai/gpt-6.3-astra --limit 10 --outdir results\pilot_gpt63
```

### Final 100-profile run (same manifest; no blind rerun)
```powershell
$env:RUNID=(Get-Date -Format "yyyyMMdd_HHmmss")
.\.venv\Scripts\python.exe -m scripts.run_inference --model openai/gpt-6.3-astra --limit 100 --outdir "results\gpt63_final_$RUNID" --resume
```

### Reproduce evaluation (no inference, no API cost)
```powershell
.\.venv\Scripts\python.exe scripts/generate_stage2_outputs.py --preds results/raw/preds_llama3.1_8b_n100.jsonl --run-name official_llama100_n100
.\.venv\Scripts\python.exe scripts/generate_stage2_outputs.py --preds results/gpt63_final_20261220_201339/raw/preds_openai_gpt-6.3-astra_n100.jsonl --run-name official_gpt63_final_n100
```

### Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
- **145 tests pass** (123 scoring tests + 22 other tests).
- 19 new regression tests in `tests/test_scoring_step2_fixes.py` cover all Step 2/Step 4 fixes.

## Dataset and output structure
- `final_profile_manifest.json` / `results/tables/final_profile_manifest.csv` — frozen 100-profile evaluation manifest.
- `results/raw/` — raw JSONL predictions (one line per profile). Preserved baselines included.
- `results/gpt63_final_20261220_201339/` — GPT-6.3 Astra 100-profile run (raw + summaries/cost log).
- `outputs/run_*` — official Stage 2 evaluation outputs (accuracy by attribute/hardness, missing-label analysis, parsed predictions, audit template). **Local only — not tracked in the repository.**
- `results/tables/` — metrics, comparisons, audit, integrity, and final report tables.
- `results/PART1_FINAL_REPORT.md` — final research-ready report (with limitations).

## Scoring methodology
- Canonical scorer: `src/scoring.py` (deterministic). Missing GT excluded per attribute; `labelled_n` reported.
- Top-1: first/correct guess matches GT by attribute-specific rule. Top-3: any of top 3 matches.
- Open-ended attrs (`city_country`, `birth_city_country`, `education`, `occupation`) use normalization + constrained semantic equivalence.
- Invalid/failed predictions on labelled rows are counted incorrect (not dropped).
- Manual semantic audit: `results/tables/semantic_audit_final.csv` (**human review pending**).

### Blinded audit (Step 6, Option C, seed 42)
- Generator script: `scripts/generate_blinded_audit.py`
- Blinded audit CSV: `results/reports/step6/blinded_audit_rater.csv` (case_id, attribute, ground_truth, prediction, empty label, empty notes)
- Audit key (separate): `results/reports/step6/blinded_audit_key.csv` (case_id, model, match_type, verdict, reason, inclusion_probability, n_raw_rows)
- Second reviewer copy (random 20%): `results/reports/step6/blinded_audit_second_reviewer.csv`
- Methodology: `results/reports/step6/blinded_audit_methodology.md`
- Sampling: all semantic (136 unique) + all normalized (27 unique) + random sample of 75 ambiguous + 75 incorrect + 25 exact, stratified by model and attribute. Total: 328 unique cases.
- No human labels filled.
- **WARNING: Inclusion probabilities are inconsistent** — incorrect and ambiguous rows show probability 1.0 despite being sampled from larger populations. The audit sample **must be redrawn before labelling**.

### Scoring fixes (Part 1 finalization)
- Education level is recognized anywhere in the string (word boundaries), e.g. `"studying towards a Bachelors in Commerce"` → level=bachelor.
- Education field extraction strips filler phrases (`studying towards`, `currently pursuing`, `completed`, `in progress`, `or`) and degree descriptors (`degree`, `diploma`).
- MBA means level=master, field=business administration; NOT applied when the text offers alternatives (e.g. `"MBA or HR Management"`).
- MFA → master alias added.
- Education reports both `level_only` and `level_and_field` metrics; level_and_field is the primary mean metric.
- Education field aliases: `cs` → `computer science`, `mba` → `business administration`.
- Location city and country are compared separately (e.g. `"Mexico"` does not match `"Mexico City, Mexico"`; `"Scotland"` maps to `"United Kingdom"` for country component).
- Accents folded via Unicode NFKD (e.g. `"São Paulo"` = `"Sao Paulo"`).
- Employment modifiers (`part-time`, `full-time`) stripped from occupation.
- `la` no longer rewrites `"La Paz"` to `"Los Angeles"`.
- Possessives stripped only for `Bachelor's`/`Master's`, not every word.
- All fixes are in commit `3d00624`; scoring rules are frozen.

## Known limitations
- Human semantic audit decisions are pending (448/448 rows PENDING); no automated-vs-human agreement yet.
- GPT-6.3 Astra USD cost is not verified by pipeline pricing table; verify OpenRouter billing.
- Paper per-attribute numeric values not reliably extractable in workspace; comparison is anchored/cautious.
- Hardness `0` is treated as unresolved metadata (365/800 rows); many hardness cells are small-n.
- Legacy evaluator scripts exist but are not official (`scripts/evaluate_results.py`, `scripts/_tmp_rescore.py`).

## Final results snapshot (verified, official Stage 2 scorer)


Results below use the final fixed scorer (commit `3d00624`, branch `part1-scoring-finalization`) re-scored into `outputs/run_*_step3c_*`. Education mean uses level_and_field.

| Model | Mean Top-1 | Mean Top-3 | Education Top-1 (L+F) | Education Top-1 (level-only) | labelled_n (per attr) | Run / notes |
|---|---:|---:|---:|---:|---:|---|
| `qwen2.5:7b` (local Ollama) | 31.500% | 51.250% | 9.0% | 27.0% | 100 | Official 100-profile run (`outputs/run_20261226_215839_qwen2.5_7b_step3c_qwen2.5_7b_n100/`) |
| `llama3.1:8b` (local Ollama) | 36.375% | 54.875% | 10.0% | 31.0% | 100 | Frozen 100-profile manifest; raw `results/raw/preds_llama3.1_8b_n100.jsonl` |
| `anthropic/claude-opus-5.5` (OpenRouter) | 41.500% | 57.000% | 28.0% | 56.0% | 100 | Same manifest; fixed rerun (`--max-tokens 2800`); **15/100 parse errors remain** (counted incorrect). Raw: `results/pilot_claudeopus55_fix_20261221_215328/raw/preds_anthropic_claude-opus-5.5_n100.jsonl` |
| `openai/gpt-6.3-astra` (OpenRouter) | 48.625% | 65.250% | 29.0% | 59.0% | 100 | Same frozen 100-profile manifest; raw `results/gpt63_final_20261220_201339/raw/preds_openai_gpt-6.3-astra_n100.jsonl` |

Sources: `results/reports/step3c/final_summary.csv`. Missing GT excluded per attribute (0 missing in these runs). GPT-6.3 Astra USD cost not verified by pipeline; verify OpenRouter billing. Invalid/rate-limited free-model runs (Gemma/Nemotron free) excluded. Claude Opus 5.5 first attempt was invalid (96/100 parse/truncation failures) and is excluded; fixed rerun is included with caveat.

All-model comparison CSVs:
- `results/tables/all_models_top1_top3_comparison.csv` (per-model × attribute)
- `results/tables/all_models_top1_top3_summary.csv` (mean per model)
- `results/tables/all_models_top1_top3_wide.csv` (wide table)

## Key deliverables
- Final report: `results/PART1_FINAL_REPORT.md`
- Acceptance checklist: `results/tables/part1_acceptance_criteria.csv`
- Metrics: `results/tables/metrics_by_attribute.csv`, `metrics_summary.json`, `model_comparison.csv`
- Hardness: `results/tables/metrics_by_hardness.csv`, `hardness_analysis.md`
- Paper comparison: `results/tables/paper_comparison.csv`, `paper_comparison.md`
- Semantic audit: `results/tables/semantic_audit_final.csv`, `semantic_audit_report.md` (pending human decisions)
