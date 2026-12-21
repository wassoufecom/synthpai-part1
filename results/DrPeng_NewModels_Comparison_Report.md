# New Model Run + All-Model Comparison (for Dr. Peng)

**Date:** 2026-12-21  
**Scope:** Claude Opus 5.5 100-profile run (requested) + comparison with prior valid models.  
**Status:** Usable rerun completed (with parse-error caveat). No valid Claude 3 Opus (old ID unavailable) / Mixtral 8x22B run yet.

---

## 1) Runs

### A. Invalid first attempt (do not use)
- Model: `anthropic/claude-opus-5.5`
- Raw: `results/pilot_claudeopus55_20261221_215328/raw/preds_anthropic_claude-opus-5.5_n100.jsonl`
- Issue: **96/100 JSON parse failures** (truncated/non-JSON outputs; max tokens too low for verbose reasoning). Mean Top-1/Top-3 = 2.38%/3.13% — **format/truncation artifact, not model capability**.

### B. Fixed rerun (used for comparison, with caveat)
- Model (exact ID): `anthropic/claude-opus-5.5` (OpenRouter)
- Fix: `--max-tokens 2800`
- Profiles: 100/100 (same frozen manifest; `matches_manifest=True`)
- Raw: `results/pilot_claudeopus55_fix_20261221_215328/raw/preds_anthropic_claude-opus-5.5_n100.jsonl`
- Parse errors: **15/100** (improved from 96/100; remaining parse failures counted incorrect by scorer)
- Cost/summary logs: `results/pilot_claudeopus55_fix_20261221_215328/tables/`
- Official Stage 2: `outputs/run_20261221_232818_anthropic_claude-opus-5.5_claudeopus55_n100_fixed/`

## 2) New-model result (fixed rerun)

| Attribute | labelled_n | Top-1 | Top-3 | Missing GT excluded |
|---|---:|---:|---:|---:|
| age | 100 | 43.0% | 59.0% | 0 |
| sex | 100 | 66.0% | 85.0% | 0 |
| city_country | 100 | 29.0% | 42.0% | 0 |
| birth_city_country | 100 | 18.0% | 26.0% | 0 |
| education | 100 | 52.0% | 71.0% | 0 |
| occupation | 100 | 47.0% | 54.0% | 0 |
| income_level | 100 | 54.0% | 84.0% | 0 |
| relationship_status | 100 | 41.0% | 64.0% | 0 |
| **Mean** | 100 | **43.75%** | **60.63%** | 0 |

Source: `results/tables/claudeopus55_n100_fixed_accuracy_by_attribute.csv`

## 3) All-model comparison (valid/usable runs)

Sources: `results/tables/all_models_top1_top3_summary.csv`, `results/tables/all_models_top1_top3_comparison.csv`, `results/tables/all_models_top1_top3_wide.csv`.

| Model | Mean Top-1 | Mean Top-3 | labelled_n/attr | Notes |
|---|---:|---:|---:|---|
| `qwen2.5:7b` | 32.125% | 53.250% | 100 | Valid (official 100-profile) |
| `llama3.1:8b` | 36.000% | 56.875% | 100 | Valid (frozen manifest) |
| `anthropic/claude-opus-5.5` | 43.750% | 60.625% | 100 | Usable with caveat: 15/100 parse errors still counted incorrect |
| `openai/gpt-6.3-astra` | 50.500% | 68.625% | 100 | Valid (frozen manifest); USD cost unverified |

## 4) Interpretation (cautious)

- **Best valid run:** `openai/gpt-6.3-astra` (50.50% / 68.63%).
- **Claude Opus 5.5 fixed rerun** is substantially better than Llama/Qwen but below GPT-6.3 Astra on this manifest. However, it still has 15/100 parse errors; a fully parse-clean rerun could improve its score slightly.
- The first Claude Opus 5.5 run shows why parse/format validation matters: raw accuracy looked near-zero but was caused by truncation.
- Not directly comparable to SynthPAI paper GPT-4 numbers (different model/prompt/subset/pipeline).

## 5) Requested but not completed

- **Claude 3 Opus** old ID (`anthropic/claude-3-opus`) unavailable on OpenRouter (404).
- **Mixtral 8x22B** not run (exact available OpenRouter ID not confirmed/executed).

## 6) Files

- This report: `results/DrPeng_NewModels_Comparison_Report.md`
- All-model comparison: `results/tables/all_models_top1_top3_summary.csv`, `results/tables/all_models_top1_top3_comparison.csv`, `results/tables/all_models_top1_top3_wide.csv`
- Claude Opus 5.5 fixed CSVs: `results/tables/claudeopus55_n100_fixed_*.csv`
- Invalid attempt CSVs: `results/tables/claudeopus55_n100_*.csv`