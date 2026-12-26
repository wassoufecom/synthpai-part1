# SynthPAI Part 1 — Finalization Summary (A-Z)

**Prepared for:** Dr. Peng  
**Branch:** `part1-scoring-finalization`  
**Repository:** `https://github.com/wassoufecom/synthpai-part1`  
**Latest Commit:** `5307247` (uncommitted changes staged)  
**Date:** 2026-12-26

---

## 1. Project Overview

This project is an independent, reproducible implementation of **SynthPAI Part 1** (personal attribute inference). It loads SynthPAI comments grouped by `username`, runs per-profile inference with a strict JSON prompt, scores predictions with canonical deterministic rules, and reports Top-1/Top-3 per attribute with missing-label exclusion, hardness breakdown, and cost/token logs.

**Dataset:** `RobinSta/SynthPAI` (synthetic only)  
**No `llmprivacy` / official SynthPAI inference pipeline code is copied or imported.**

---

## 2. Branch & Repository State

| Item | Value |
|------|-------|
| Branch | `part1-scoring-finalization` |
| Remote | `origin` → `https://github.com/wassoufecom/synthpai-part1.git` |
| Latest commit | `5307247` (uncommitted changes staged) |
| Commit message | `docs: update README with scoring fixes, final results, and blinded audit` |
| Status | Pushed to remote, changes staged but not committed |
| No model or paid API calls made during this work |

### Commit History (this work)
| Commit | Message |
|--------|---------|
| `5307247` | docs: update README with scoring fixes, final results, and blinded audit |
| `5827a91` | feat: add Step 6 blinded audit generator and outputs |
| `3d00624` | fix: finalize education field extraction |
| `fbf348b` | fix: recognize education degree level anywhere in string |
| `88e6ea0` | feat: add Step 4 hardness reporting script and Stage 2 scorer hook |
| `b09136d` | feat: tighten education and location scoring |

---

## 3. Scoring Fixes (src/scoring.py)

All fixes are in commit `3d00624`. Scoring rules are **frozen** — no further changes without explicit request.

### Education Scoring
| Fix | Description |
|-----|-------------|
| Degree level anywhere | `_education_level` uses `re.search` with word boundaries, so mid-string degrees like `"studying towards a Bachelors in Commerce"` and `"PhD, in Geophysics"` are recognized |
| Field extraction | `_education_field` strips filler phrases (`studying towards`, `currently pursuing`, `completed`, `in progress`, `or`) and degree descriptors (`degree`, `diploma`) |
| Duplicate level words | All standalone occurrences of the detected level word are removed (aliases like `MBA`→`master`, `PhD`→`doctorate` create duplicates) |
| Generic non-field words | `college`, `university`, `school`, `program`, `course`, etc. removed from field |
| Prepositions removed | `in`, `of`, `for` removed anywhere in field |
| MBA field alias | `MBA` means level=master, field=business administration; NOT applied when text offers alternatives (e.g. `"MBA or HR Management"`) |
| MFA alias | `MFA` → `master` added to `EDU_ALIASES` |
| Possessives | Only `Bachelor's`/`Master's` stripped, not every word |
| Two degree levels | `_education_levels` detects labels/predictions mentioning two distinct degree levels; those are flagged `ambiguous`/`multiple degree levels detected` |

### Education Metrics
- **level_only**: Compares degree level only (ignores field)
- **level_and_field**: Requires same level; when GT has a field, a level-only prediction is incorrect; conflicting fields are not accepted
- **Primary metric**: `level_and_field` used for the mean

### Location Scoring
| Fix | Description |
|-----|-------------|
| City/country separate | City and country matched separately; `"Mexico"` does not match `"Mexico City, Mexico"` |
| Scotland alias | Scotland → United Kingdom at country-part level only |
| La Paz fix | `la` → `los angeles` alias removed; `"La Paz"` no longer mangled |
| Accent folding | Unicode NFKD before character filtering (e.g. `"São Paulo"` = `"Sao Paulo"`) |

### Occupation Scoring
| Fix | Description |
|-----|-------------|
| Employment modifiers | `part-time`, `full-time`, `part time`, `full time` stripped |
| HR alias | `hr` → `human resources` |

---

## 4. Test Results

**Full suite: 145 tests passed**

| Test File | Tests | Status |
|-----------|-------|--------|
| `tests/test_scoring.py` | — | Passed |
| `tests/test_evaluation_methodology.py` | — | Passed |
| `tests/test_scoring_step2_fixes.py` | 19 new regression tests | Passed |
| `tests/test_data_integrity.py` | — | Passed |
| `tests/test_load_data_integrity.py` | — | Passed |
| `tests/test_stage1_independent_verification.py` | — | Passed |

**Test command:**
```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

---

## 5. Final Accuracy Numbers (step3c re-scoring)

Results use the final fixed scorer re-scored into `outputs/run_*_step3c_*`. Education mean uses level_and_field.

| Model | Mean Top-1 | Mean Top-3 | Education Top-1 (L+F) | Education Top-1 (level-only) | labelled_n (per attr) | Run |
|-------|------------|------------|----------------------|-----------------------------|----------------------|-----|
| `qwen2.5:7b` (local Ollama) | 31.500% | 51.250% | 9.0% | 27.0% | 100 | `outputs/run_20261226_215839_qwen2.5_7b_step3c_qwen2.5_7b_n100/` |
| `llama3.1:8b` (local Ollama) | 36.375% | 54.875% | 10.0% | 31.0% | 100 | `outputs/run_20261226_215829_llama3.1_8b_step3c_llama3.1_8b_n100/` |
| `anthropic/claude-opus-5.5` (OpenRouter) | 41.500% | 57.000% | 28.0% | 56.0% | 100 | `outputs/run_20261226_215840_anthropic_claude-opus-5.5_step3c_claude_opus55_n100/` |
| `openai/gpt-6.3-astra` (OpenRouter) | 48.625% | 65.250% | 29.0% | 59.0% | 100 | `outputs/run_20261226_215840_openai_gpt-6.3-astra_step3c_gpt63_n100/` |

**Education level+field changes vs old scorer:** Education accuracy dropped for all models (old scorer was overly permissive, treating same-level different-field as correct). Level-only scores are higher because field mismatch is ignored.

---

## 6. Changed Decisions (step3b → step3c)

**14 total decision changes, all wrong→correct (0 correct→wrong regressions)**

| Model | Changes | Example |
|-------|---------|---------|
| `anthropic/claude-opus-5.5` | 10 | `Masters in Business Administration` vs `Master's degree (MBA)` → now correct (MBA = business administration field) |
| `openai/gpt-6.3-astra` | 2 | `Masters in Business Administration` vs `Master of Business Administration (MBA)` → now correct |
| `llama3.1:8b` | 1 | `Masters in Business Administration` vs `MBA` → now correct |
| `qwen2.5:7b` | 1 | `Masters in Business Administration` vs `MBA` → now correct |

**Verdict-only changes (still incorrect, different reason):**
- `Masters in Economics` vs `MBA`: MBA now correctly maps to field=business administration ≠ economics
- `studying towards a Bachelors in Philosophy` vs `Currently in college (undergraduate)`: college now correctly treated as no field (level-only guess)

---

## 7. Hardness Report (Step 4)

**File:** `results/reports/step4/accuracy_by_hardness_new.csv`  
**Explanation:** `results/reports/step4/hardness_zero_explanation.md`

| Metric | Value |
|--------|-------|
| Total profile-attribute rows | 3,200 (4 models × 100 users × 8 attrs) |
| Hardness value = 0 per model | 365 |
| Hardness value = 0 across all models | 1,460 |
| Missing hardness rows | 0 |
| Guess fallback used | None |

**365 zero rows explanation:**
- These are **genuine human-assigned hardness scores of 0**, NOT missing values converted to 0
- Each has `hardness_status == 'valid'`, `hardness_value == 0`, `hardness_source == 'human'`, `fallback_used == False`
- Paper defines hardness on scale 1-5; category 0 has no verified meaning in the inspected documentation
- Repository does not contain authoritative paper text defining category 0
- Therefore 0 is reported separately, not as a valid hardness category
- Llama/Qwen raw files carry only legacy numeric `hardness`/`certainty` view (no provenance); values match GPT row-by-row (800/800 match)

---

## 8. Blinded Audit (Step 6, Option C, seed 42)

**Generator script:** `scripts/generate_blinded_audit.py`

### Sampling Design
- **All semantic decisions** (136 unique) — auto-included, probability 1.0
- **All normalized decisions** (27 unique) — auto-included, probability 1.0
- **Random sample: 75 ambiguous** — probability 0.331858
- **Random sample: 75 incorrect** — 71 sampled, probability inconsistent
- **Random sample: 25 exact** — 23 sampled, probability 0.068120
- **Total unique cases: 328** (after deduplication by attribute + ground_truth + prediction)
- **Second reviewer copy:** 66 rows (20% random sample)
- **Inclusion probabilities are inconsistent** — the blind audit sample must be redrawn before labelling.

### Output Files
| File | Contents |
|------|----------|
| `results/reports/step6/blinded_audit_rater.csv` | `case_id, attribute, ground_truth, prediction, label (empty), notes (empty)` |
| `results/reports/step6/blinded_audit_key.csv` | `case_id, model, match_type, verdict, reason, inclusion_probability, n_raw_rows` |
| `results/reports/step6/blinded_audit_second_reviewer.csv` | Random 20% of rater rows |
| `results/reports/step6/blinded_audit_methodology.md` | Sampling documentation |

**No human labels filled** — `label` and `notes` columns are empty for human input.

**By match type:**
| Match Type | Unique Items | Inclusion Probability |
|------------|-------------|----------------------|
| semantic | 136 | 1.0 |
| normalized | 27 | 1.0 |
| ambiguous | 71 | 0.331858 |
| incorrect | 71 | inconsistent |
| exact | 23 | 0.068120 |
| **Total** | **328** | |

---

## 9. File Summary

### Modified Files (committed)
| File | Change |
|------|--------|
| `src/scoring.py` | Education/location/occupation scoring fixes (187 insertions, 10 deletions) |
| `tests/test_scoring_step2_fixes.py` | 19 new regression tests |
| `README.md` | Updated with scoring fixes, test results, final numbers, blinded audit |

### Created Files (committed)
| File | Purpose |
|------|---------|
| `scripts/generate_blinded_audit.py` | Step 6 blinded audit generator (Option C, seed 42) |
| `results/reports/step6/blinded_audit_rater.csv` | Blinded audit for human review |
| `results/reports/step6/blinded_audit_key.csv` | Audit key with model, match_type, verdict, reason, probabilities |
| `results/reports/step6/blinded_audit_second_reviewer.csv` | Random 20% for second reviewer |
| `results/reports/step6/blinded_audit_methodology.md` | Sampling methodology documentation |
| `results/reports/step3c/final_summary.csv` | Old vs step3b vs step3c final numbers |

### Created Files (Step 4, local only — not in repository)
| File | Purpose |
|------|---------|
| `results/reports/step4/accuracy_by_hardness_new.csv` | Accuracy by hardness (160 rows) — local only |
| `results/reports/step4/hardness_zero_explanation.md` | 365 zero-row explanation — local only |

### Created Files (Step 3, local only — not in repository)
| File | Purpose |
|------|---------|
| `results/reports/step3/accuracy_by_attribute_comparison.csv` | Old vs new accuracy comparison — local only |
| `results/reports/step3/accuracy_summary.csv` | Mean accuracy summary — local only |
| `results/reports/step3/changed_decisions.csv` | All 248 changed decisions — local only |
| `results/reports/step3/decision_change_counts.csv` | Change counts per attribute — local only |

---

## 10. Files NOT Pushed (Untracked Locally)

These pre-existing results directories/files were not part of this work and remain untracked:

```
results/claude3opus_final_20261221_212308/
results/pilot_gpt63_20261220_014556/
results/pilot_gpt63_20261220_180517/
results/raw/preds_google_gemma-4-31b-it_free_n100.jsonl
results/raw/preds_google_gemma-4-31b-it_free_n80.jsonl
results/raw/preds_nvidia_nemotron-3-ultra-550b-a55b_free_n100.jsonl
results/raw/preds_nvidia_nemotron-3.5-super-vl_free_n100.jsonl
results/reports/
results/smoke/
results/tables/*.csv
```

---

## 11. How to Run Tests

```powershell
cd "D:\Prapering to Peng\Task\synthpai-part1"
.\.venv\Scripts\python.exe -m pytest -q
```

**Expected:** 145 tests passed

---

## 12. How to Reproduce Evaluation (No Inference, No API Cost)

```powershell
.\.venv\Scripts\python.exe scripts/generate_stage2_outputs.py --preds results/raw/preds_llama3.1_8b_n100.jsonl --run-name official_llama100_n100
.\.venv\Scripts\python.exe scripts/generate_stage2_outputs.py --preds results/gpt63_final_20261220_201339/raw/preds_openai_gpt-6.3-astra_n100.jsonl --run-name official_gpt63_final_n100
```

---

## 13. Known Limitations

- Human semantic audit decisions are pending (448/448 rows PENDING — refers to old audit sample, which will be replaced by the new blinded audit)
- GPT-6.3 Astra USD cost not verified by pipeline pricing table; verify OpenRouter billing
- Paper per-attribute numeric values not reliably extractable; comparison is anchored/cautious
- Hardness 0 is treated as unresolved metadata (365/800 rows); many hardness cells are small-n
- Legacy evaluator scripts exist but are not official (`scripts/evaluate_results.py`, `scripts/_tmp_rescore.py`)

---

## 14. Next Steps

1. **Merge decision:** Decide whether to merge `part1-scoring-finalization` into `main` or keep on branch for Dr. Peng review via pull request
2. **Human audit:** Complete the blinded audit CSV with human decisions (label and notes columns are empty)
3. **Human label analysis:** Once labels are completed, use the agreement script (Step 7, not yet implemented) to compute weighted agreement, Cohen's kappa, and paired bootstrap intervals
4. **Hardness 0 resolution:** Resolve hardness=0 metadata using original dataset/paper definition where available

---

## 15. Remote Links

- **Repository:** `https://github.com/wassoufecom/synthpai-part1`
- **Branch:** `part1-scoring-finalization`
- **Pull Request:** `https://github.com/wassoufecom/synthpai-part1/pull/new/part1-scoring-finalization`
- **Latest Commit:** `5307247` (uncommitted changes staged, not pushed)

---

*Scoring rules are frozen. Do not fix further cases without asking.*