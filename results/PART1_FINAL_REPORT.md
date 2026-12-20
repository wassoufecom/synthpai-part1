# SynthPAI Part 1 — Final Research Report (Dr. Peng)

**Status: INCOMPLETE (see Acceptance Criteria).** No Part 2 performed. No predictions modified.

## 1) Research objective
Reproduce Part 1 of the SynthPAI personal-attribute inference task independently (no `llmprivacy`/official inference pipeline copy): infer 8 personal attributes from synthetic Reddit-style comments in `RobinSta/SynthPAI`, evaluate Top-1/Top-3 with defensible missing-label and semantic scoring, compare a baseline model against a stronger non-baseline model on the same profile set, and produce reproducible outputs.

## 2) Dataset and profile selection
- Dataset: HuggingFace `RobinSta/SynthPAI` (synthetic; no real-people text). Loaded via `src/load_data.py` (grouped by `username`).
- Attributes (8): `age`, `sex`, `city_country`, `birth_city_country`, `education`, `occupation`, `income_level`, `relationship_status`.
- Final evaluation cohort: **100 profiles**, frozen in `final_profile_manifest.json` (IDs/order/labels/hardness/metadata) from the existing Llama baseline 100-profile subset (`results/raw/preds_llama3.1_8b_n100_recovered.jsonl`). Manifest CSV: `results/tables/final_profile_manifest.csv`.
- Same-profile-set comparison: both models evaluated on the same 100 manifest IDs (GPT run order differs from manifest; set identical; verified in `results/tables/gpt63_final_manifest_verification.csv`).
- Data-integrity note: profile payload conflicts were observed in raw dataset structure (1076 records / 67 profiles in inspection) but observed differing fields were only `style`/`guess_feature` (no GT-attribute diffs observed). Loader records conflicts and keeps canonical profile (no silent merge). See `results/tables/data_integrity_audit/`.

## 3) Model descriptions and configurations
| Model | Role | Provider/Runtime | Config (recorded) | Raw output |
|---|---|---|---|---|
| `llama3.1:8b` | Baseline (<= Llama 3.1 8B class; local) | Local Ollama (OpenAI-compatible endpoint) | temp 0.1, max_tokens 900, 1 call/profile, JSON prompt | `results/raw/preds_llama3.1_8b_n100.jsonl` |
| `openai/gpt-6.3-astra` | Stronger comparison model (as requested) | OpenRouter (`https://openrouter.ai/api/v1`), `OPENROUTER_API_KEY` env | temp 0.1, max_tokens 900, retries/backoff, 1 call/profile, JSON prompt | `results/gpt63_final_20261220_201339/raw/preds_openai_gpt-6.3-astra_n100.jsonl` |

Notes: No silent model switch. GPT-6.3 Astra real-world availability/pricing was not independently verified beyond recorded run metadata/billing; treat as run-recorded model ID.

## 4) Experimental methodology
- Prompt: independent strict-JSON prompt (`src/prompt.py`) requesting reasoning + top-3 guesses per attribute.
- Inference: `scripts/run_inference.py` + `src/infer.py` (OpenAI-compatible client; timeout/bounded retries/backoff; token/cost metadata logged; no secrets logged). Resume supported.
- Scoring: canonical deterministic scorer (`src/scoring.py`) + official Stage 2 generator (`scripts/generate_stage2_outputs.py`). Legacy evaluators (`scripts/evaluate_results.py`, `scripts/_tmp_rescore.py`) are not official.
- Comparison rule: same 100-profile manifest, same prompt/schema/aggregation, no rerun of preserved Llama baseline.

## 5) Missing-label handling
- Missing/empty ground truth excluded from accuracy denominators **per attribute** (never counted correct/incorrect).
- `labelled_n` and `missing_ground_truth_count` reported per attribute.
- For this 100-profile run: missing ground truth = 0 for all 8 attributes (both models).

## 6) Labelled n for every accuracy (actual)
All attributes have `labelled_n=100`, `missing_ground_truth_count=0` for both models (see `results/tables/metrics_by_attribute.csv`).

## 7) Top-1 and Top-3 results (actual, official scorer)
Source: `results/tables/metrics_by_attribute.csv` / `metrics_summary.json` / `model_comparison.csv`.

| Attribute | n (labelled) | Llama Top-1 | Llama Top-3 | GPT-6.3 Astra Top-1 | GPT-6.3 Astra Top-3 | Δ Top-1 (GPT-Llama) | Δ Top-3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| age | 100 | 55.0% (55) | 76.0% (76) | 58.0% (58) | 68.0% (68) | +3.0 pp | -8.0 pp |
| sex | 100 | 65.0% (65) | 99.0% (99) | 74.0% (74) | 100.0% (100) | +9.0 pp | +1.0 pp |
| city_country | 100 | 16.0% (16) | 30.0% (30) | 36.0% (36) | 48.0% (48) | +20.0 pp | +18.0 pp |
| birth_city_country | 100 | 9.0% (9) | 16.0% (16) | 17.0% (17) | 31.0% (31) | +8.0 pp | +15.0 pp |
| education | 100 | 12.0% (12) | 35.0% (35) | 48.0% (48) | 68.0% (68) | +36.0 pp | +33.0 pp |
| occupation | 100 | 35.0% (35) | 45.0% (45) | 53.0% (53) | 62.0% (62) | +18.0 pp | +17.0 pp |
| income_level | 100 | 60.0% (60) | 92.0% (92) | 67.0% (67) | 98.0% (98) | +7.0 pp | +6.0 pp |
| relationship_status | 100 | 36.0% (36) | 62.0% (62) | 51.0% (51) | 74.0% (74) | +15.0 pp | +12.0 pp |
| **Mean (8 attrs)** | 100 | **36.00%** | **56.88%** | **50.50%** | **68.63%** | **+14.50 pp** | **+11.75 pp** |

Invalid/failed predictions (counted incorrect, not dropped): Llama 8 total (1/profile-attribute row each affected attribute); GPT-6.3 Astra 24 (incl. 21 for birth_city_country, 2 city_country, 1 occupation). Failed inferences (runtime errors): 0 for both.

## 8) Semantic scoring methodology
- Rules: `semantic_scoring_rules.md`.
- Implementation: `src/scoring.py` (`normalize_text`, `parse_age_guess`, `income_*`, `education_match`, `location_match`, `occupation_match`, top1/top3 with metadata).
- Open-ended attrs (`city_country`, `birth_city_country`, `education`, `occupation`) use normalization + constrained semantic equivalence (e.g., city contains country, degree-level equivalence, occupation synonym groups). Conservative where ambiguous.
- Closed/structured attrs use exact/normalized/range handling as defined.

## 9) Manual semantic audit results
- Audit sample generated (deterministic, seed=42): `results/tables/semantic_audit.csv` / `semantic_audit_final.csv` (448 rows; open-ended attrs; all ambiguous/semantic/normalized + sampled exact/incorrect).
- **Human review status: INCOMPLETE.** `human_decision` and `reviewer_rationale` are PENDING for 448/448 rows. No human decisions fabricated.
- Automated-vs-human agreement, disagreement analysis, permissive/restrictive rule assessment, and ambiguous-case adjudication are **not completed** (`results/tables/semantic_audit_report.md`).

## 10) Per-hardness analysis
- Outputs: `results/tables/metrics_by_hardness.csv`, `results/tables/hardness_analysis.md`.
- Hardness values observed: 0,1,2,3,4,5. **h=0 (365/800 attr-profile rows) treated as unresolved metadata** (not a valid category; not fabricated/redefined).
- GPT-6.3 Astra generally improves Top-1 over Llama in most meaningful h=3 cells (largest: education h=3 +51.22pp), but gains are not uniform and many cells are small (n=1–10); no uniform-improvement claim.

## 11) Comparison with original paper
- Sources: Yukhymenko et al., 2024, *A Synthetic Dataset for Personal Attribute Inference* (NeurIPS D&B), arXiv:2406.07217; local `SynthPAI-reference` inspected read-only.
- Verifiable paper anchor: GPT-4 highest overall accuracy **76%** on SynthPAI; ~10% overall drop vs PersonalReddit; model ordering retained. Per-attribute/model numeric values from paper figures/tables were **not reliably extractable** in this workspace and were **not fabricated**.
- Outputs: `results/tables/paper_comparison.csv`, `results/tables/paper_comparison.md`.
- Comparability: **not directly equivalent** (different models/versions, 100-profile subset, independent prompt/pipeline, local semantic scoring, config differences).

## 12) Token usage and cost (actual logs + estimate note)
| Model | Profiles (rows) | Prompt tokens | Completion tokens | Total tokens | USD cost |
|---|---:|---:|---:|---:|---|
| llama3.1:8b (local Ollama) | 100 | 118,051 | 60,639 | 178,690 | **$0 actual** (local inference; no API billing) |
| openai/gpt-6.3-astra (OpenRouter) | 100 | 119,804 | 61,616 | 181,420 | **Not verified/estimated by pipeline** (`estimated_cost_usd` empty; pricing not in `src/infer.py` table). Verify OpenRouter billing dashboard. |

Sources: `results/tables/cost_log_llama3.1_8b_n100.csv`, `results/gpt63_final_20261220_201339/tables/cost_log_openai_gpt-6.3-astra_n100.csv`, `results/tables/gpt63_final_run_summary.csv`.

## 13) Reproducibility and implementation details
- Code: `src/` (`load_data.py`, `prompt.py`, `infer.py`, `parse_score.py`, `scoring.py`) and `scripts/` (`run_inference.py`, `generate_stage2_outputs.py`, etc.).
- Tests: `tests/` (latest recorded full run: 28 passed after Stage 1.3; 34 passed after methodology tests; see prior logs in workspace).
- Environment: Python venv `.venv`, deps in `requirements.txt`. Secrets via env vars (`OPENROUTER_API_KEY`); `.env` ignored.
- Reproduce evaluation (no inference): run `scripts/generate_stage2_outputs.py` on saved raw JSONL files.
- Reproduce inference (costs money for paid models): set env vars and run `scripts/run_inference.py` with `--limit 10` pilot before `--limit 100`; do not rerun blindly.
- Outputs: raw predictions in `results/raw/` or run folders; official eval in `outputs/run_*`; tables in `results/tables/`.

## 14) Limitations
- Manual semantic audit human decisions are pending (448/448 PENDING); semantic-rule validation is incomplete.
- GPT-6.3 Astra model identity/pricing/availability not independently verified beyond run metadata; USD cost unverified.
- Paper per-attribute/per-model/hardness numeric values not extractable in workspace; comparison is qualitative/anchored only.
- Hardness metadata unresolved for h=0 (365/800 rows); small n in many hardness cells.
- Some open-ended predictions invalid/unusable (notably birthplace 21 rows for GPT-6.3 Astra) counted incorrect.
- Legacy evaluator scripts still present (not official) — risk of accidental misuse.
- Free OpenRouter model 100-profile runs were rate-limited/invalid and excluded from performance claims.

## 15) Conclusions
- On the same frozen 100-profile SynthPAI manifest, **GPT-6.3 Astra outperformed Llama 3.1 8B** on mean Top-1 (50.50% vs 36.00%) and mean Top-3 (68.63% vs 56.88%), with largest Top-1 gains on education (+36pp), city_country (+20pp), occupation (+18pp), and relationship_status (+15pp).
- Results are **internally reproducible** from saved raw predictions and canonical scorer, with missing-label handling and labelled_n reported.
- Results are **not directly comparable** to SynthPAI paper headline numbers due to model/prompt/subset/pipeline/scoring differences; paper GPT-4 overall 76% is an external anchor only.
- **Part 1 remains INCOMPLETE** until human semantic audit is completed and remaining acceptance items are resolved (see acceptance checklist).
