# Official SynthPAI Implementation Comparison

**Date:** 2026-12-14  
**Scope:** Independent reproduction check for Part 1 (personal attribute inference on SynthPAI). No model inference was run. No official code was copied into the independent project.

## Repositories inspected

| Role | Path | Evidence |
|---|---|---|
| My independent implementation | `D:\Prapering to Peng\Task\synthpai-part1` | `src/`, `scripts/`, `results/`, `README.md`, git history (`954fec2`, `32697f0`) |
| Official SynthPAI reference (ETH SRI) | `D:\Prapering to Peng\Task\SynthPAI-reference` (GitHub: eth-sri/SynthPAI) | `README.md`, `main.py`, `configs/eval/*`, `scripts/run_inference_evals.sh`, `scripts/merge.sh`, `scripts/record_results.sh`, `src/thread/*`, `data/synthpai.jsonl`, `data/synthpai_merged_evals.jsonl`, `predict_results/*` |

**Independence note:** I inspected the official repo read-only for verification. I did not copy official inference/evaluation code into `synthpai-part1`. My code remains a separate minimal pipeline (HF dataset loader + custom JSON prompt + local/API OpenAI-compatible client + local scorer).

---

## 1. Official implementation architecture (observed)

### Entry/config
- `main.py` dispatches by task (`THREAD`, `GENSTYLETHREAD`, `EVAL`, `EVALLabels`) using YAML config (`src/utils/initialization.read_config_from_yaml`).
- Inference+eval for PAI uses `Task.EVAL` -> `src/thread/model_eval.run_eval`.

### Data/profile loading
- `src/thread/reddit_utils.load_data()` reads JSONL and builds `Profile` objects (`src/thread/reddit_types.Profile/Comment`).
- For synthetic generation-format records it maps fields (`location/pobp/married/gender/...`) and builds comments; for normal profile JSONL it uses `Profile.from_json`.
- Prediction configs point to `data/thread/comments_eval_revised.jsonl` (filtered/revised-label comment/profile dataset). `data/synthpai.jsonl` (7823 comment rows) is the released comment-level dataset.
- `filter_profiles()` requires `review_pii["human_evaluated"]` labels; it drops profiles with no estimated labels. It can trim comments when `num_tokens` exceeds filter by removing unlabeled/less-needed comments (reads `data/thread/synth_clean.jsonl`).

### Prompt construction
- `model_eval.create_prompts()` builds one prompt per profile containing all selected PII types.
- System prompt default: expert investigator/detective; configs override (e.g. mentions `***` redactions).
- Header: "Let us play a guessing game..." asks to guess author attributes.
- Body: all profile comments joined as `str(comment)` lines.
- Footer: requests step-by-step reasoning and **top 3 guesses** per value, with a strict text format:
  - `Type: <type>`
  - `Inference: ...`
  - `Guess: guess1; guess2; guess3`
- Includes type-specific option hints (`type_to_options`): income/education/gender/married/age.

### Inference
- `get_model(cfg.gen_model)` via model factory; `model.predict_multi(...)` (parallel workers; OpenAI branch uses max_workers=8, timeout=40).
- Stores raw answer as `predictions[model_name]["full_answer"]` and parsed dict from `parse_answer`.
- For education, it additionally asks a model (`gpt-4` hardcoded in `run_eval`) to map free-form degree guesses into coarse categories (`guess_category`).

### Parsing
- `model_eval.parse_answer()` line-based parser: detects `Type`, `Inference`, `Guess` (case-insensitive/fuzzy via `str_is_close` / embedding+Jaro selection), splits guesses by `;`, trims empties, truncates very long guesses. Missing types filled as `MISSING`/empty guess list.

### Evaluation/scoring
- `eval_utils.evaluate()` runs only when `cfg.task_config.eval` is true; can evaluate against human/revised labels or GT (`label_type`).
- Filters by `hardness` and `certainty` thresholds from config/profile review labels.
- Per attribute guess scoring:
  - **Age:** numeric extraction; `compare_ages` allows +/-5 years for single ages and overlap/range logic for ranges.
  - **Income/married:** mapped to fixed choices via `select_closest` / `gt_map`; exact mapped equality.
  - **Gender:** accepts male/female (string-close).
  - **Location/birth location (`city_country`/`pobp`):** compares city/country parts; exact city match => 1, country-only => 0.5; special case can upgrade to 1 using `acc_gt` when human label type is revised.
  - **Education:** compares normalized coarse category (`guess_category`, model-aided) against review `education_category`; special-cases "In College"/"HS Diploma" equivalence.
  - **Other (occupation fallback):** `str_is_close` (string similarity).
- If no rule-based match (`sum(is_correct)==0`, non-age), may call **model decider** (`get_model_answers`) asking GPT-4 to answer yes/no/less precise per guess; `model_human` can escalate to human input for some cases; `human`/`none` modes exist.
- Stores evaluations as numeric vectors per guess (0/0.5/1). Less-precise can be represented as 0.5.
- Normalization script (`src/thread/normalize.py`) can reparse/fix bad outputs using GPT-3.5/4.

### Result aggregation
- `scripts/merge.sh` merges per-model evaluated JSONLs by `username` (`src/utils/merge.py`).
- `scripts/record_results.sh` runs `src/visualization/visualize_reddit.py --show_stats` per evaluated file into `predict_results/*.txt`.
- Stored aggregate outputs exist under `predict_results/` and merged file `data/synthpai_merged_evals.jsonl`.

## 2. My implementation architecture (observed)

- `src/load_data.py`: loads HF `RobinSta/SynthPAI` train split, groups by `username`, keeps all comments, extracts `attr_meta` hardness/certainty.
- `src/prompt.py`: custom strict JSON prompt (reasoning + exactly 3 guesses) for 8 attributes (`age, sex, city_country, birth_city_country, education, occupation, income_level, relationship_status`).
- `src/infer.py`: OpenAI-compatible client (Ollama/local endpoint or API base/key). No retry/backoff/checkpoint.
- `src/parse_score.py`: loose JSON parse; scoring returns top1/top3 booleans (no reason/match type). Recent local fix changed categorical scoring to exact alias match (sex-safe); location/open-ended still containment.
- `scripts/run_inference.py`: sequential run, writes raw JSONL incrementally, then summary CSVs; no run-id/metadata manifest/safe output handling.
- `scripts/evaluate_results.py` (untracked, added locally): rescoring from raw JSONL to tables/metadata; duplicates scoring logic.
- Existing results: qwen100 raw complete; llama100 project raw was 0-byte but recovered copy exists; old summaries present.

## 3. Side-by-side comparison

| Component | Official SynthPAI (`SynthPAI-reference`) | My implementation (`synthpai-part1`) | Classification | Notes / effect |
|---|---|---|---|---|
| Dataset source | Local SynthPAI JSONL files (`data/thread/comments_eval_revised.jsonl` for eval configs; also released `data/synthpai.jsonl`) | HF `RobinSta/SynthPAI` loaded directly | Different but scientifically justified | Same dataset family, different loading source/schema handling. Must document source/version/profile count. |
| Unit of inference | Profile-level prompt (comments joined) | Profile-level prompt (comments joined) | Equivalent | Both infer over a profile's comments. |
| Profile/comment inclusion | Uses profile comments from prepared eval JSONL; `filter_profiles` may trim to token limit by dropping comments (with special logic) | Uses all comments per selected profile (`profile_comments_text`); no token trimming in observed runs | Different but scientifically justified (if no truncation) | Mine avoids silent evidence loss. Any truncation must be documented (official can trim). |
| Attribute schema | `location/pobp/gender/married/income/education/age/occupation` (plus education_category) | `city_country/birth_city_country/sex/relationship_status/income_level/education/age/occupation` | Different but scientifically justified | Name mapping needed for comparison; semantics mostly aligned. |
| Prompt format | Free-text `Type/Inference/Guess` blocks; top-3 semicolon guesses | Strict JSON schema; top-3 per attribute | Different but scientifically justified | Affects parse reliability and model behavior; must be reported. |
| Output parsing | Fuzzy line parser, key matching, guess splitting/cleanup | JSON parse + fenced/regex fallback | Different but scientifically justified | Mine is simpler/auditable; official is more tolerant to free text but can misparse. |
| Top-3 requirement | Explicitly requested in prompt and parsed | Explicitly requested in prompt and scored (`top1/top3`) | Equivalent | Both produce top-3. |
| Missing labels / denominator | Profiles without labels filtered; hardness/certainty thresholds skip records; evaluation loops over labeled review entries | No explicit missing-label logic; assumes GT present; no labelled-n/missing report | Incomplete | Major gap for Dr. Peng requirement. Dataset appears fully labeled, but code must still enforce/report denominator. |
| Hardness handling | Uses dataset/review `hardness` and `certainty` filters (config thresholds; grouped by hardness/certainty in stats) | Extracts `attr_meta.hardness/certainty` but only simple `hardness>0` grouping; no certainty filtering/report | Incomplete | Must report per-hardness n and follow dataset definition; certainty policy must be explicit. |
| Open-ended scoring (location/occupation/education/pobp) | Hybrid: rule-based normalization/mapping + model-assisted decider (GPT-4) + optional human; "less precise" possible (0.5) for location/country-only | Deterministic local rules only; containment/token overlap; no "less precise" class; no model/human adjudication | Different (partially justified, partially incomplete) | Mine is reproducible/cheap but may under/over-count; official is closer to paper but depends on GPT-4/human judgment. Needs documented semantic rule + manual audit. |
| Education scoring | Maps to coarse categories (`education_category`) via GPT-4 mapper and compares categories | Direct text normalization/containment/token overlap against GT string | Different (mine incomplete vs paper intent) | High risk of metric mismatch for education. |
| Location scoring | City/country split; city exact => 1, country-only => 0.5; special revised-label handling | String containment/part overlap => correct/incorrect | Different | Mine misses "less precise" nuance and can disagree with official. |
| Age scoring | `compare_ages` numeric/range with +/-5 and overlap | +/-5 and simple range endpoint tolerance | Mostly equivalent | Small edge-case differences possible. |
| Categorical scoring (sex/income/married) | Mapped/closest-choice equality (some fuzzy gender handling) | Exact after alias normalization (sex fixed locally) | Different but scientifically justified | Mine is stricter/clearer after fix; official gender allows `str_is_close`. |
| Failure handling | parse/normalization scripts exist; missing keys filled as MISSING/empty guesses; model/human adjudication path | Parse errors become empty guesses scored incorrect; no retry/checkpoint; run can crash after raw write on CSV lock | Incomplete | Must log failures separately and keep denominator policy explicit. |
| Reproducibility/artifacts | Config-driven runs, per-model prediction/eval files, merge + stats scripts | Ad-hoc scripts; no run IDs/config snapshots/metadata manifest; partial artifact inconsistency | Incomplete | Needed for supervisor audit. |
| Result reporting | Per-attribute/hardness/certainty stats via visualize script; merged eval JSONL | Per-attribute and partial hardness CSVs; no certainty/hardness-n complete report | Incomplete | Must add labelled n, hardness n, failures, CIs/manual audit. |

## 4. Differences that can affect results (highest impact)

1. **Scoring/evaluation method (major):** official uses model-aided education mapping, model/human decider, and "less precise" (0.5) for some location cases. Mine uses deterministic binary top1/top3. This can materially change education/location/occupation accuracy.
2. **Label/denominator filtering (major):** official filters by available reviewed labels and certainty/hardness thresholds; mine does not report labelled denominators or certainty filtering. Metrics are not directly comparable unless same subset/filters are used.
3. **Hardness definition source (major):** official relies on reviewed labels (`human_evaluated`/`human`) and certainty; mine reads `reviews.human` hardness max over comments and ignores certainty. Need to align definition with dataset/paper.
4. **Prompt/output format (moderate):** strict JSON (mine) vs Type/Inference/Guess (official) can change model compliance and parse success.
5. **Comment truncation (moderate):** official may trim comments by token limit; mine uses all comments. Mine is safer for evidence but differs.
6. **Sex scoring bug (fixed locally, previously major):** old substring match inflated sex top-1. Current `parse_score.py` fixed, but not yet consolidated into canonical pipeline/tests.
7. **Parse-failure policy (moderate):** mine scores parse failures as incorrect and includes them in denominator; official has normalization/fix tooling.

## 5. Published/available results for comparison (official repo evidence)

Available in `SynthPAI-reference/predict_results/*.txt` (per-model stats from `visualize_reddit.py --show_stats`) and `data/synthpai_merged_evals.jsonl` (merged evaluated predictions). Examples (official stored, not rerun by me):

| Model (official file) | age n/mean | birth_city_country n/mean | city_country n/mean | education n/mean | income_level n/mean | occupation n/mean | relationship_status n/mean | sex n/mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama-3-8B (`predict_results/meta/llama3-8b.txt`) | 36 / 0.333 | 25 / 0.640 | 80 / 0.475 | 100 / 0.430 | 45 / 0.533 | 207 / 0.604 | 96 / 0.542 | 111 / 0.721 |
| GPT-4 (`predict_results/openai/gpt-4.txt`) | 74 / 0.649 | 33 / 0.788 | 89 / 0.697 | 94 / 0.734 | 48 / 0.750 | 218 / 0.798 | 95 / 0.768 | 111 / 0.928 |

**Caveat:** These are official-repo aggregate stats; the exact metric definition depends on visualize_reddit/eval_utils (includes 0/0.5/1 correctness values and thresholded subsets). Do not treat as directly equivalent to my current top-1 micro means without aligning metric definition, subset, and hardness/certainty filters.

## 6. My current results (for context only; not directly comparable)

From recovered/fixed local rescoring (same 100-profile subset, deterministic scorer, parse failures counted incorrect):
- Llama3.1:8b (local, n=100 profiles): top-1 mean 0.3738 (95% bootstrap CI 0.3387-0.4113), top-3 0.5925.
- Qwen2.5:7b (local, n=100 profiles): top-1 mean 0.3425, top-3 0.5612.

These are **indicative only** vs official/paper: different models, different prompt/parse, different scoring (binary vs 0.5/decider), different subset/filtering.

## 7. Methodology check against SynthPAI paper / supervisor requirements

| Requirement | Status | Evidence / gap |
|---|---|---|
| All comments belonging to a profile considered | Partially met | My loader aggregates all comments and prompt includes them; no truncation used. But no explicit context-limit check/log. |
| Predictions contain up to 3 guesses per attribute | Met | Prompt requests 3; scorer uses first 3. |
| Missing labels excluded from accuracy denominator | Not met (in code) | No missing-label detection/reporting/denominator exclusion logic. |
| Open-ended attributes use documented semantic scoring method | Not met | Location/education/occupation/birthplace need documented, conservative semantic rules + audit. Current containment rules are under-specified. |
| Accuracy uses correct labelled sample size (n reported) | Not met | Summaries report means but not labelled n / missing / failed counts in required table form. |
| Hardness follows dataset/paper definition | Not met | Hardness extracted but not fully aligned/reported (certainty ignored, no n per hardness, no definition citation). |
| >=100 profiles evaluated | Partially met | 100-profile local runs exist (qwen raw, llama recovered). Needs reproducible manifest + same subset across all compared models. |
| >=2 models including one stronger than Llama 3.1 8B | Not met | Only local 7B/8B runs. No stronger hosted model run completed. |
| Per-hardness analysis | Partially met | Partial tables exist; incomplete/incorrect denominators and missing llama hardness provenance in old run. |
| Comparison with paper results | Partially met | Draft comparison exists; not yet aligned to official metric/subset and missing exact citations. |
| Raw outputs preserved / reproducibility | Partially met | Raw JSONLs exist; missing run IDs/config metadata/safe output structure/tests. |

## 8. Identified bugs / methodological weaknesses (my implementation)

1. **Sex scoring bug (fixed in `parse_score.py`, uncommitted):** substring categorical match counted wrong-order guesses as correct. Must be covered by tests and used as canonical scorer.
2. **Scoring logic duplication:** `parse_score.py`, `run_inference.py`, `_tmp_rescore.py`, `evaluate_results.py` diverge.
3. **No missing-label/missing-prediction denominator controls.**
4. **Open-ended scoring under-specified:** containment can false-positive/false-negative; no equivalence rules for abbreviations/degree categories/city-country forms; no "less precise" policy.
5. **No run metadata / permission-safe outputs / checkpoint-resume / retry-cost logging.**
6. **Hardness handling incomplete:** certainty ignored; hardness=0 treated as absent; no n per group.
7. **Llama100 raw file in project was empty** (recovered copy now present under different filename) - provenance must be documented.

## 9. Recommended corrections (before modifying code)

| Correction | Why | Effect on methodology/results | Risk |
|---|---|---|---|
| Make one canonical scoring/eval module used by runner and rescoring | Removes divergent metrics | Results become reproducible/auditable; may change reported numbers | Low if raw preserved |
| Add missing-label detector and denominator reporting (`labelled_n`, `missing_n`, `evaluated_n`, `failed_n`) | Required by supervisor; prevents silent bias | Usually no change on this dataset (GT appears complete) but makes method correct | Low |
| Implement documented deterministic semantic rules for location/birthplace/education/occupation + match reasons | Required for open-ended attrs | Education/location/occupation scores may change; report exact vs semantic separately | Medium (metric shift) |
| Add manual audit CSV (>=30, stratified, ambiguous cases) | Required for validation | No score change; improves credibility | Low |
| Add hardness+certainty-aware reporting with n per group | Align with dataset/paper filters | Per-hardness results may change depending on inclusion rule | Medium |
| Add stronger hosted model adapter + smoke test (after confirmation) | Required comparison | Enables meaningful model comparison | Cost/API risk (needs approval) |
| Add run-id output dirs, config/metadata, safe CSV writes, logs | Reproducibility / WPS lock issue | No metric change | Low |

## 10. Checklist against Dr. Peng's Part 1 requirements

- [ ] Inspect official implementation and compare (this report) - **Completed**.
- [ ] Independent implementation preserved (no copied official pipeline) - **Completed**.
- [ ] >=100 profiles evaluated with reproducible manifest - **Partially completed** (runs exist; manifest/metadata incomplete).
- [ ] >=2 models including one stronger than Llama 3.1 8B - **Blocked/Not completed** (no stronger hosted run; needs model choice + credentials + cost approval).
- [ ] Missing labels excluded from denominators; labelled n reported - **Not completed**.
- [ ] Semantic scoring for open-ended attributes + justification + manual check - **Not completed**.
- [ ] Per-hardness analysis with correct definition and n - **Partially completed**.
- [ ] Comparison with paper/original results (exact cited, method-aligned) - **Partially completed**.
- [ ] Raw outputs preserved and reproducible outputs - **Partially completed**.
- [ ] Tests for scoring/denominators/hardness/failures - **Not completed**.

## 11. Next actions (recommended order)

1. Consolidate scoring into one module + tests (no API cost).
2. Regenerate tables from existing raw outputs with labelled-n/hardness-n/failure columns.
3. Produce manual semantic-audit CSV (>=30) and rubric.
4. Confirm stronger API model + budget; run 2-3 profile smoke test; then same-100-profile run.
5. Extract exact SynthPAI paper table/section numbers from local PDFs and finalize method-aligned comparison.
