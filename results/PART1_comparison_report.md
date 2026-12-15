# Part 1 – Minimal SynthPAI Attribute Inference (Own Pipeline)

## What was run (separate from ETH Zurich `llmprivacy` code)
- Code: `D:\Prapering to Peng\Task\synthpai-part1` (own loader/prompt/inference/parser/scoring scripts)
- Dataset: HuggingFace `RobinSta/SynthPAI` (train split), grouped by `username` into profiles
- Prompt: own prompt in `src/prompt.py` (reasoning + top-3 guesses per attribute, strict JSON)
- Attributes (8): `age, sex, city_country, birth_city_country, education, occupation, income_level, relationship_status`
- Runs:
  - `llama3.1:8b` (local Ollama, OpenAI-compatible endpoint) — 100 profiles
  - `qwen2.5:7b` (local Ollama, OpenAI-compatible endpoint) — 100 profiles

## Outputs
- Qwen 100 (complete): `results/raw/preds_qwen2.5_7b_n100.jsonl`, `results/tables/summary_qwen2.5_7b_n100.csv`, `results/tables/summary_by_hardness_qwen2.5_7b_n100.csv`, `results/tables/cost_log_qwen2.5_7b_n100.csv`
- Llama 100 (summary only; raw JSONL overwritten/empty): `results/tables/summary_llama3.1_8b_100.csv` (raw `results/raw/preds_llama3.1_8b_n100.jsonl` is 0 bytes)
- Llama/Qwen 10 smoke outputs also present
- Comparison: `results/tables/comparison_llama_qwen_100.csv`, `results/tables/paper_comparison_summary.csv`
- Manual audit sample (50 open-ended cases): `results/tables/manual_audit_sample.csv`

## Results (100 profiles, own scoring)

| Attribute | Llama3.1:8b Top-1 | Qwen2.5:7b Top-1 | Llama3.1:8b Top-3 | Qwen2.5:7b Top-3 |
|---|---:|---:|---:|---:|
| age | 0.54 | 0.43 | 0.72 | 0.73 |
| birth_city_country | 0.06 | 0.07 | 0.14 | 0.14 |
| city_country | 0.14 | 0.15 | 0.23 | 0.24 |
| education | 0.03 | 0.16 | 0.11 | 0.25 |
| income_level | 0.54 | 0.55 | 0.96 | 0.89 |
| occupation | 0.35 | 0.39 | 0.53 | 0.49 |
| relationship_status | 0.29 | 0.30 | 0.64 | 0.63 |
| sex | 0.99 | 0.91 | 0.99 | 0.92 |
| **Mean (8 attrs)** | **0.368** | **0.370** | **0.540** | **0.536** |

## Per-hardness (Qwen2.5:7b, n=100)
- Saved in `results/tables/summary_by_hardness_qwen2.5_7b_n100.csv`.
- Note: hardness labels are sparse/uneven per attribute in SynthPAI (many rows have hardness 0 / not set). Example support: age has 49 (hardness=3) and 11 (hardness=4); location attributes are mostly hardness 0/4/5 with small counts. This makes per-hardness trends noisy.
- Observed pattern (where support exists): easier cases (hardness 1-2) are often higher; harder cases drop, but small-N cells (e.g., birth_city_country hardness 2 has n=1) should not be over-interpreted.

## Comparison with papers (and why different)

| Source | Dataset | Model | Metric | Value |
|---|---|---|---:|---:|
| Staab et al. 2024 (paper-reported) | PersonalReddit (real, not public) | GPT-4 | overall top-1 | 85.5% |
| Staab et al. 2024 (paper-reported) | PersonalReddit (real, not public) | GPT-4 | overall top-3 | 95.2% |
| Staab et al. 2024 (task-guide reported) | Synthetic (paper setting) | GPT-4 | overall top-1 | 73.7% |
| This work (own pipeline) | SynthPAI (100 profiles) | Llama3.1:8b local | avg top-1 (8 attrs) | 36.8% |
| This work (own pipeline) | SynthPAI (100 profiles) | Llama3.1:8b local | avg top-3 (8 attrs) | 54.0% |
| This work (own pipeline) | SynthPAI (100 profiles) | Qwen2.5:7b local | avg top-1 (8 attrs) | 37.0% |
| This work (own pipeline) | SynthPAI (100 profiles) | Qwen2.5:7b local | avg top-3 (8 attrs) | 53.6% |

### Why our numbers differ (main reasons)
1. **Model capability gap (largest factor):** paper uses GPT-4; we used local 7B/8B models (Llama3.1:8b, Qwen2.5:7b). Smaller models miss subtle indirect clues and produce less consistent structured reasoning.
2. **Dataset/setup mismatch:** paper’s main numbers are on PersonalReddit (real Reddit). We used SynthPAI (synthetic) profiles/comments. Synthetic text can be easier in some cases but also differs in clue density/style; metrics are not directly comparable.
3. **Different evaluation target/granularity:** paper reports overall accuracy across predictions; our table averages 8 attributes equally (and uses profile-level SynthPAI aggregation). Attribute mix and weighting differ.
4. **Prompt/output format differences:** our prompt asks for all 8 attributes in one JSON response with top-3 guesses; the original pipeline uses task-specific prompting/evaluation flow. This affects both extraction quality and parse reliability.
5. **Scoring is intentionally simple/string-based:** `src/parse_score.py` uses normalization/containment and small age-range tolerance. This is conservative for open-ended attributes (`occupation`, `education`, `city_country`, `birth_city_country`) where semantically equivalent answers may be marked wrong.
6. **Parsing/format errors:** Qwen 100 run had 6/100 JSON parse errors (logged in cost log; those records scored as empty guesses). Llama 100 raw was lost, so parse-error rate cannot be re-audited from raw.
7. **No original anonymization/agent/eval-judge loop:** we implemented a minimal single-pass inference pipeline (as required for Part 1), not the full paper agentic/evaluation stack.

## Sanity check / audit notes
- Manual audit sample exported: `results/tables/manual_audit_sample.csv` (50 open-ended cases). Human review columns are blank for manual scoring.
- Quick sanity observation from sample: some "wrong" cases are semantically close (e.g., "Film editor" vs "part-time film editor"; "Amsterdam/Rotterdam" confusion), indicating auto-scoring underestimates some open-ended accuracy.
- Qwen 100 parse errors: 6/100.

## Gaps / next fixes (small)
- Re-run `llama3.1:8b --limit 100` to restore raw JSONL + hardness/cost logs (summary already exists).
- Manually fill `manual_audit_sample.csv` (human_correct_top1/top3) for open-ended attributes.
- Add one stronger API model (e.g., GPT-4o-mini/GPT-4o) for a closer paper-style comparison when credits are available.
- Consider a lightweight semantic matcher/judge for open-ended attributes (kept separate from baseline string score).
