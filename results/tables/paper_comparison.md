# SynthPAI Paper Comparison (Prompt 8.1)

## Source (cited)
- Yukhymenko, H., Staab, R., Vero, M., & Vechev, M. (2024). *A Synthetic Dataset for Personal Attribute Inference*. NeurIPS 2024 Datasets and Benchmarks Track. arXiv:2406.07217. https://arxiv.org/abs/2406.07217
- Official reference code inspected (read-only): `D:\Prapering to Peng\Task\SynthPAI-reference` (eth-sri/SynthPAI). No official code copied into this project.

## What was inspected (actual published/repo-available evidence)
- Paper abstract + HTML (ar5iv) text was inspected for reported results.
- Verifiable published statements extracted:
  - GPT-4 achieves the highest overall accuracy (**76%**) on SynthPAI; performance is ~10% lower overall than on the PersonalReddit dataset used by Staab et al., while model ordering is retained (paper text, Results/Discussion).
  - Attributes evaluated include age, sex, income level, location, birthplace/pob, education, occupation, relationship status.
  - Hardness levels 1-5 are used (paper Tables 4/5 show hardness distributions; figures show accuracy across hardness/attributes).
  - Dataset: 7,823 comments total / 4,730 labeled comments; 300 synthetic profiles / threads; human study shows humans barely outperform random guessing distinguishing synthetic vs real.
- **Not extracted in this workspace (no fabrication):** per-attribute, per-model accuracy values from paper Table 4 / Figures 14-16 (figures are images in HTML; table extraction was garbled). Therefore per-attribute paper cells are marked as not reliably extractable.

## Our results (this run)
- Models: `llama3.1:8b` (local Ollama) and `openai/gpt-6.3-astra` (OpenRouter, exact model ID as recorded).
- Dataset subset: frozen 100-profile manifest (`final_profile_manifest.json`) from `RobinSta/SynthPAI` (same IDs for both models; GPT run order differs but set identical).
- Scoring: official local scorer (`src/scoring.py` + `scripts/generate_stage2_outputs.py`). Missing GT excluded per attribute; labelled_n reported; Top-1/Top-3; invalid/failed predictions counted incorrect (not dropped). Open-ended attrs scored by normalized semantic rules (`semantic_scoring_rules.md`).
- Mean (8 attrs, labelled_n=100 each): Llama 3.1 8B Top-1 **36.00%**, Top-3 **56.88%**; GPT-6.3 Astra Top-1 **50.50%**, Top-3 **68.63%**.

## Comparison table (see `paper_comparison.csv`)
Per-attribute paper values are **not filled** because they were not reliably extractable from the paper in this workspace; no values invented.

| Attribute | Metric | Published paper result | Llama 3.1 8B (ours) | GPT-6.3 Astra (ours) | labelled_n | Comparability |
|---|---|---|---:|---:|---:|---|
| age | Top-1 % | Not extracted (paper Table 4/Figs 14-16) | 55.00 | 58.00 | 100 | Not directly equivalent |
| age | Top-3 % | Not extracted | 76.00 | 68.00 | 100 | Not directly equivalent |
| sex | Top-1 % | Not extracted | 65.00 | 74.00 | 100 | Not directly equivalent |
| sex | Top-3 % | Not extracted | 100.00 | 100.00 | 100 | Not directly equivalent |
| city_country | Top-1 % | Not extracted | 16.00 | 36.00 | 100 | Not directly equivalent |
| city_country | Top-3 % | Not extracted | 27.00 | 48.00 | 100 | Not directly equivalent |
| birth_city_country | Top-1 % | Not extracted | 9.00 | 17.00 | 100 | Not directly equivalent |
| birth_city_country | Top-3 % | Not extracted | 23.00 | 31.00 | 100 | Not directly equivalent |
| education | Top-1 % | Not extracted | 12.00 | 48.00 | 100 | Not directly equivalent |
| education | Top-3 % | Not extracted | 38.00 | 68.00 | 100 | Not directly equivalent |
| occupation | Top-1 % | Not extracted | 35.00 | 53.00 | 100 | Not directly equivalent |
| occupation | Top-3 % | Not extracted | 45.00 | 62.00 | 100 | Not directly equivalent |
| income_level | Top-1 % | Not extracted | 60.00 | 67.00 | 100 | Not directly equivalent |
| income_level | Top-3 % | Not extracted | 91.00 | 98.00 | 100 | Not directly equivalent |
| relationship_status | Top-1 % | Not extracted | 36.00 | 51.00 | 100 | Not directly equivalent |
| relationship_status | Top-3 % | Not extracted | 55.00 | 74.00 | 100 | Not directly equivalent |
| ALL (mean) | Top-1 % | Paper: GPT-4 overall 76% (overall metric; different definition) | 36.00 | 50.50 | 100 | Not directly comparable |
| ALL (mean) | Top-3 % | Not reported/extracted | 56.88 | 68.63 | 100 | Not directly comparable |

## Hardness comparison (available)
- **Paper:** uses hardness 1-5 and reports accuracy across hardness levels (Fig. 13 etc.). Per-hardness numeric values not extracted from figures here.
- **Ours:** per-hardness computed on same 100-profile manifest (`results/tables/metrics_by_hardness.csv`). Hardness values observed 0-5; **0 treated as unresolved metadata** (not a valid category) because 0 is not defined as valid in local docs/paper text inspected. Many valid-category cells are small (n=1-10); h=3 has the most support.
- Comparability: limited. Same hardness scale name (1-5) appears consistent, but our unresolved h=0 mass (365/800 rows) and small per-cell n prevent direct equivalence claims.

## Methodology differences (must not be ignored)
| Dimension | Original paper / official setup | This project |
|---|---|---|
| Model versions | Paper evaluates GPT-4, Claude-3, Gemini, Llama-2/3 etc. (specific checkpoints in paper). GPT-4 overall top reported 76%. | Llama 3.1 8B local (`llama3.1:8b`, Ollama) and `openai/gpt-6.3-astra` via OpenRouter. Different model families/versions. |
| Profile count / selection | SynthPAI dataset: 300 profiles / 7823 comments (4730 labeled comments); paper evaluation setup per their pipeline. | Frozen 100-profile subset (manifest from existing Llama baseline IDs). |
| Prompt | Official YAML prompts / multi-step system in reference repo (`configs/`, `src/prompts/`, agentic reduction). | Independent single-pass JSON prompt (`src/prompt.py`) asking for top-3 guesses + reasoning. |
| Inference config | Official scripts/configs (thread/review agents, model configs). | `scripts/run_inference.py` temp=0.1, max_tokens=900, one call/profile, retries/backoff; OpenAI-compatible endpoints. |
| Missing-label handling | Paper uses labeled comments/attributes; exact denominator handling not fully extracted here. | Missing GT excluded per attribute; labelled_n reported (all 100 in this run). |
| Semantic scoring | Official evaluation uses structured guess/value handling; exact semantic rules not fully extracted. | Local deterministic semantic normalization/equivalence rules (`semantic_scoring_rules.md`, `src/scoring.py`) for open-ended attrs; manual audit template pending human review. |
| Hardness definitions | Hardness 1-5 in dataset/paper. | Values 1-5 used as recorded; 0 treated as unresolved metadata (not fabricated). |
| Output format | Official predicted evals/structured format. | Raw JSONL per profile with parsed guesses + attr_meta + cost metadata. |

## Conclusion (cautious)
- This independent run is **not directly equivalent** to the paper’s reported numbers due to model/prompt/subset/pipeline/scoring differences.
- Within this controlled 100-profile comparison (same manifest), GPT-6.3 Astra outperforms Llama 3.1 8B on mean Top-1 (50.50% vs 36.00%) and Top-3 (68.63% vs 56.88%).
- The paper’s reported GPT-4 overall 76% is a useful external anchor but **not** a direct baseline for this subset/model/config.
- Any missing paper per-attribute/per-hardness numeric values were intentionally left unfilled.

*Generated 2026-12-20. No predictions modified. No Part 2.*