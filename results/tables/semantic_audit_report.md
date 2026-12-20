# Semantic Audit Final Report (Prompt 9.1)

## Status: **INCOMPLETE — HUMAN DECISIONS PENDING**

No human decisions were invented. Raw predictions were not modified. Original automated decisions were preserved.

## Inputs inspected
- `results/tables/semantic_audit.csv` (source)
- `results/tables/semantic_audit_final.csv` (copy with `audit_status=PENDING_HUMAN_REVIEW`; automated decisions preserved)
- `results/tables/semantic_audit_summary.csv`
- `results/tables/semantic_audit_crosstab_model_vs_automated.csv`

## Current audit state (evidence)
- Total rows: **448**
- Human decisions pending: **448 / 448** (`human_decision=PENDING`)
- Reviewer rationales pending: **448 / 448** (`reviewer_rationale=PENDING`)
- Automated decisions (preserved): CORRECT=111, INCORRECT=337
- Models: llama3.1:8b=247, qwen2.5:7b=201
- Attributes (open-ended only): birth_city_country=93, city_country=96, education=158, occupation=101
- Match types: ambiguous=313, semantic=75, normalized=21, incorrect=22, exact=15, missing_prediction=2

## Sampling methodology (as recorded)
Deterministic seed=42; included all ambiguous + all semantic + all normalized + sampled exact/incorrect per attribute + random fill; open-ended attrs only; missing GT excluded. (See `semantic_audit_summary.csv` / generation script outputs.)

## Required analyses (blocked until human decisions are entered)
The following cannot be completed honestly until `human_decision` is filled for sampled rows:
- Automated-versus-human agreement (overall and by attribute) — **NOT COMPUTED** (no human labels).
- Disagreements by attribute — **NOT COMPUTED**.
- Overly permissive or restrictive scoring rules — **NOT ASSESSED** (needs adjudicated disagreements).
- Adjudication of ambiguous cases — **NOT DONE**.
- Final agreement metrics / confidence — **NOT COMPUTED**.

## Remaining work (concrete)
1. Human reviewer fills `human_decision` for all 448 rows (or a documented subset) in `results/tables/semantic_audit_final.csv` (values like CORRECT/INCORRECT/AMBIGUOUS per review guide) and adds `reviewer_rationale`.
2. Keep `automated_decision` unchanged.
3. Recompute agreement: overall % agreement, Cohen's kappa (if applicable), per-attribute agreement, confusion matrix (automated vs human).
4. Break down disagreements by attribute and match_type (especially `ambiguous` and `semantic`).
5. Identify rule patterns causing false positives/negatives; propose rule adjustments (do not apply to scored results without versioned rerun).
6. Document adjudication for ambiguous cases and final accepted decision.
7. Update this report with sample size actually reviewed and any exclusions.

## Sample size / methodology note
- Planned/audited sample: 448 open-ended prediction rows (deterministic). This is a **review sample**, not the full 800 prediction rows; it covers all ambiguous/semantic/normalized cases by design plus sampled exact/incorrect rows.
- Because human review is pending, no agreement rate is reported.

## Integrity statement
- No human decisions fabricated.
- No raw predictions modified.
- No Part 2 work performed.
