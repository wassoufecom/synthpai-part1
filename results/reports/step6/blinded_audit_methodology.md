# Blinded Stage 2 Audit — Option C (seed 42)

## Sampling design
- All semantic decisions included (auto-included)
- All normalized decisions included (auto-included)
- Random sample: 75 ambiguous, 75 incorrect, 25 exact
- Stratified by model and attribute (city_country, birth_city_country, education, occupation)
- Only labelled profiles (missing ground truth excluded)
- Random seed: 42
- Second reviewer copy: 66 rows (20% random sample)

## Row counts
- Total unique cases in blinded audit: 328
- Auto-included (probability 1.0): 213
- Sampled (probability < 1.0): 115

### By match type
- semantic: 136
- normalized: 27
- ambiguous: 71
- incorrect: 71
- exact: 23

### By model
- anthropic/claude-opus-5.5: 126
- llama3.1:8b: 63
- openai/gpt-6.3-astra: 104
- qwen2.5:7b: 35

## Inclusion probabilities
- semantic: 1.0 (all included)
- normalized: 1.0 (all included)
- ambiguous: 0.331858
- incorrect: 1.000000
- exact: 0.068120

## Deduplication
- Identical (attribute, ground_truth, prediction) items are shown once
- Each unique item maps back to all its raw scoring rows (n_raw_rows column)
- Total unique items: 328

## Files
- blinded_audit_rater.csv: case_id, attribute, ground_truth, prediction, label (empty), notes (empty)
- blinded_audit_key.csv: case_id, model, match_type, verdict, reason, inclusion_probability, n_raw_rows
- blinded_audit_second_reviewer.csv: random 20% of rater rows

## No labels filled
- The rater file has empty `label` and `notes` columns for human input
- No labels have been filled
