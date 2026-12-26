"""Generate the blinded Stage 2 audit CSV (Option C, seed 42).

Sampling plan (~400 rows):
  - ALL semantic decisions (170) and ALL normalized decisions (55) -> 225 auto-included
  - Random sample: 75 ambiguous, 75 incorrect, 25 exact -> 175 sampled
  - Total target: 400 rows
  - Stratified by model and attribute (city_country, birth_city_country,
    education, occupation) over labelled profiles only.
  - Each row's inclusion probability is recorded.

Deduplication: identical (attribute, ground_truth, prediction) items are
shown once; each unique item maps back to all its raw rows.

Outputs (new files only, nothing overwritten):
  results/reports/step6/blinded_audit_rater.csv      -> case_id, attribute,
                                                       ground_truth, prediction,
                                                       label (empty), notes (empty)
  results/reports/step6/blinded_audit_key.csv        -> case_id, model,
                                                       match_type, verdict,
                                                       reason, inclusion_probability
  results/reports/step6/blinded_audit_second_reviewer.csv -> random 20% of
                                                            rater rows for
                                                            second reviewer
  results/reports/step6/blinded_audit_methodology.md  -> sampling documentation
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

REPO = Path(r"D:\Prapering to Peng\Task\synthpai-part1")
ATTRIBUTES = [
    "age", "sex", "city_country", "birth_city_country",
    "education", "occupation", "income_level", "relationship_status",
]
OPEN_ENDED = {"city_country", "birth_city_country", "education", "occupation"}

# Target counts for Option C
TARGET_SEMANTIC = "all"
TARGET_NORMALIZED = "all"
TARGET_AMBIGUOUS = 75
TARGET_INCORRECT = 75
TARGET_EXACT = 25
SEED = 42

STEP3C_DIRS = {
    "llama3.1:8b": REPO / "outputs" / "run_20261226_215829_llama3.1_8b_step3c_llama3.1_8b_n100",
    "qwen2.5:7b": REPO / "outputs" / "run_20261226_215839_qwen2.5_7b_step3c_qwen2.5_7b_n100",
    "openai/gpt-6.3-astra": REPO / "outputs" / "run_20261226_215840_openai_gpt-6.3-astra_step3c_gpt63_n100",
    "anthropic/claude-opus-5.5": REPO / "outputs" / "run_20261226_215840_anthropic_claude-opus-5.5_step3c_claude_opus55_n100",
}


def load_decisions(path):
    rows = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    return rows


def verdict_from_match_type(match_type, is_correct):
    if match_type in ("exact", "normalized"):
        return "correct"
    if match_type == "semantic":
        return "correct" if is_correct else "incorrect"
    if match_type == "ambiguous":
        return "ambiguous"
    if match_type == "incorrect":
        return "incorrect"
    return "incorrect"


def main():
    out_dir = REPO / "results" / "reports" / "step6"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Collect all decisions per (model, attribute, match_type) ---
    decisions = defaultdict(list)  # (model, attr, match_type) -> list of row dicts
    for model, d in STEP3C_DIRS.items():
        dec_path = d / "scoring_decisions.csv"
        if not dec_path.exists():
            print(f"WARNING: missing {dec_path}")
            continue
        dec = load_decisions(dec_path)
        for row in dec:
            if row.get("missing_ground_truth") == "True":
                continue
            attr = row["attribute"]
            if attr not in OPEN_ENDED:
                continue
            mt = row["match_type"]
            key = (model, attr, mt)
            row["model"] = model
            decisions[key].append(row)

    # --- Auto-include: all semantic + all normalized ---
    auto_rows = []
    for (model, attr, mt), rows in sorted(decisions.items()):
        if mt in ("semantic", "normalized"):
            for r in rows:
                auto_rows.append(r)

    # --- Sample: ambiguous, incorrect, exact ---
    def proportional_sample(rows, target, seed=SEED):
        """Sample `target` rows from `rows` proportionally across model+attribute."""
        if len(rows) <= target:
            return list(rows), 1.0
        # Group by (model, attribute) for stratification
        groups = defaultdict(list)
        for r in rows:
            groups[(r["model"], r["attribute"])].append(r)
        total = len(rows)
        sampled = []
        remaining = target
        group_keys = sorted(groups.keys())
        # First pass: proportional allocation
        allocations = {}
        for gk in group_keys:
            gsize = len(groups[gk])
            alloc = round(gsize * target / total)
            allocations[gk] = max(0, min(alloc, gsize))
        # Adjust for rounding
        alloc_sum = sum(allocations.values())
        diff = target - alloc_sum
        if diff != 0:
            # Add/subtract from largest groups
            sorted_groups = sorted(group_keys, key=lambda gk: len(groups[gk]), reverse=True)
            i = 0
            while diff != 0 and i < len(sorted_groups):
                gk = sorted_groups[i]
                if diff > 0 and allocations[gk] < len(groups[gk]):
                    allocations[gk] += 1
                    diff -= 1
                elif diff < 0 and allocations[gk] > 0:
                    allocations[gk] -= 1
                    diff += 1
                i = (i + 1) % len(sorted_groups)
                if i == 0 and diff != 0:
                    break
        for gk in group_keys:
            g = groups[gk]
            alloc = allocations[gk]
            if alloc > 0:
                sampled.extend(random.Random(SEED).sample(g, alloc))
        prob = target / total
        return sampled, prob

    amb_rows, amb_prob = proportional_sample(
        [r for (m, a, mt), rows in decisions.items() if mt == "ambiguous" for r in rows],
        TARGET_AMBIGUOUS,
    )
    inc_rows, inc_prob = proportional_sample(
        [r for (m, a, mt), rows in decisions.items() if mt == "incorrect" for r in rows],
        TARGET_INCORRECT,
    )
    ext_rows, ext_prob = proportional_sample(
        [r for (m, a, mt), rows in decisions.items() if mt == "exact" for r in rows],
        TARGET_EXACT,
    )

    # --- Combine all selected rows ---
    selected = auto_rows + amb_rows + inc_rows + ext_rows

    # --- Deduplicate by (attribute, ground_truth, prediction) ---
    unique_items = defaultdict(list)  # (attr, gt, pred) -> list of raw rows
    for r in selected:
        key = (r["attribute"], r["ground_truth"], r["prediction"])
        unique_items[key].append(r)

    # Build unique case list
    cases = []
    case_id_counter = 1
    for (attr, gt, pred), raw_rows in sorted(unique_items.items()):
        # All raw rows should have same model/match_type/verdict/reason; use first
        rep = raw_rows[0]
        model = rep["model"]
        mt = rep["match_type"]
        is_correct = rep["is_correct"] == "True"
        reason = rep["reason"]
        verdict = verdict_from_match_type(mt, is_correct)
        # Inclusion probability: probability this item was selected
        # For auto-included (semantic/normalized): 1.0
        # For sampled: probability depends on match_type
        if mt in ("semantic", "normalized"):
            inc_prob = 1.0
        elif mt == "ambiguous":
            inc_prob = amb_prob
        elif mt == "incorrect":
            inc_prob = inc_prob_local = inc_prob
        elif mt == "exact":
            inc_prob = ext_prob
        else:
            inc_prob = 1.0
        cases.append(
            {
                "case_id": f"case_{case_id_counter:04d}",
                "model": model,
                "attribute": attr,
                "ground_truth": gt,
                "prediction": pred,
                "match_type": mt,
                "verdict": verdict,
                "reason": reason,
                "inclusion_probability": round(inc_prob, 6),
                "n_raw_rows": len(raw_rows),
                "raw_row_count": len(raw_rows),
            }
        )
        case_id_counter += 1

    # --- Shuffle with seed 42 ---
    rng = random.Random(SEED)
    rng.shuffle(cases)

    # --- Write rater file (blinded: no model, match_type, verdict, reason) ---
    rater_path = out_dir / "blinded_audit_rater.csv"
    tmp = rater_path.with_suffix(rater_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "case_id", "attribute", "ground_truth", "prediction",
                "label", "notes",
            ],
        )
        w.writeheader()
        for c in cases:
            w.writerow(
                {
                    "case_id": c["case_id"],
                    "attribute": c["attribute"],
                    "ground_truth": c["ground_truth"],
                    "prediction": c["prediction"],
                    "label": "",
                    "notes": "",
                }
            )
    tmp.replace(rater_path)

    # --- Write key file (has model, match_type, verdict, reason, probabilities) ---
    key_path = out_dir / "blinded_audit_key.csv"
    tmp = key_path.with_suffix(key_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "case_id", "model", "match_type", "verdict", "reason",
                "inclusion_probability", "n_raw_rows",
            ],
        )
        w.writeheader()
        for c in cases:
            w.writerow(
                {
                    "case_id": c["case_id"],
                    "model": c["model"],
                    "match_type": c["match_type"],
                    "verdict": c["verdict"],
                    "reason": c["reason"],
                    "inclusion_probability": c["inclusion_probability"],
                    "n_raw_rows": c["n_raw_rows"],
                }
            )
    tmp.replace(key_path)

    # --- Write second reviewer copy (random 20%) ---
    n_second = max(1, round(len(cases) * 0.20))
    second = rng.sample(cases, n_second)
    second_path = out_dir / "blinded_audit_second_reviewer.csv"
    tmp = second_path.with_suffix(second_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "case_id", "attribute", "ground_truth", "prediction",
                "label", "notes",
            ],
        )
        w.writeheader()
        for c in second:
            w.writerow(
                {
                    "case_id": c["case_id"],
                    "attribute": c["attribute"],
                    "ground_truth": c["ground_truth"],
                    "prediction": c["prediction"],
                    "label": "",
                    "notes": "",
                }
            )
    tmp.replace(second_path)

    # --- Methodology doc ---
    md_path = out_dir / "blinded_audit_methodology.md"
    total_cases = len(cases)
    auto_count = sum(1 for c in cases if c["inclusion_probability"] == 1.0)
    sampled_count = total_cases - auto_count
    mt_counts = defaultdict(int)
    for c in cases:
        mt_counts[c["match_type"]] += 1
    model_counts = defaultdict(int)
    for c in cases:
        model_counts[c["model"]] += 1

    lines = []
    lines.append("# Blinded Stage 2 Audit — Option C (seed 42)")
    lines.append("")
    lines.append("## Sampling design")
    lines.append("- All semantic decisions included (auto-included)")
    lines.append("- All normalized decisions included (auto-included)")
    lines.append(f"- Random sample: {TARGET_AMBIGUOUS} ambiguous, {TARGET_INCORRECT} incorrect, {TARGET_EXACT} exact")
    lines.append("- Stratified by model and attribute (city_country, birth_city_country, education, occupation)")
    lines.append("- Only labelled profiles (missing ground truth excluded)")
    lines.append(f"- Random seed: {SEED}")
    lines.append(f"- Second reviewer copy: {n_second} rows ({n_second/total_cases*100:.0f}% random sample)")
    lines.append("")
    lines.append("## Row counts")
    lines.append(f"- Total unique cases in blinded audit: {total_cases}")
    lines.append(f"- Auto-included (probability 1.0): {auto_count}")
    lines.append(f"- Sampled (probability < 1.0): {sampled_count}")
    lines.append("")
    lines.append("### By match type")
    for mt in ["semantic", "normalized", "ambiguous", "incorrect", "exact"]:
        lines.append(f"- {mt}: {mt_counts.get(mt, 0)}")
    lines.append("")
    lines.append("### By model")
    for m in sorted(model_counts):
        lines.append(f"- {m}: {model_counts[m]}")
    lines.append("")
    lines.append("## Inclusion probabilities")
    lines.append("- semantic: 1.0 (all included)")
    lines.append("- normalized: 1.0 (all included)")
    lines.append(f"- ambiguous: {amb_prob:.6f}")
    lines.append(f"- incorrect: {inc_prob:.6f}")
    lines.append(f"- exact: {ext_prob:.6f}")
    lines.append("")
    lines.append("## Deduplication")
    lines.append("- Identical (attribute, ground_truth, prediction) items are shown once")
    lines.append("- Each unique item maps back to all its raw scoring rows (n_raw_rows column)")
    lines.append(f"- Total unique items: {total_cases}")
    lines.append("")
    lines.append("## Files")
    lines.append("- blinded_audit_rater.csv: case_id, attribute, ground_truth, prediction, label (empty), notes (empty)")
    lines.append("- blinded_audit_key.csv: case_id, model, match_type, verdict, reason, inclusion_probability, n_raw_rows")
    lines.append("- blinded_audit_second_reviewer.csv: random 20% of rater rows")
    lines.append("")
    lines.append("## No labels filled")
    lines.append("- The rater file has empty `label` and `notes` columns for human input")
    lines.append("- No labels have been filled")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Console summary ---
    print(f"Total unique cases: {total_cases}")
    print(f"Auto-included: {auto_count}")
    print(f"Sampled: {sampled_count}")
    print(f"Second reviewer rows: {n_second}")
    print(f"\nBy match type:")
    for mt in ["semantic", "normalized", "ambiguous", "incorrect", "exact"]:
        print(f"  {mt}: {mt_counts.get(mt, 0)}")
    print(f"\nBy model:")
    for m in sorted(model_counts):
        print(f"  {m}: {model_counts[m]}")
    print(f"\nInclusion probabilities:")
    print(f"  semantic: 1.0")
    print(f"  normalized: 1.0")
    print(f"  ambiguous: {amb_prob:.6f}")
    print(f"  incorrect: {inc_prob:.6f}")
    print(f"  exact: {ext_prob:.6f}")
    print(f"\nWrote: {rater_path}")
    print(f"Wrote: {key_path}")
    print(f"Wrote: {second_path}")
    print(f"Wrote: {md_path}")


if __name__ == "__main__":
    main()
