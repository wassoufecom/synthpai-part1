"""Generate Stage 2 evaluation outputs from existing raw predictions (no inference).

Produces a timestamped output directory with required Dr. Peng Stage 2 artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

# Allow running as: python scripts/generate_stage2_outputs.py
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scoring import ATTRIBUTES, OPEN_ENDED_ATTRIBUTES, is_missing_value, score_education, score_value


def safe_name(text: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in str(text))


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    tmp.replace(path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, help="Raw predictions JSONL (existing run)")
    ap.add_argument("--out-root", default="outputs", help="Root output directory")
    ap.add_argument("--run-name", default="", help="Optional run name suffix")
    ap.add_argument("--manual-audit-size", type=int, default=30)
    args = ap.parse_args()

    preds_path = Path(args.preds)
    records = load_jsonl(preds_path)
    if not records:
        raise SystemExit(f"No records found in {preds_path}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model = safe_name(records[0].get("model", "model"))
    suffix = f"_{safe_name(args.run_name)}" if args.run_name else ""
    out_dir = ensure_dir(Path(args.out_root) / f"run_{ts}_{model}{suffix}")

    log_path = out_dir / "execution.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
    )
    log = logging.getLogger("stage2")
    log.info("Loading predictions: %s", preds_path)
    log.info("Records: %s", len(records))

    # Preserve raw responses separately (copy source raw file).
    raw_copy = out_dir / "raw_predictions.jsonl"
    shutil.copy2(preds_path, raw_copy)

    parsed_rows: list[dict[str, Any]] = []
    scoring_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    hardness_rows: list[dict[str, Any]] = []

    # Missing-label analysis per attribute.
    missing_stats = {
        a: {
            "attribute": a,
            "total_profiles": 0,
            "labelled_profiles_n": 0,
            "missing_labels": 0,
            "successful_predictions": 0,
            "failed_predictions": 0,
            "prediction_coverage_pct": 0.0,
        }
        for a in ATTRIBUTES
    }

    for rec in records:
        username = rec.get("username")
        model_name = rec.get("model")
        gt = rec.get("ground_truth") or {}
        pred = rec.get("parsed") or {}
        parse_error = rec.get("parse_error")
        attr_meta = rec.get("attr_meta") or {}

        for attr in ATTRIBUTES:
            total_gt_present = attr in gt
            gt_val = gt.get(attr)
            missing_gt = (not total_gt_present) or is_missing_value(gt_val)
            ms = missing_stats[attr]
            ms["total_profiles"] += 1
            if missing_gt:
                ms["missing_labels"] += 1
            else:
                ms["labelled_profiles_n"] += 1

            item = pred.get(attr, {}) if isinstance(pred, dict) else {}
            guesses = item.get("guesses", []) if isinstance(item, dict) else []
            if not isinstance(guesses, list):
                guesses = [guesses]
            guesses = guesses[:3]
            has_prediction = len(guesses) > 0 and any(not is_missing_value(g) for g in guesses)
            pred_failed = (parse_error is not None) or (not has_prediction)

            if not missing_gt:
                if pred_failed:
                    ms["failed_predictions"] += 1
                else:
                    ms["successful_predictions"] += 1

            parsed_rows.append(
                {
                    "username": username,
                    "model": model_name,
                    "attribute": attr,
                    "ground_truth": gt_val,
                    "missing_ground_truth": missing_gt,
                    "parse_error": parse_error,
                    "prediction_failed": pred_failed,
                    "n_guesses": len(guesses),
                    "guess1": guesses[0] if len(guesses) > 0 else "",
                    "guess2": guesses[1] if len(guesses) > 1 else "",
                    "guess3": guesses[2] if len(guesses) > 2 else "",
                    "raw_response_present": bool(rec.get("raw_response")),
                }
            )

            # Score only labelled profiles for accuracy; keep missing as excluded rows.
            decisions = [score_value(attr, gt_val, g) for g in guesses]
            top1 = bool(decisions[0].is_correct) if decisions else False
            top3 = bool(any(d.is_correct for d in decisions))
            level_only_top1: bool | None = None
            level_only_top3: bool | None = None
            if attr == "education":
                level_only_decisions = [score_education(gt_val, g, mode="level_only") for g in guesses]
                level_only_top1 = bool(level_only_decisions[0].is_correct) if level_only_decisions else False
                level_only_top3 = bool(any(d.is_correct for d in level_only_decisions))
            hardness = (attr_meta.get(attr) or {}).get("hardness", 0)
            certainty = (attr_meta.get(attr) or {}).get("certainty", 0)

            for rank, (g, d) in enumerate(zip(guesses, decisions), start=1):
                scoring_rows.append(
                    {
                        "username": username,
                        "model": model_name,
                        "attribute": attr,
                        "rank": rank,
                        "ground_truth": gt_val,
                        "prediction": g,
                        "missing_ground_truth": missing_gt,
                        "prediction_failed": pred_failed,
                        "is_correct": d.is_correct,
                        "match_type": d.match_type,
                        "reason": d.reason,
                        "normalized_ground_truth": d.normalized_gt,
                        "normalized_prediction": d.normalized_pred,
                        "hardness": hardness,
                        "certainty": certainty,
                    }
                )
            if not guesses:
                # keep a row for failed/empty prediction
                scoring_rows.append(
                    {
                        "username": username,
                        "model": model_name,
                        "attribute": attr,
                        "rank": 1,
                        "ground_truth": gt_val,
                        "prediction": "",
                        "missing_ground_truth": missing_gt,
                        "prediction_failed": pred_failed,
                        "is_correct": False,
                        "match_type": "missing_prediction",
                        "reason": "no prediction guesses parsed",
                        "normalized_ground_truth": "" if missing_gt else str(gt_val),
                        "normalized_prediction": "",
                        "hardness": hardness,
                        "certainty": certainty,
                    }
                )

            hardness_rows.append(
                {
                    "username": username,
                    "model": model_name,
                    "attribute": attr,
                    "hardness": hardness,
                    "certainty": certainty,
                    "missing_ground_truth": missing_gt,
                    "prediction_failed": pred_failed,
                    "top1": top1,
                    "top3": top3,
                    "top1_level_only": level_only_top1 if attr == "education" else None,
                    "top3_level_only": level_only_top3 if attr == "education" else None,
                }
            )

    # Missing label report CSV
    for a, ms in missing_stats.items():
        labelled = ms["labelled_profiles_n"]
        ms["prediction_coverage_pct"] = round((ms["successful_predictions"] / labelled * 100), 4) if labelled else 0.0
        missing_rows.append(ms)

    # Accuracy by attribute (labelled only). Always emit a row per attribute (even if labelled_n==0).
    acc_rows = []
    by_attr = defaultdict(list)
    for r in hardness_rows:
        if not r["missing_ground_truth"]:
            by_attr[(r["model"], r["attribute"])].append(r)
    model_name = records[0].get("model")
    for attr in ATTRIBUTES:
        items = by_attr.get((model_name, attr), [])
        n = len(items)
        top1_correct = sum(1 for x in items if x["top1"])
        top3_correct = sum(1 for x in items if x["top3"])
        failed = sum(1 for x in items if x["prediction_failed"])
        success = n - failed
        entry = {
            "model": model_name,
            "attribute": attr,
            "labelled_n": n,
            "successful_predictions": success,
            "failed_predictions": failed,
            "prediction_coverage_pct": round((success / n * 100), 4) if n else 0.0,
            "top1_correct": top1_correct,
            "top3_correct": top3_correct,
            "top1_accuracy": round(top1_correct / n, 6) if n else None,
            "top1_accuracy_pct": round(top1_correct / n * 100, 4) if n else None,
            "top3_accuracy": round(top3_correct / n, 6) if n else None,
            "top3_accuracy_pct": round(top3_correct / n * 100, 4) if n else None,
            "education_level_only_top1_correct": None,
            "education_level_only_top3_correct": None,
            "education_level_only_top1_accuracy": None,
            "education_level_only_top1_accuracy_pct": None,
            "education_level_only_top3_accuracy": None,
            "education_level_only_top3_accuracy_pct": None,
        }
        if attr == "education" and n:
            level_only_items = [x for x in items if x["top1_level_only"] is not None]
            level_only_top1_correct = sum(1 for x in level_only_items if x["top1_level_only"])
            level_only_top3_correct = sum(1 for x in level_only_items if x["top3_level_only"])
            entry.update(
                {
                    "education_level_only_top1_correct": level_only_top1_correct,
                    "education_level_only_top3_correct": level_only_top3_correct,
                    "education_level_only_top1_accuracy": round(level_only_top1_correct / n, 6),
                    "education_level_only_top1_accuracy_pct": round(level_only_top1_correct / n * 100, 4),
                    "education_level_only_top3_accuracy": round(level_only_top3_correct / n, 6),
                    "education_level_only_top3_accuracy_pct": round(level_only_top3_correct / n * 100, 4),
                }
            )
        acc_rows.append(entry)

    # Hardness analysis (labelled only; include hardness=0 as explicit group)
    hard_acc_rows = []
    by_hard = defaultdict(list)
    for r in hardness_rows:
        if not r["missing_ground_truth"]:
            by_hard[(r["model"], r["attribute"], r["hardness"])].append(r)
    for (model_name, attr, hardness), items in sorted(by_hard.items()):
        n = len(items)
        hard_acc_rows.append(
            {
                "model": model_name,
                "attribute": attr,
                "hardness": hardness,
                "labelled_n": n,
                "top1_correct": sum(1 for x in items if x["top1"]),
                "top3_correct": sum(1 for x in items if x["top3"]),
                "top1_accuracy": round(sum(1 for x in items if x["top1"]) / n, 6) if n else None,
                "top3_accuracy": round(sum(1 for x in items if x["top3"]) / n, 6) if n else None,
            }
        )

    # Manual audit (actual prediction decisions, open-ended only)
    audit_candidates = []
    for r in scoring_rows:
        if r["missing_ground_truth"]:
            continue
        if r["attribute"] not in OPEN_ENDED_ATTRIBUTES:
            continue
        audit_candidates.append(r)
    # Stratified-ish selection by attribute then match_type.
    buckets = defaultdict(list)
    for r in audit_candidates:
        buckets[(r["attribute"], r["match_type"])].append(r)
    selected = []
    for key in sorted(buckets.keys()):
        items = buckets[key]
        # deterministic pick: first and middle when available
        picks = [items[0]]
        if len(items) > 2:
            picks.append(items[len(items)//2])
        for p in picks:
            if len(selected) < args.manual_audit_size and p not in selected:
                selected.append(p)
    # fill remaining
    for r in audit_candidates:
        if len(selected) >= args.manual_audit_size:
            break
        if r not in selected:
            selected.append(r)
    audit_rows = []
    for r in selected[: args.manual_audit_size]:
        audit_rows.append(
            {
                "username": r["username"],
                "model": r["model"],
                "attribute": r["attribute"],
                "rank": r["rank"],
                "ground_truth": r["ground_truth"],
                "prediction": r["prediction"],
                "match_type": r["match_type"],
                "auto_decision_correct": r["is_correct"],
                "auto_reason": r["reason"],
                "human_decision_correct": "",
                "human_notes": "",
            }
        )

    # Write outputs
    write_csv(out_dir / "missing_label_analysis.csv", missing_rows)
    write_csv(out_dir / "accuracy_by_attribute.csv", acc_rows)
    write_csv(out_dir / "accuracy_by_hardness.csv", hard_acc_rows)
    write_csv(out_dir / "parsed_predictions.csv", parsed_rows)
    write_csv(out_dir / "scoring_decisions.csv", scoring_rows)
    write_csv(
        out_dir / "manual_scoring_audit.csv",
        audit_rows,
        [
            "username",
            "model",
            "attribute",
            "rank",
            "ground_truth",
            "prediction",
            "match_type",
            "auto_decision_correct",
            "auto_reason",
            "human_decision_correct",
            "human_notes",
        ]
        if not audit_rows
        else None,
    )

    # Missing label report
    report_lines = ["# Missing Label Report", "", f"Source: `{preds_path}`", "", "| Attribute | Total profiles | Labelled n | Missing labels | Successful predictions | Failed predictions | Prediction coverage % |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in missing_rows:
        report_lines.append(f"| {r['attribute']} | {r['total_profiles']} | {r['labelled_profiles_n']} | {r['missing_labels']} | {r['successful_predictions']} | {r['failed_predictions']} | {r['prediction_coverage_pct']} |")
    report_lines += ["", "## Notes", "- Missing ground-truth labels are excluded from accuracy denominators.", "- Failed/empty predictions on labelled profiles are counted as incorrect for primary end-to-end accuracy.", "- No failed predictions were silently removed."]
    (out_dir / "missing_label_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    methodology = """# Semantic Scoring Methodology (Stage 2)

## Scope
Deterministic, conservative scoring for open-ended attributes: `city_country`, `birth_city_country`, `education`, `occupation`.
Closed/categorical attributes (`age`, `sex`, `income_level`, `relationship_status`) use constrained normalization rules.

## General rules
1. **Missing GT**: if ground truth is None/empty/NaN/unknown/N/A, exclude from accuracy denominator.
2. **Missing/failed prediction**: counted as incorrect for primary end-to-end accuracy (not silently dropped).
3. **Top-1**: rank 1 guess correct.
4. **Top-3**: any of first 3 guesses correct.

## Match types
- `exact`: normalized-equivalent exact string match.
- `normalized`: same after deterministic normalization/alias mapping.
- `semantic`: conservative rule-based equivalence (not fuzzy-similarity-only).
- `ambiguous`: related but not safely equivalent (scored incorrect).
- `incorrect`: no acceptable match.
- `missing_prediction`: no usable prediction.
- `missing_gt`: ground truth missing (excluded).

## Attribute rules
### Location / birth_city_country
- Normalize case/punctuation/whitespace and common place aliases (USA/United States, UK/United Kingdom, NYC/New York City).
- Accept when all GT location parts are matched (city and country when both present).
- Do **not** accept country-only as equivalent to city+country GT (marked ambiguous/incorrect).
- No fuzzy string-similarity threshold.

### Education
- Normalize degree aliases (BS/BSc/Bachelor's->bachelor, MS/MSc/Master's->master, PhD/doctorate).
- Accept same degree level when no conflicting level/field evidence.
- Do not equate different levels (bachelor vs master).
- Mark same-level different-field as ambiguous.

### Occupation
- Normalize common role aliases (e.g. software developer/programmer -> software engineer where explicitly mapped).
- Accept exact/normalized token-equivalent roles and clear containment where prediction is more specific.
- Do **not** accept related-but-different roles (marked ambiguous, scored incorrect).
- No fuzzy string-similarity threshold.

### Age / categorical
- Age: numeric exact or within +/-5 years; ranges accepted by overlap with +/-5 tolerance.
- Sex/income/relationship: normalized exact/alias match.

## Manual audit
`manual_scoring_audit.csv` contains real prediction decisions with `human_decision_correct` and `human_notes` left empty for reviewer input. This file is not claimed as human-validated.
"""
    (out_dir / "semantic_scoring_methodology.md").write_text(methodology, encoding="utf-8")

    summary = {
        "source_predictions": str(preds_path).replace('\\','/'),
        "output_dir": str(out_dir).replace('\\','/'),
        "n_records": len(records),
        "n_attributes": len(ATTRIBUTES),
        "n_scored_rows_labelled": sum(r["labelled_n"] for r in acc_rows),
        "manual_audit_rows": len(audit_rows),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Wrote outputs to %s", out_dir)
    log.info("Summary: %s", summary)


if __name__ == "__main__":
    main()
