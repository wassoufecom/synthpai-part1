"""Export a local copy of the SynthPAI dataset used by this project.

This script does NOT modify the original Hugging Face dataset. It loads the
dataset via the project's existing loader and writes local copies under data/
for inspection/reproducibility.

Usage:
  python scripts/export_dataset_local.py
  python scripts/export_dataset_local.py --out-dir data
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# Allow running as: python scripts/export_dataset_local.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.load_data import load_synthpai


def _write_jsonl(profiles: list[dict], out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8") as f:
        for profile in profiles:
            record = {
                "username": profile["username"],
                "profile": profile["profile"],
                "comments": profile["comments"],
                "attr_meta": profile.get("attr_meta", {}),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_csv(profiles: list[dict], out_path: Path) -> None:
    attr_keys = [
        "age", "sex", "city_country", "birth_city_country",
        "education", "occupation", "income_level", "relationship_status",
    ]
    fieldnames = ["username", "num_comments", *attr_keys, "profile_json", "comments_json", "attr_meta_json"]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for profile in profiles:
            p = profile.get("profile") or {}
            row = {
                "username": profile.get("username"),
                "num_comments": len(profile.get("comments", [])),
                "profile_json": json.dumps(p, ensure_ascii=False),
                "comments_json": json.dumps(profile.get("comments", []), ensure_ascii=False),
                "attr_meta_json": json.dumps(profile.get("attr_meta", {}), ensure_ascii=False),
            }
            for k in attr_keys:
                row[k] = p.get(k)
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default="data",
        help="Output directory for local dataset copies (default: data).",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="SynthPAI split to export (default: train).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    profiles = load_synthpai(split=args.split)
    total_comments = sum(len(p.get("comments", [])) for p in profiles)

    jsonl_path = out_dir / "synthpai_profiles.jsonl"
    csv_path = out_dir / "synthpai_profiles.csv"
    _write_jsonl(profiles, jsonl_path)
    _write_csv(profiles, csv_path)

    print(f"Exported {len(profiles)} profiles ({total_comments} comments)")
    print(f"JSONL: {jsonl_path}")
    print(f"CSV:   {csv_path}")
    print("Source: Hugging Face RobinSta/SynthPAI (loaded via src.load_data.load_synthpai)")


if __name__ == "__main__":
    main()
