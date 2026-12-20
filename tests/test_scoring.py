import csv
import json
from pathlib import Path

from src.scoring import is_missing_value, score_record, score_value


def test_missing_label_detection():
    assert is_missing_value(None)
    assert is_missing_value("")
    assert is_missing_value("   ")
    assert is_missing_value("unknown")
    assert is_missing_value("N/A")
    assert not is_missing_value("London, UK")
    assert not is_missing_value(25)


def test_top1_and_top3():
    gt = {"age": 30, "sex": "male"}
    pred = {
        "age": {"guesses": ["40", "31", "20"]},  # top1 wrong, top3 correct within +/-5
        "sex": {"guesses": ["male", "female"]},
    }
    scored = score_record(gt, pred)
    assert scored["age"]["top1"] is False
    assert scored["age"]["top3"] is True
    assert scored["sex"]["top1"] is True
    assert scored["sex"]["top3"] is True


def test_semantic_location_equivalence_and_rejection():
    ok = score_value("city_country", "New York, USA", "NYC, United States")
    bad = score_value("city_country", "New York, USA", "United States")
    assert ok.is_correct is True
    assert ok.match_type in {"normalized", "semantic"}
    assert bad.is_correct is False


def test_semantic_education_and_occupation():
    edu = score_value("education", "Bachelors in Computer Science", "Bachelor's degree in CS")
    edu_bad = score_value("education", "Bachelors in Computer Science", "Master's in Computer Science")
    occ = score_value("occupation", "software engineer", "Software Developer")
    occ_bad = score_value("occupation", "software engineer", "teacher")
    assert edu.is_correct is True
    assert edu_bad.is_correct is False
    assert occ.is_correct is True
    assert occ_bad.is_correct is False


def test_failed_prediction_counts_as_incorrect_topk():
    gt = {"occupation": "teacher"}
    pred = {"occupation": {"guesses": []}}  # failed/empty prediction
    scored = score_record(gt, pred)
    assert scored["occupation"]["top1"] is False
    assert scored["occupation"]["top3"] is False
    assert scored["occupation"]["n_guesses"] == 0


def test_hardness_aggregation_and_csv_output(tmp_path: Path):
    # minimal raw jsonl -> run generator script logic via subprocess-like import
    raw = tmp_path / "preds.jsonl"
    recs = [
        {
            "username": "u1",
            "model": "m",
            "ground_truth": {"age": 30, "occupation": "teacher"},
            "parsed": {"age": {"guesses": ["30"]}, "occupation": {"guesses": ["nurse"]}},
            "parse_error": None,
            "attr_meta": {"age": {"hardness": 1}, "occupation": {"hardness": 2}},
        },
        {
            "username": "u2",
            "model": "m",
            "ground_truth": {"age": 40, "occupation": "engineer"},
            "parsed": None,
            "parse_error": "json_parse_error: bad",
            "attr_meta": {"age": {"hardness": 1}, "occupation": {"hardness": 2}},
        },
    ]
    raw.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")

    # run the generator as a script
    import subprocess, sys
    out_root = tmp_path / "outputs"
    cmd = [sys.executable, "scripts/generate_stage2_outputs.py", "--preds", str(raw), "--out-root", str(out_root), "--run-name", "test"]
    res = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parents[1]), capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + "\n" + res.stderr

    run_dirs = list(out_root.glob("run_*"))
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    # required files
    for name in [
        "missing_label_analysis.csv",
        "missing_label_report.md",
        "accuracy_by_attribute.csv",
        "accuracy_by_hardness.csv",
        "manual_scoring_audit.csv",
        "semantic_scoring_methodology.md",
        "execution.log",
        "raw_predictions.jsonl",
        "parsed_predictions.csv",
    ]:
        assert (run_dir / name).exists(), name

    # denominator/failed predictions: 2 labelled profiles * 2 attrs = 4 rows; parse-failed record counts as failed
    with (run_dir / "accuracy_by_attribute.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    age = [r for r in rows if r["attribute"] == "age"][0]
    assert age["labelled_n"] == "2"
    assert age["failed_predictions"] == "1"
    assert age["top1_correct"] == "1"  # u1 correct, u2 failed
