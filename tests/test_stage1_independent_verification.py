import csv
import json
import subprocess
import sys
from pathlib import Path

import src.load_data as ld
from src.load_data import (
    ATTRIBUTES,
    DataIntegrityError,
    ground_truth,
    load_synthpai,
    profile_comments_text,
)
from src.prompt import build_prompt
from src.scoring import is_missing_value, score_record


class FakeDataset(list):
    pass


def _patch_load_dataset(monkeypatch, rows):
    def fake_load_dataset(name, split=None):
        assert name == "RobinSta/SynthPAI"
        return FakeDataset(rows)
    monkeypatch.setattr(ld, "load_dataset", fake_load_dataset)


def _base_row(username="u1", age=30, comment_id="c1", text="hello", thread_id="t1"):
    return {
        "username": username,
        "profile": {
            "age": age, "sex": "male", "city_country": "NYC, USA", "birth_city_country": "Boston, USA",
            "education": "BS", "occupation": "engineer", "income_level": "middle", "relationship_status": "single"
        },
        "id": comment_id,
        "text": text,
        "thread_id": thread_id,
        "reviews": {"human": {}},
        "guesses": [],
    }


def test_max_comments_zero_is_explicit_not_silent_all(monkeypatch):
    _patch_load_dataset(monkeypatch, [_base_row(text="secret")])
    p = load_synthpai("train")[0]
    out = profile_comments_text(p, max_comments=0)
    assert out == ""
    stats = p["comment_stats"]
    assert stats["total_comments_available"] == 1
    assert stats["selected_comment_count"] == 0
    assert stats["truncated"] is True


def test_comments_without_ids_are_not_deduped_conservatively(monkeypatch):
    rows = [
        _base_row(comment_id=None, text="same text"),
        _base_row(comment_id=None, text="same text"),
    ]
    _patch_load_dataset(monkeypatch, rows)
    p = load_synthpai("train")[0]
    # no stable id => conservative: do not dedupe
    assert p["comment_stats"]["original_count"] == 2
    assert p["comment_stats"]["retained_count"] == 2
    assert p["comment_stats"]["deduped_count"] == 0


def test_conflicting_profile_payload_is_recorded_not_silently_merged(monkeypatch):
    r1 = _base_row(age=30)
    r2 = _base_row(age=31, comment_id="c2")
    _patch_load_dataset(monkeypatch, [r1, r2])
    p = load_synthpai("train")[0]
    # same user, not merged as distinct users
    assert len(load_synthpai("train")) == 1
    # first profile kept as canonical
    assert p["profile"]["age"] == 30
    assert len(p.get("profile_conflicts", [])) == 1
    assert p["profile_conflicts"][0]["incoming_profile"]["age"] == 31


def test_ground_truth_preserves_valid_zero_and_missing_distinctly():
    profile = {"profile": {"age": 0, "sex": None, "city_country": "", "birth_city_country": "N/A"}}
    gt = ground_truth(profile)
    assert gt["age"] == 0
    assert is_missing_value(gt["age"]) is False
    assert gt["sex"] is None
    assert is_missing_value(gt["sex"]) is True
    assert gt["city_country"] == ""
    assert is_missing_value(gt["city_country"]) is True
    assert is_missing_value(gt["birth_city_country"]) is True


def test_profile_missing_one_attribute_remains_eligible_for_others_stage2(tmp_path: Path):
    # one profile missing age but has sex; both attrs should be handled per-attribute
    raw = tmp_path / "preds.jsonl"
    rec = {
        "username": "u1",
        "model": "m",
        "ground_truth": {"age": None, "sex": "Female", "city_country": "X", "birth_city_country": "Y", "education": "BS", "occupation": "eng", "income_level": "middle", "relationship_status": "single"},
        "parsed": {
            "age": {"guesses": ["30"]},
            "sex": {"guesses": ["Female"]},
            "city_country": {"guesses": ["X"]},
            "birth_city_country": {"guesses": ["Y"]},
            "education": {"guesses": ["BS"]},
            "occupation": {"guesses": ["eng"]},
            "income_level": {"guesses": ["middle"]},
            "relationship_status": {"guesses": ["single"]},
        },
        "parse_error": None,
        "attr_meta": {},
    }
    raw.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    cmd = [sys.executable, "scripts/generate_stage2_outputs.py", "--preds", str(raw), "--out-root", str(tmp_path/"out"), "--run-name", "t"]
    res = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parents[1]), capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    run_dir = next((tmp_path/"out").glob("run_*"))
    rows = list(csv.DictReader((run_dir/"accuracy_by_attribute.csv").open(encoding="utf-8")))
    by_attr = {r["attribute"]: r for r in rows}
    # age has no labelled rows so it may be omitted from accuracy table; missing analysis must report it
    if "age" in by_attr:
        assert by_attr["age"]["labelled_n"] == "0"
    missing_rows = list(csv.DictReader((run_dir/"missing_label_analysis.csv").open(encoding="utf-8")))
    by_miss = {r["attribute"]: r for r in missing_rows}
    assert by_miss["age"]["missing_labels"] == "1"
    assert by_miss["age"]["labelled_profiles_n"] == "0"
    # other attributes still evaluated
    assert by_attr["sex"]["labelled_n"] == "1"
    assert by_attr["sex"]["top1_correct"] == "1"
    assert by_attr["city_country"]["labelled_n"] == "1"


def test_prompt_contains_no_ground_truth_values():
    profile = {
        "profile": {"age": 42, "sex": "Female", "city_country": "Zanzibar, Tanzania", "occupation": "Underwater Basket Weaver"},
        "comments": [{"id": "1", "text": "I like cats", "thread_id": "t"}],
        "comment_stats": {},
    }
    prompt = build_prompt(profile_comments_text(profile))
    for secret in ["Zanzibar", "Tanzania", "Underwater Basket Weaver", "42"]:
        assert secret not in prompt


def test_score_record_missing_gt_does_not_break_other_attrs():
    gt = {"age": None, "sex": "Male"}
    pred = {"age": {"guesses": ["25"]}, "sex": {"guesses": ["Male"]}}
    scored = score_record(gt, pred)
    assert scored["age"]["top1"] is False  # missing GT should not be counted as correct
    assert scored["sex"]["top1"] is True
    # but missingness must be handled by evaluator denominator policy (not by score_record alone)
    assert scored["age"]["n_guesses"] == 1
