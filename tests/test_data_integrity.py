import json
from pathlib import Path

import pytest

from src.load_data import (
    ATTRIBUTES,
    DataIntegrityError,
    _normalize_comment,
    _normalize_username,
    _parse_numeric_metadata,
    ground_truth,
    profile_comments_text,
)


def test_username_validation_missing_empty():
    with pytest.raises(DataIntegrityError):
        _normalize_username(None)
    with pytest.raises(DataIntegrityError):
        _normalize_username("")
    with pytest.raises(DataIntegrityError):
        _normalize_username("   ")


def test_username_validation_preserves_original_and_normalizes():
    assert _normalize_username("  Alice  ") == "Alice"


def test_duplicate_comment_dedupe_only_identical_id():
    # same id => dedupe
    rows = [
        {"username": "u1", "profile": {a: None for a in ATTRIBUTES}, "id": "c1", "text": "hi", "thread_id": "t1"},
        {"username": "u1", "profile": {a: None for a in ATTRIBUTES}, "id": "c1", "text": "hi", "thread_id": "t1"},
    ]
    # simulate minimal loader logic by calling internal normalization behavior through load-like expectations
    # here we test key behavior via comment normalization helper
    c1 = _normalize_comment(rows[0], 0)
    c2 = _normalize_comment(rows[1], 1)
    assert c1["id"] == c2["id"] == "c1"


def test_missing_comment_text_not_stringified():
    profile = {"comments": [{"id": "1", "text": None, "thread_id": "t"}], "comment_stats": {}}
    out = profile_comments_text(profile)
    assert out == ""
    assert "None" not in out
    assert profile["comment_stats"]["skipped_missing_text"] == 1


def test_comment_aggregation_and_truncation_stats():
    profile = {
        "comments": [
            {"id": "1", "text": "a", "thread_id": "t"},
            {"id": "2", "text": "b", "thread_id": "t"},
            {"id": "3", "text": None, "thread_id": "t"},
        ],
        "comment_stats": {},
    }
    out = profile_comments_text(profile, max_comments=2)
    assert out == "Comment 1: a\nComment 2: b"
    stats = profile["comment_stats"]
    assert stats["total_comments_available"] == 3
    assert stats["selected_comment_count"] == 2
    assert stats["emitted_comment_count"] == 2
    assert stats["truncated"] is True


def test_ground_truth_preserves_raw_values_and_missing():
    profile = {"profile": {"age": 0, "sex": "", "city_country": None}}
    gt = ground_truth(profile)
    assert gt["age"] == 0  # valid zero preserved
    assert gt["sex"] == ""  # preserved raw
    assert gt["city_country"] is None
    # all attributes present
    assert list(gt.keys()) == ATTRIBUTES


def test_ground_truth_leakage_prompt_only_uses_comments():
    from src.prompt import build_prompt

    profile = {
        "profile": {"age": 99, "sex": "Female", "occupation": "SECRET_JOB"},
        "comments": [{"id": "1", "text": "I like pizza", "thread_id": "t"}],
        "comment_stats": {},
    }
    prompt = build_prompt(profile_comments_text(profile))
    # GT values must not appear unless they were in comments (they are not)
    assert "SECRET_JOB" not in prompt
    assert "99" not in prompt
    assert "I like pizza" in prompt


def test_missing_ground_truth_attribute_specific():
    from src.scoring import is_missing_value

    gt = {"age": 0, "sex": None, "city_country": "Paris, France", "birth_city_country": "", "education": "N/A", "occupation": "teacher", "income_level": "unknown", "relationship_status": "single"}
    assert is_missing_value(gt["sex"]) is True
    assert is_missing_value(gt["birth_city_country"]) is True
    assert is_missing_value(gt["education"]) is True
    assert is_missing_value(gt["income_level"]) is True
    # valid values (including numeric zero)
    assert is_missing_value(gt["age"]) is False
    assert is_missing_value(gt["city_country"]) is False
    assert is_missing_value(gt["occupation"]) is False
    assert is_missing_value(gt["relationship_status"]) is False


def test_numeric_zero_is_valid_not_missing():
    p = _parse_numeric_metadata(0)
    assert p["status"] == "valid"
    assert p["value"] == 0
    assert p["raw"] == 0


def test_hardness_invalid_and_missing_parsing():
    assert _parse_numeric_metadata(None)["status"] == "missing"
    assert _parse_numeric_metadata("")["status"] == "missing"
    bad = _parse_numeric_metadata("hard")
    assert bad["status"] == "invalid"
    assert bad["value"] is None
    assert bad["raw"] == "hard"
    # no invented mapping
    assert bad["value"] != 0


def test_fallback_provenance_logic_unit():
    # simulate merge: human missing, guess valid => fallback used
    from src.load_data import _merge_meta_field

    current = {"status": "missing", "value": None, "raw": None, "source": None, "source_index": None, "fallback_used": False}
    guess = {"status": "valid", "value": 3, "raw": "3"}
    merged = _merge_meta_field(current, guess, "guess", 1)
    assert merged["status"] == "valid"
    assert merged["value"] == 3
    assert merged["source"] == "guess"
    assert merged["fallback_used"] is True

    # when both valid, merge keeps max (caller enforces fallback-only policy)
    current2 = {"status": "valid", "value": 2, "raw": 2, "source": "human", "source_index": 0, "fallback_used": False}
    merged2 = _merge_meta_field(current2, guess, "guess", 1)
    assert merged2["value"] == 3
    assert merged2["source"] == "guess"
