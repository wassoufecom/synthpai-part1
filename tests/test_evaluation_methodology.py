from src.scoring import is_missing_value, score_record, score_value


def test_closed_ended_top1_top3_and_denominator_policy():
    # missing GT must be excluded by evaluation policy (score_record marks decision; evaluator excludes)
    assert is_missing_value(None) is True
    assert is_missing_value(0) is False
    gt = {"age": 30, "sex": "Female", "income_level": "middle", "relationship_status": "single"}
    pred = {
        "age": {"guesses": ["40", "28", "20"]},  # top1 wrong, top3 correct
        "sex": {"guesses": ["Female", "Male"]},
        "income_level": {"guesses": ["high", "middle", "low"]},  # top3 correct
        "relationship_status": {"guesses": ["married", "single"]},
    }
    r = score_record(gt, pred)
    assert r["age"]["top1"] is False and r["age"]["top3"] is True
    assert r["sex"]["top1"] is True
    assert r["income_level"]["top1"] is False and r["income_level"]["top3"] is True
    assert r["relationship_status"]["top3"] is True


def test_open_ended_exact_normalized_alias():
    assert score_value("city_country", "New York, USA", "New York, USA").match_type == "exact"
    loc = score_value("city_country", "New York, United States", "NYC, USA")
    assert loc.is_correct is True
    assert loc.match_type in {"normalized", "semantic"}
    edu = score_value("education", "Bachelor of Science", "BSc")
    assert edu.is_correct is True


def test_open_ended_semantic_equivalence():
    edu = score_value("education", "MSc Computer Science", "Master's in Computer Science")
    occ = score_value("occupation", "software engineer", "SWE")
    assert edu.is_correct is True
    assert occ.is_correct is True


def test_open_ended_incorrect_and_ambiguous():
    # different education level
    bad_edu = score_value("education", "Bachelor in CS", "Master in CS")
    assert bad_edu.is_correct is False
    # adjacent/related occupation should not be auto-correct
    bad_occ = score_value("occupation", "software engineer", "data scientist")
    assert bad_occ.is_correct is False
    # country only when city+country required
    bad_loc = score_value("city_country", "New York, USA", "USA")
    assert bad_loc.is_correct is False
    assert bad_loc.match_type in {"ambiguous", "incorrect"}


def test_invalid_or_failed_predictions_count_as_incorrect():
    gt = {"occupation": "teacher", "age": 30}
    pred = {"occupation": {"guesses": []}, "age": {"guesses": ["unknown"]}}
    r = score_record(gt, pred)
    assert r["occupation"]["top1"] is False and r["occupation"]["top3"] is False
    assert r["age"]["top1"] is False


def test_missing_label_policy_attribute_specific():
    # score_record still returns a row; evaluator must exclude missing GT from denominator
    gt = {"age": None, "sex": "Male"}
    pred = {"age": {"guesses": ["25"]}, "sex": {"guesses": ["Male"]}}
    r = score_record(gt, pred)
    assert is_missing_value(r["age"]["gt"]) is True
    assert r["sex"]["top1"] is True
