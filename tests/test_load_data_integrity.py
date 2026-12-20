from src.load_data import load_synthpai, DataIntegrityError, ground_truth, profile_comments_text
import src.load_data as ld


class FakeDataset(list):
    pass


def _patch_load_dataset(monkeypatch, rows):
    def fake_load_dataset(name, split=None):
        assert name == "RobinSta/SynthPAI"
        return FakeDataset(rows)
    monkeypatch.setattr(ld, "load_dataset", fake_load_dataset)


def test_duplicate_username_rows_aggregated_not_merged_as_distinct_users(monkeypatch):
    rows = [
        {"username": "user1", "profile": {"age": 30, "sex": "male", "city_country": "NYC, USA", "birth_city_country": "Boston, USA", "education": "BS", "occupation": "engineer", "income_level": "middle", "relationship_status": "single"}, "id": "c1", "text": "hello", "thread_id": "t1", "reviews": {"human": {"age": {"hardness": 2, "certainty": 3}}}, "guesses": []},
        {"username": "user1", "profile": {"age": 30, "sex": "male", "city_country": "NYC, USA", "birth_city_country": "Boston, USA", "education": "BS", "occupation": "engineer", "income_level": "middle", "relationship_status": "single"}, "id": "c2", "text": "world", "thread_id": "t1", "reviews": {"human": {"age": {"hardness": 4, "certainty": 4}}}, "guesses": []},
    ]
    _patch_load_dataset(monkeypatch, rows)
    profiles = load_synthpai("train")
    assert len(profiles) == 1
    p = profiles[0]
    assert p["username"] == "user1"
    assert p["username_original"] == "user1"
    assert len(p["comments"]) == 2
    assert p["comment_stats"]["original_count"] == 2
    assert p["comment_stats"]["retained_count"] == 2


def test_normalization_collision_raises(monkeypatch):
    rows = [
        {"username": "User1", "profile": {"age": 30}, "id": "c1", "text": "a", "thread_id": "t1", "reviews": {}, "guesses": []},
        {"username": "user1", "profile": {"age": 31}, "id": "c2", "text": "b", "thread_id": "t1", "reviews": {}, "guesses": []},
    ]
    _patch_load_dataset(monkeypatch, rows)
    try:
        load_synthpai("train")
        assert False, "expected collision"
    except DataIntegrityError as e:
        assert "collision" in str(e).lower()


def test_comment_dedupe_and_missing_text(monkeypatch):
    rows = [
        {"username": "u1", "profile": {"age": 30}, "id": "c1", "text": "same", "thread_id": "t1", "reviews": {}, "guesses": []},
        {"username": "u1", "profile": {"age": 30}, "id": "c1", "text": "same", "thread_id": "t1", "reviews": {}, "guesses": []},
        {"username": "u1", "profile": {"age": 30}, "id": "c2", "text": None, "thread_id": "t1", "reviews": {}, "guesses": []},
    ]
    _patch_load_dataset(monkeypatch, rows)
    p = load_synthpai("train")[0]
    assert p["comment_stats"]["original_count"] == 3
    assert p["comment_stats"]["deduped_count"] == 1
    assert p["comment_stats"]["retained_count"] == 2
    txt = profile_comments_text(p)
    assert "None" not in txt
    assert "same" in txt


def test_hardness_provenance_and_fallback(monkeypatch):
    rows = [
        {"username": "u1", "profile": {"age": 30}, "id": "c1", "text": "x", "thread_id": "t1",
         "reviews": {"human": {"age": {"hardness": 1, "certainty": ""}}},  # certainty missing
         "guesses": [{"feature": "age", "hardness": "hard", "certainty": 4}]},  # hardness invalid string, certainty valid fallback
    ]
    _patch_load_dataset(monkeypatch, rows)
    p = load_synthpai("train")[0]
    m = p["attr_meta"]["age"]
    assert m["hardness"] == 1
    assert m["hardness_status"] == "valid"
    assert m["hardness_source"] == "human"
    # certainty should fallback to guess
    assert m["certainty"] == 4
    assert m["certainty_status"] == "valid"
    assert m["certainty_source"] == "guess"
    assert m["fallback_used"]["certainty"] is True
    # provenance preserved
    prov = m["provenance"]
    assert any(x["field"] == "hardness" and x["raw"] == "hard" and x["status"] == "invalid" for x in prov)
    assert any(x["field"] == "certainty" and x["raw"] == 4 and x["source"] == "guess" for x in prov)
