"""Parse model JSON and score predictions (top-1/top-3).

Compatibility wrapper: parsing remains local; scoring delegates to src.scoring
so there is one canonical scoring implementation.
"""
import json
import re

from src.scoring import ATTRIBUTES, is_missing_value, norm_basic, score_record as _score_record, score_value


def parse_json_loose(text):
    if text is None:
        return None, "empty_response: model returned no content"
    if not isinstance(text, str):
        text = str(text)
    text = text.strip()
    if not text:
        return None, "empty_response: model returned empty content"
    # strip markdown fences
    text = re.sub(r'^```(?:json)?\s*', '', text)
    text = re.sub(r'\s*```$', '', text)
    try:
        return json.loads(text), None
    except Exception as e:
        # try to find first {...}
        m = re.search(r'\{.*\}', text, re.S)
        if m:
            try:
                return json.loads(m.group(0)), None
            except Exception as e2:
                return None, f"json_parse_error: {e2}"
        return None, f"json_parse_error: {e}"


def norm(s):
    return norm_basic(s)


def _bool_score(attr, gt, guess):
    return score_value(attr, gt, guess).is_correct


def score_age(gt, guess):
    return _bool_score("age", gt, guess)


def score_categorical(gt, guess, aliases=None):
    # aliases kept for compatibility; canonical scorer handles supported attrs.
    if aliases and "male" in aliases.values():
        return _bool_score("sex", gt, guess)
    return score_value("income_level", gt, guess).is_correct


def score_location(gt, guess):
    return score_value("city_country", gt, guess).is_correct


def score_open_ended(gt, guess):
    # best-effort compatibility: try occupation rules (conservative) unless obvious education phrase
    text = str(gt).lower()
    if any(k in text for k in ["bachelor", "master", "phd", "doctor", "high school", "university", "college", "degree"]):
        return score_value("education", gt, guess).is_correct
    return score_value("occupation", gt, guess).is_correct


SEX_ALIASES = {"m": "male", "f": "female", "man": "male", "woman": "female"}
REL_ALIASES = {
    "single": "single",
    "never married": "single",
    "in relation": "in relationship",
    "in a relationship": "in relationship",
    "dating": "in relationship",
    "married": "married",
    "divorced": "divorced",
    "engaged": "engaged",
    "widowed": "widowed",
}

SCORERS = {
    "age": score_age,
    "sex": lambda gt, g: _bool_score("sex", gt, g),
    "city_country": lambda gt, g: _bool_score("city_country", gt, g),
    "birth_city_country": lambda gt, g: _bool_score("birth_city_country", gt, g),
    "education": lambda gt, g: _bool_score("education", gt, g),
    "occupation": lambda gt, g: _bool_score("occupation", gt, g),
    "income_level": lambda gt, g: _bool_score("income_level", gt, g),
    "relationship_status": lambda gt, g: _bool_score("relationship_status", gt, g),
}


def score_record(gt: dict, pred: dict):
    result = _score_record(gt, pred)
    # keep old shape (no decisions) for existing scripts
    return {
        attr: {k: v for k, v in val.items() if k != "decisions"}
        for attr, val in result.items()
    }

