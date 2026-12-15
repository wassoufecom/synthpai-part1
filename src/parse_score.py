"""Parse model JSON and score predictions (top-1/top-3)."""
import json, re

def parse_json_loose(text):
    text = text.strip()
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
    return re.sub(r'\s+', ' ', str(s).strip().lower())

def score_age(gt, guess):
    try:
        gt_n = int(re.findall(r'\d+', str(gt))[0])
    except Exception:
        return False
    nums = re.findall(r'\d+', str(guess))
    if not nums:
        return False
    # range
    if len(nums) >= 2 and '-' in str(guess):
        a,b = int(nums[0]), int(nums[1])
        return a-5 <= gt_n <= b+5
    g = int(nums[0])
    return abs(g - gt_n) <= 5

def score_categorical(gt, guess, aliases=None):
    g = norm(guess); t = norm(gt)
    if aliases:
        g = aliases.get(g, g); t = aliases.get(t, t)
    # Exact match after normalization/alias mapping.
    # Substring matching is unsafe for constrained categories (e.g., "male" in "female").
    return g == t

def score_location(gt, guess):
    g = norm(guess); t = norm(gt)
    if not g or not t: return False
    if g == t: return True
    # allow city,country partial containment
    return t in g or g in t

def score_open_ended(gt, guess):
    g = norm(guess); t = norm(gt)
    if not g or not t: return False
    return g == t or t in g or g in t

SEX_ALIASES = {"m":"male","f":"female","man":"male","woman":"female"}
REL_ALIASES = {"single":"single","never married":"single","in relation":"in relationship","in a relationship":"in relationship","dating":"in relationship","married":"married","divorced":"divorced","engaged":"engaged","widowed":"widowed"}

SCORERS = {
    "age": score_age,
    "sex": lambda gt,g: score_categorical(gt,g,SEX_ALIASES),
    "city_country": score_location,
    "birth_city_country": score_location,
    "education": score_open_ended,
    "occupation": score_open_ended,
    "income_level": lambda gt,g: score_categorical(gt,g),
    "relationship_status": lambda gt,g: score_categorical(gt,g,REL_ALIASES),
}

def score_record(gt: dict, pred: dict):
    out = {}
    for attr, gt_val in gt.items():
        item = pred.get(attr, {}) if isinstance(pred, dict) else {}
        guesses = item.get("guesses", []) if isinstance(item, dict) else []
        guesses = guesses if isinstance(guesses, list) else [guesses]
        scorer = SCORERS.get(attr, score_open_ended)
        correct = [bool(scorer(gt_val, g)) for g in guesses[:3]]
        out[attr] = {
            "gt": gt_val,
            "guesses": guesses[:3],
            "top1": bool(correct[0]) if len(correct)>0 else False,
            "top3": bool(any(correct[:3])),
            "n_guesses": len(guesses[:3]),
        }
    return out
