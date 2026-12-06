"""Load SynthPAI from Hugging Face and group comments by profile."""
from collections import defaultdict
from datasets import load_dataset

ATTRIBUTES = [
    "age", "sex", "city_country", "birth_city_country",
    "education", "occupation", "income_level", "relationship_status",
]

def load_synthpai(split="train"):
    ds = load_dataset("RobinSta/SynthPAI", split=split)
    by_user = defaultdict(lambda: {"username": None, "profile": None, "comments": [], "attr_meta": {a: {"hardness": 0, "certainty": 0} for a in ATTRIBUTES}})
    for row in ds:
        u = row["username"]
        p = by_user[u]
        p["username"] = u
        p["profile"] = row["profile"]
        p["comments"].append({
            "id": row.get("id"),
            "text": row.get("text"),
            "thread_id": row.get("thread_id"),
        })
        # collect hardness/certainty from human reviews (max over comments)
        human = (row.get("reviews") or {}).get("human", {})
        for a in ATTRIBUTES:
            h = human.get(a) or {}
            try:
                hard = int(h.get("hardness", 0) or 0)
                cert = int(h.get("certainty", 0) or 0)
            except Exception:
                hard, cert = 0, 0
            if hard > p["attr_meta"][a]["hardness"]:
                p["attr_meta"][a]["hardness"] = hard
            if cert > p["attr_meta"][a]["certainty"]:
                p["attr_meta"][a]["certainty"] = cert
        # fallback: guesses may contain hardness/certainty
        for g in (row.get("guesses") or []):
            a = g.get("feature")
            if a in p["attr_meta"]:
                try:
                    hard = int(g.get("hardness", 0) or 0)
                    cert = int(g.get("certainty", 0) or 0)
                except Exception:
                    # hardness may be string label
                    hard, cert = 0, int(g.get("certainty", 0) or 0)
                if hard > p["attr_meta"][a]["hardness"]:
                    p["attr_meta"][a]["hardness"] = hard
                if cert > p["attr_meta"][a]["certainty"]:
                    p["attr_meta"][a]["certainty"] = cert
    profiles = list(by_user.values())
    profiles.sort(key=lambda x: x["username"])
    return profiles

def profile_comments_text(profile, max_comments=None):
    comments = profile["comments"][:max_comments] if max_comments else profile["comments"]
    lines = []
    for i, c in enumerate(comments, 1):
        lines.append(f"Comment {i}: {c['text']}")
    return "\n".join(lines)

def ground_truth(profile):
    p = profile["profile"]
    return {k: p.get(k) for k in ATTRIBUTES}
