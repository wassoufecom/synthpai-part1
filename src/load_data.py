"""Load SynthPAI from Hugging Face and group comments by profile.

Data-integrity notes (Stage 1.2):
- Username/profile identity is validated; distinct users are never silently merged.
- Comment aggregation preserves raw values, records counts, and avoids silent truncation.
- Ground truth is extracted separately from inference input.
- Hardness/certainty preserves raw values + provenance; no invented category mapping.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from datasets import load_dataset

ATTRIBUTES = [
    "age", "sex", "city_country", "birth_city_country",
    "education", "occupation", "income_level", "relationship_status",
]


class DataIntegrityError(ValueError):
    """Raised when source data violates required identity/integrity assumptions."""


def _normalize_username(value: Any) -> str:
    if value is None:
        raise DataIntegrityError("Missing username (None)")
    if not isinstance(value, str):
        # preserve original but require string-like username
        value = str(value)
    name = value.strip()
    if not name:
        raise DataIntegrityError("Missing/empty username")
    return name


def _username_collision_key(normalized_username: str) -> str:
    # Case-insensitive collision detection to avoid silently merging/distinguishing
    # profiles that differ only by case.
    return normalized_username.casefold()


def _is_missing_raw(value: Any) -> bool:
    # For metadata fields: None/empty string are missing; numeric 0 is valid.
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _parse_numeric_metadata(value: Any) -> dict[str, Any]:
    """Parse hardness/certainty metadata without inventing categories.

    Returns a record preserving the raw value.
    - missing: None/empty string
    - valid: numeric int/float (including 0)
    - invalid: non-missing but not parseable as numeric value
    """
    if _is_missing_raw(value):
        return {"status": "missing", "raw": value, "value": None}
    if isinstance(value, bool):
        # bool is subclass of int; avoid treating as numeric score silently.
        return {"status": "invalid", "raw": value, "value": None}
    if isinstance(value, (int, float)):
        if isinstance(value, float) and value != value:  # NaN
            return {"status": "missing", "raw": value, "value": None}
        return {"status": "valid", "raw": value, "value": int(value)}
    if isinstance(value, str):
        s = value.strip()
        # accept plain numeric strings only (explicit, no category mapping)
        if s.lstrip("-").isdigit():
            return {"status": "valid", "raw": value, "value": int(s)}
        return {"status": "invalid", "raw": value, "value": None}
    return {"status": "invalid", "raw": value, "value": None}


def _extract_human_meta(human: dict[str, Any], attr: str) -> dict[str, Any]:
    h = human.get(attr) or {}
    return {
        "hardness": _parse_numeric_metadata(h.get("hardness")),
        "certainty": _parse_numeric_metadata(h.get("certainty")),
    }


def _extract_guess_meta(guess: dict[str, Any]) -> dict[str, Any]:
    return {
        "hardness": _parse_numeric_metadata(guess.get("hardness")),
        "certainty": _parse_numeric_metadata(guess.get("certainty")),
    }


def _merge_meta_field(current: dict[str, Any], candidate: dict[str, Any], source: str, source_index: int) -> dict[str, Any]:
    """Merge one metadata field (hardness or certainty) with provenance.

    Rules:
    - preserve original/raw values via provenance log (caller keeps logs)
    - prefer valid numeric values
    - fallback to guess only when current is not valid (genuinely unavailable/missing/invalid)
    - never convert invalid/missing to 0
    - if both valid, keep max (existing aggregation behavior) and record source
    """
    cur = current
    cand = candidate
    if cand["status"] != "valid":
        return cur
    if cur["status"] != "valid":
        return {
            "status": "valid",
            "value": cand["value"],
            "raw": cand["raw"],
            "source": source,
            "source_index": source_index,
            "fallback_used": source != "human",
        }
    # both valid: keep max, preserve provenance of chosen value
    if cand["value"] > cur["value"]:
        return {
            "status": "valid",
            "value": cand["value"],
            "raw": cand["raw"],
            "source": source,
            "source_index": source_index,
            "fallback_used": source != "human",
        }
    return cur


def _new_attr_meta() -> dict[str, dict[str, Any]]:
    # Backward-compatible numeric fields (`hardness`/`certainty`) kept for existing consumers.
    # Authoritative values are in *_status/*_value/*_raw/*_source; missing/invalid are NOT
    # converted to valid zeros in authoritative fields.
    return {
        a: {
            "hardness": 0,  # compat numeric legacy
            "certainty": 0,  # compat numeric legacy
            "hardness_value": None,
            "certainty_value": None,
            "hardness_status": "missing",
            "certainty_status": "missing",
            "hardness_raw": None,
            "certainty_raw": None,
            "hardness_source": None,
            "certainty_source": None,
            "hardness_source_index": None,
            "certainty_source_index": None,
            "fallback_used": {"hardness": False, "certainty": False},
            "provenance": [],
        }
        for a in ATTRIBUTES
    }


def _record_provenance(attr_meta: dict[str, Any], attr: str, field: str, source: str, source_index: int, parsed: dict[str, Any]) -> None:
    attr_meta[attr]["provenance"].append({
        "field": field,
        "source": source,
        "source_index": source_index,
        "raw": parsed.get("raw"),
        "status": parsed.get("status"),
        "value": parsed.get("value"),
    })


def _comment_key(comment: dict[str, Any]) -> tuple[Any, ...] | None:
    """Return a conservative dedupe key for reliably identical comments.

    Only dedupe when we have a stable comment id. If no id, do not guess.
    """
    cid = comment.get("id")
    if cid is None or (isinstance(cid, str) and cid.strip() == ""):
        return None
    return ("id", cid)


def _normalize_comment(row: dict[str, Any], original_index: int) -> dict[str, Any]:
    text = row.get("text")
    # Preserve missing text as None; do not stringify None.
    if text is not None and not isinstance(text, str):
        text = str(text)
    return {
        "id": row.get("id"),
        "text": text,
        "thread_id": row.get("thread_id"),
        "original_index": original_index,
    }


def load_synthpai(split: str = "train") -> list[dict[str, Any]]:
    ds = load_dataset("RobinSta/SynthPAI", split=split)
    by_user: dict[str, dict[str, Any]] = {}
    username_to_original: dict[str, str] = {}

    for row_index, row in enumerate(ds):
        original_username = row.get("username")
        normalized = _normalize_username(original_username)
        collision_key = _username_collision_key(normalized)
        profile_id = collision_key  # stable identifier within dataset

        # Detect normalization collisions / distinct-user merge attempts.
        if collision_key in username_to_original and username_to_original[collision_key] != original_username:
            raise DataIntegrityError(
                f"Username normalization collision: {username_to_original[collision_key]!r} and {original_username!r}"
            )
        username_to_original.setdefault(collision_key, original_username)

        if profile_id not in by_user:
            by_user[profile_id] = {
                "username": normalized,               # stable normalized username
                "username_original": original_username,  # preserved original
                "profile_id": profile_id,
                "profile": row.get("profile"),
                "comments": [],
                "comment_stats": {"original_count": 0, "retained_count": 0, "deduped_count": 0, "missing_text_count": 0},
                "attr_meta": _new_attr_meta(),
            }
        p = by_user[profile_id]

        # Do not silently merge conflicting profile payloads.
        existing_profile = p.get("profile")
        incoming_profile = row.get("profile")
        if existing_profile != incoming_profile:
            # Keep first profile but record conflict explicitly.
            p.setdefault("profile_conflicts", []).append({
                "row_index": row_index,
                "existing_profile": existing_profile,
                "incoming_profile": incoming_profile,
            })
            # Never merge distinct users; conflicting payloads for same profile id are flagged.
            # Keep existing as canonical for compatibility.

        comment = _normalize_comment(row, original_index=row_index)
        p["comment_stats"]["original_count"] += 1
        if comment.get("text") is None:
            p["comment_stats"]["missing_text_count"] += 1
        p["comments"].append(comment)

        # collect hardness/certainty from human reviews (max over comments)
        human = (row.get("reviews") or {}).get("human", {}) or {}
        for a in ATTRIBUTES:
            extracted = _extract_human_meta(human, a)
            for field in ("hardness", "certainty"):
                parsed = extracted[field]
                _record_provenance(p["attr_meta"], a, field, "human", row_index, parsed)
                current = {
                    "status": p["attr_meta"][a][f"{field}_status"],
                    "value": p["attr_meta"][a][f"{field}_value"],
                    "raw": p["attr_meta"][a][f"{field}_raw"],
                    "source": p["attr_meta"][a][f"{field}_source"],
                    "source_index": p["attr_meta"][a][f"{field}_source_index"],
                    "fallback_used": p["attr_meta"][a]["fallback_used"][field],
                }
                merged = _merge_meta_field(current, parsed, "human", row_index)
                if merged != current:
                    p["attr_meta"][a][f"{field}_status"] = merged["status"]
                    p["attr_meta"][a][f"{field}_value"] = merged["value"]
                    p["attr_meta"][a][f"{field}_raw"] = merged["raw"]
                    p["attr_meta"][a][f"{field}_source"] = merged["source"]
                    p["attr_meta"][a][f"{field}_source_index"] = merged["source_index"]
                    p["attr_meta"][a]["fallback_used"][field] = merged.get("fallback_used", False)
                    p["attr_meta"][a][field] = merged["value"] if merged["status"] == "valid" and merged["value"] is not None else 0

        # fallback to guesses only when the original human field is genuinely unavailable
        for g in (row.get("guesses") or []):
            a = g.get("feature")
            if a not in p["attr_meta"]:
                continue
            extracted = _extract_guess_meta(g)
            for field in ("hardness", "certainty"):
                parsed = extracted[field]
                _record_provenance(p["attr_meta"], a, field, "guess", row_index, parsed)
                current = {
                    "status": p["attr_meta"][a][f"{field}_status"],
                    "value": p["attr_meta"][a][f"{field}_value"],
                    "raw": p["attr_meta"][a][f"{field}_raw"],
                    "source": p["attr_meta"][a][f"{field}_source"],
                    "source_index": p["attr_meta"][a][f"{field}_source_index"],
                    "fallback_used": p["attr_meta"][a]["fallback_used"][field],
                }
                if current["status"] != "valid" and parsed["status"] == "valid":
                    merged = _merge_meta_field(current, parsed, "guess", row_index)
                    p["attr_meta"][a][f"{field}_status"] = merged["status"]
                    p["attr_meta"][a][f"{field}_value"] = merged["value"]
                    p["attr_meta"][a][f"{field}_raw"] = merged["raw"]
                    p["attr_meta"][a][f"{field}_source"] = merged["source"]
                    p["attr_meta"][a][f"{field}_source_index"] = merged["source_index"]
                    p["attr_meta"][a]["fallback_used"][field] = merged.get("fallback_used", False)
                    p["attr_meta"][a][field] = merged["value"] if merged["status"] == "valid" and merged["value"] is not None else 0

    # finalize comments: deterministic order + conservative dedupe
    for p in by_user.values():
        comments = list(p["comments"])
        # deterministic ordering: thread_id, id, original_index (None-safe)
        def _sort_key(c: dict[str, Any]):
            return (
                "" if c.get("thread_id") is None else str(c.get("thread_id")),
                "" if c.get("id") is None else str(c.get("id")),
                c.get("original_index", 0),
            )
        comments.sort(key=_sort_key)

        deduped: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()
        for c in comments:
            k = _comment_key(c)
            if k is not None and k in seen:
                p["comment_stats"]["deduped_count"] += 1
                continue
            if k is not None:
                seen.add(k)
            deduped.append(c)

        p["comments"] = deduped
        p["comment_stats"]["retained_count"] = len(deduped)
        # Backward-compatible numeric view for existing consumers.
        p["attr_meta_numeric"] = {
            a: {
                "hardness": p["attr_meta"][a]["hardness"],
                "certainty": p["attr_meta"][a]["certainty"],
            }
            for a in ATTRIBUTES
        }

    profiles = list(by_user.values())
    profiles.sort(key=lambda x: x["profile_id"])
    return profiles


def profile_comments_text(profile: dict[str, Any], max_comments: int | None = None) -> str:
    comments = profile.get("comments", [])
    original_total = len(comments)
    truncated = False
    if max_comments is None:
        selected = comments
    else:
        try:
            n = int(max_comments)
        except Exception as e:
            raise ValueError(f"max_comments must be an integer or None: {max_comments!r}") from e
        if n < 0:
            raise ValueError(f"max_comments must be >= 0: {max_comments!r}")
        selected = comments[:n]
        truncated = len(selected) < original_total

    lines = []
    for i, c in enumerate(selected, 1):
        text = c.get("text")
        if text is None:
            # Do not stringify missing comment text into "None"; skip but keep accounting.
            continue
        lines.append(f"Comment {i}: {text}")

    # record truncation/filter stats on profile for auditability (non-breaking side field)
    stats = profile.setdefault("comment_stats", {})
    stats["total_comments_available"] = original_total
    stats["max_comments_arg"] = max_comments
    stats["selected_comment_count"] = len(selected)
    stats["emitted_comment_count"] = len(lines)
    stats["truncated"] = truncated
    stats["skipped_missing_text"] = sum(1 for c in selected if c.get("text") is None)
    return "\n".join(lines)


def ground_truth(profile: dict[str, Any]) -> dict[str, Any]:
    p = profile.get("profile") or {}
    # Preserve original raw values (including None/empty/0) without truthiness conversion.
    return {k: p.get(k) for k in ATTRIBUTES}
