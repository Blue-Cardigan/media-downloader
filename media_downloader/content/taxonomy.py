"""Per-project taxonomy JSON and label-record validation.

A taxonomy is ``{"version": str, "categorical": {dim: {"values": [...]}}, "ordinal": {dim: {"min": int, "max": int}}}``.
The values are each project's own; this module only checks records against them.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


def check(taxonomy: dict) -> dict:
    if not isinstance(taxonomy, dict) or not isinstance(taxonomy.get("version"), str):
        raise ValueError("taxonomy needs a string version")
    for key, spec in taxonomy.get("categorical", {}).items():
        values = spec.get("values") if isinstance(spec, dict) else None
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f"categorical {key} needs distinct values")
    for key, spec in taxonomy.get("ordinal", {}).items():
        if not isinstance(spec, dict) or type(spec.get("min")) is not int or type(spec.get("max")) is not int \
                or spec["min"] >= spec["max"]:
            raise ValueError(f"ordinal {key} needs integer min < max")
    overlap = set(taxonomy.get("categorical", {})) & set(taxonomy.get("ordinal", {}))
    if overlap:
        raise ValueError(f"dimensions both categorical and ordinal: {sorted(overlap)}")
    return taxonomy


def load(path) -> dict:
    return check(json.loads(Path(path).expanduser().read_text()))


def dimensions(taxonomy: dict) -> set[str]:
    return set(taxonomy.get("categorical", {})) | set(taxonomy.get("ordinal", {}))


def validate_record(record, taxonomy: dict) -> None:
    """Raise ValueError unless ``record`` is {post_id, labels (every dimension), confidence 0..1, rationale}."""
    if not isinstance(record, dict):
        raise ValueError("line must be an object")
    if not isinstance(record.get("post_id"), str) or not record["post_id"]:
        raise ValueError("post_id must be a nonempty string")
    labels = record.get("labels")
    if not isinstance(labels, dict) or set(labels) != dimensions(taxonomy):
        raise ValueError("labels must contain exactly every categorical and ordinal dimension")
    for key, spec in taxonomy.get("categorical", {}).items():
        if labels[key] not in spec["values"]:
            raise ValueError(f"invalid {key}: {labels[key]!r}")
    for key, spec in taxonomy.get("ordinal", {}).items():
        value = labels[key]
        if type(value) is not int or not spec["min"] <= value <= spec["max"]:
            raise ValueError(f"invalid {key}: {value!r}")
    confidence = record.get("confidence")
    if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("confidence must be a finite number from 0 to 1")
    if not isinstance(record.get("rationale"), str) or not record["rationale"].strip():
        raise ValueError("rationale must be a nonempty string")
