#!/usr/bin/env python3
"""Combine named fragment-similarity components using a JSON scoring profile."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np


def canonical_json(config):
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def config_hash(config):
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def load_config(path):
    path = Path(path)
    config = json.loads(path.read_text(encoding="utf-8"))
    validate_config(config)
    return config


def referenced_components(config):
    field = "thresholds" if config["method"] in {"threshold_any", "threshold_all"} else "weights"
    return set(config[field]) | set(config.get("minimums", {}))


def _score_values(mapping, field, unit_interval=False):
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("%s must be a non-empty object" % field)
    output = {}
    for name, value in mapping.items():
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("%s.%s must be a finite non-negative number" %
                             (field, name))
        if unit_interval and value > 1.0:
            raise ValueError("%s.%s must be between 0 and 1" % (field, name))
        output[name] = value
    return output


def validate_config(config, available_components=None):
    if not isinstance(config, dict):
        raise ValueError("Scoring configuration must be a JSON object")
    if "name" in config and not config["name"]:
        raise ValueError("Scoring configuration name cannot be empty")
    method = config.get("method")
    if method not in COMBINERS:
        raise ValueError("Unknown scoring method: %s" % method)

    if method in {"threshold_any", "threshold_all"}:
        values = _score_values(config.get("thresholds"), "thresholds")
    else:
        values = _score_values(config.get("weights"), "weights", unit_interval=True)
        if abs(sum(values.values()) - 1.0) > 1e-6:
            raise ValueError("Scoring weights must sum to 1.0")
        threshold = float(config.get("threshold", -1))
        if not math.isfinite(threshold) or threshold < 0.0:
            raise ValueError("threshold must be a finite non-negative number")

    minimums = config.get("minimums", {})
    if minimums:
        _score_values(minimums, "minimums")

    referenced = set(values) | set(minimums)
    if available_components is not None:
        unknown = referenced - set(available_components)
        if unknown:
            raise ValueError("Unknown scoring components: %s" % ", ".join(sorted(unknown)))


def _normalised_threshold_scores(components, thresholds):
    ratios = []
    for name, threshold in thresholds.items():
        values = components[name]
        if threshold == 0:
            ratios.append(np.ones_like(values, dtype=float))
        else:
            ratios.append(values / threshold)
    return np.vstack(ratios)


def _threshold_inputs(components, config):
    thresholds = {
        name: float(value) for name, value in config["thresholds"].items()
    }
    component_passes = {
        name: components[name] >= threshold
        for name, threshold in thresholds.items()
    }
    passes = np.vstack(list(component_passes.values()))
    ratios = _normalised_threshold_scores(components, thresholds)
    return component_passes, passes, ratios


def combine_threshold_any(components, config):
    component_passes, passes, ratios = _threshold_inputs(components, config)
    return {
        "keep": np.any(passes, axis=0),
        "combined_score": np.max(ratios, axis=0),
        "component_passes": component_passes,
    }


def combine_threshold_all(components, config):
    component_passes, passes, ratios = _threshold_inputs(components, config)
    return {
        "keep": np.all(passes, axis=0),
        "combined_score": np.min(ratios, axis=0),
        "component_passes": component_passes,
    }


def combine_weighted_sum(components, config):
    weights = {name: float(value) for name, value in config["weights"].items()}
    combined = sum(weights[name] * components[name] for name in weights)
    return {
        "keep": combined >= float(config["threshold"]),
        "combined_score": combined,
        "component_passes": {},
    }


def combine_geometric_mean(components, config):
    weights = {name: float(value) for name, value in config["weights"].items()}
    size = len(next(iter(components.values())))
    combined = np.ones(size, dtype=float)
    for name, weight in weights.items():
        combined *= np.power(np.clip(components[name], 0.0, None), weight)
    return {
        "keep": combined >= float(config["threshold"]),
        "combined_score": combined,
        "component_passes": {},
    }


COMBINERS = {
    "threshold_any": combine_threshold_any,
    "threshold_all": combine_threshold_all,
    "weighted_sum": combine_weighted_sum,
    "geometric_mean": combine_geometric_mean,
}


def combine_scores(components, config):
    """Validate inputs, dispatch a scoring method and apply shared gates."""
    validate_config(config, components)
    lengths = {len(values) for values in components.values()}
    if len(lengths) != 1:
        raise ValueError("All score components must have the same length")
    result = COMBINERS[config["method"]](components, config)

    for name, minimum in config.get("minimums", {}).items():
        minimum_pass = components[name] >= float(minimum)
        result["component_passes"].setdefault(name, minimum_pass)
        result["keep"] &= minimum_pass

    result["combined_score"] = np.asarray(result["combined_score"], dtype=float)
    return result
