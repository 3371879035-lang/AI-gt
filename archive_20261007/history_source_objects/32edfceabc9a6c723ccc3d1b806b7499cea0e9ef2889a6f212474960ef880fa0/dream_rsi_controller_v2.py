"""Non-RL Dream-RSI/RRSI controller for the furnace research ledger.

This controller only reads local proposal/result JSON files. It does not fit a
model, read test labels, or use platform scores as a training signal. Its job
is to make the next research allocation explicit and replayable.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent


def _num(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _round_number(data: dict[str, Any]) -> int | None:
    value = data.get("round")
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _delta_rows(data: dict[str, Any]) -> list[float]:
    """Extract signed local deltas without treating missing fields as zero."""
    out: list[float] = []
    for row in data.get("rows", []):
        if not isinstance(row, dict):
            continue
        for key in (
            "score_delta_vs_r25",
            "score_delta_vs_base6",
            "score_delta_time_vs_t2_parent",
            "score_delta_time",
            "score_delta_total_vs_t2",
            "delta_vs_r25",
            "exact_delta",
        ):
            if key in row:
                value = _num(row[key])
                if value is not None:
                    out.append(value)
                break
    if out:
        return out

    # Some structural runners store one summary per seed/variant instead of a
    # flat rows list. Read those signed means without turning missing values
    # into zero.
    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key in ("mean_score_delta_total", "mean_delta", "mean"):
                number = _num(value.get(key))
                if number is not None:
                    out.append(number)
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(data.get("summary"))
    walk(data.get("summaries"))
    return out


def _family(data: dict[str, Any], path: Path) -> str:
    # Prefer explicit round/source identity over free-text keywords.  The
    # latter can contain both "residual" and "attention" and used to send
    # completed batches back into the wrong island.
    stem = path.stem.lower()
    explicit = {
        "round33_duration_mixture": "new_root_duration_mixture",
        "round35_quantile_residual": "log_relative_hetero",
        "round36_group_cross": "low_capacity_attention",
        "round37_spline_state": "new_root_duration_mixture",
        "round41_predictive_coding": "predictive_coding",
        "round34_sparse_attention": "low_capacity_attention",
        "round32_t2_robust_aggregation": "t2_deep_time",
    }
    for marker, family in explicit.items():
        if marker in stem:
            return family
    text = " ".join(
        str(data.get(k, "")) for k in ("name", "method", "parent", "parent_formula", "comparison")
    ).lower()
    text += " " + path.name.lower()
    if "attention" in text or "attn" in text or "sparse_attention" in text:
        return "low_capacity_attention"
    if "event" in text or "tap-event" in text or "ordered" in text:
        return "legal_ordered_events"
    if "duration" in text or "mixture" in text:
        return "new_root_duration_mixture"
    if "log" in text or "relative" in text or "calibr" in text:
        return "log_relative_hetero"
    if "ratio" in text or "residual" in text or "variance" in text or "weight" in text or "robust_aggregation" in text:
        return "t2_deep_time"
    return "new_root_duration_mixture"


def load_history() -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    for path in sorted(ROOT.glob("round*.json")):
        if "curve" in path.name.lower():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        round_number = _round_number(data)
        if round_number is None:
            continue
        # A protocol-invalid diagnostic must remain in the ledger for audit,
        # but it cannot be used as a signed score observation.  In particular,
        # a provisional result built from a non-equivalent MDV2/parent proxy
        # must not alter family pivot counts.
        protocol_valid = data.get("protocol_valid") is not False
        deltas = _delta_rows(data) if protocol_valid else []
        history.append(
            {
                "round": round_number,
                "file": path.name,
                "family": _family(data, path),
                "deltas": deltas,
                "mean_delta": (sum(deltas) / len(deltas)) if deltas else None,
                "protocol_valid": protocol_valid,
                "all_positive": bool(deltas) and all(x > 0 for x in deltas),
                "has_protocol_boundary": bool(data.get("comparison_boundary") or data.get("data_boundary")),
                "no_test_labels": data.get("no_test_labels_for_fitting") is True,
                "no_rl": data.get("no_rl") is True,
            }
        )
    return sorted(history, key=lambda x: (x["round"], x["file"]))


def family_state(history: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    states: dict[str, dict[str, Any]] = {}
    # Collapse multiple files/variants from the same round to one policy
    # observation. A batch is a decision event, not one event per seed.
    by_family_round: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for item in history:
        by_family_round.setdefault((item["family"], item["round"]), []).append(item)
    for (family, round_number), items in sorted(by_family_round.items()):
        state = states.setdefault(family, {"rounds": [], "nonpositive_tail": 0, "best_mean": None})
        state["rounds"].append(round_number)
        means = [x["mean_delta"] for x in items if x["mean_delta"] is not None]
        mean = max(means) if means else None
        if mean is not None:
            state["best_mean"] = mean if state["best_mean"] is None else max(state["best_mean"], mean)
            state["nonpositive_tail"] = state["nonpositive_tail"] + 1 if mean <= 0 else 0

    return states


def choose_next(history: list[dict[str, Any]]) -> dict[str, Any]:
    states = family_state(history)
    # Keep a minimum high-risk budget. A family with two non-positive rounds is
    # pivoted, but it is replaced by a new structural root rather than another
    # seed/epoch sweep.
    candidates = [
        ("t2_deep_time", "one fold-local variance-aware Time residual with a new representation"),
        ("log_relative_hetero", "one bounded heteroscedastic or quantile Time-only correction"),
        ("legal_ordered_events", "data-boundary audit only until a legal timestamped source exists"),
        ("low_capacity_attention", "one genuinely new sparse Time-residual interaction block"),
        ("predictive_coding", "one group predictive-coding error gate with honest OOF target correction"),
        ("new_root_duration_mixture", "short/mid/long conditional duration mixture with fixed fold-local gates"),
    ]
    queue = []
    for family, hypothesis in candidates:
        state = states.get(family, {"rounds": [], "nonpositive_tail": 0, "best_mean": None})
        if family == "legal_ordered_events" or state["nonpositive_tail"] < 2:
            queue.append(
                {
                    "family": family,
                    "hypothesis": hypothesis,
                    "previous_rounds": state["rounds"][-3:],
                    "previous_best_mean": state["best_mean"],
                    "action": "audit_or_train_one_structural_child",
                }
            )
    return {
        "controller": "dream-rsi-rrsi-v2",
        "parent_for_deployment": "T2_6seed_ProductTime",
        "research_only_parent": "R25_RG12Ratio32",
        "history_files": len(history),
        "history_rounds": sorted({x["round"] for x in history}),
        "family_state": states,
        "next_queue": queue,
        "rules": {
            "local_exact_delta_only": True,
            "platform_receipts_posthoc_only": True,
            "no_test_labels": True,
            "no_rl": True,
            "max_primary_edits_per_child": 1,
            "pivot_after_two_nonpositive_rounds": True,
            "residual_parent_predictions": "inner_oof_required",
            "in_sample_residuals": "diagnostic_only_no_promotion",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "DREAM_RSI_DECISION_V2.json"))
    args = parser.parse_args()
    decision = choose_next(load_history())
    Path(args.output).write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
