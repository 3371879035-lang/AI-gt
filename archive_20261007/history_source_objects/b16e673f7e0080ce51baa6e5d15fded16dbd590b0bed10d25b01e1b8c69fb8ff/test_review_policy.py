import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("structural_review", Path(__file__).resolve().parents[1] / "review_policy.py")
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def r(ident, score, recipe=None, **kwargs):
    return dict(id=ident, signed_delta_score=score, recipe=recipe or {"width": ident},
                split_role="development", evidence_group="g", branch_id="b", seed=1, **kwargs)


def test_context_isolation_and_unknown_not_zero():
    rows = [r("a", None), r("b", -.2)]
    rows += [dict(r("c", 99), split_role="confirmation"), dict(r("d", 99), evidence_group="other")]
    out = m.analyze_development(rows, "g")
    assert out["recipes"][0]["signed_score"] is None
    assert out["branches"][0]["best_signed_score"] == -.2
    assert sum(out["excluded_records"].values()) == 2
    json.dumps(out, allow_nan=False)


def test_seed_mean_dedup_parent_delta_and_stall_reset_only_on_branch_best():
    rows = [r("a1", .4, {"width": 8, "seed": 1}), dict(r("a2", .2, {"width": 8, "seed": 2}), seed=2)]
    rows += [rows[0], r("b", .1, parent_id="a1"), r("c", .2, parent_id="b"), r("unknown", None)]
    out = m.analyze_development(rows, "g", stall_trials=2)
    assert abs(out["recipes"][0]["signed_score"] - .3) < 1e-10
    assert out["recipes"][2]["parent_deltas"][0]["signed_delta"] == .1
    assert out["branches"][0]["stalled_recipe_count"] == 2
    assert out["branches"][0]["recommendation"] == "redirect_structure"
    assert not out["branches"][0]["automatic_family_stop"]
    assert out["duplicate_seed_records"] == 1
    reset = m.analyze_development(rows + [r("d", .31)], "g", stall_trials=2)
    assert reset["branches"][0]["stalled_recipe_count"] == 0
    threshold = m.analyze_development([r("a", .3), r("b", .305)], "g", min_delta=.01)
    assert threshold["branches"][0]["best_signed_score"] == .305
    assert threshold["branches"][0]["stalled_recipe_count"] == 1


def test_explicit_baseline_fold_guard_and_nonfinite_unknown():
    rows = [dict(r("a", float("nan")), baseline="champ", fold_group="dev0"),
            dict(r("b", .9), baseline="old", fold_group="dev0"),
            dict(r("c", .9), baseline="champ", fold_group="holdout")]
    out = m.analyze_development(rows, {"evidence_group": "g", "baseline": "champ", "fold_group": "dev0"})
    assert out["included_records"] == 1 and out["branches"][0]["best_signed_score"] is None
    assert out["branches"][0]["stalled_recipe_count"] == 0
    json.dumps(out, allow_nan=False)
