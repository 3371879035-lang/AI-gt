import importlib.util
import json
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / "history.py"
SPEC = importlib.util.spec_from_file_location("massdream_history_test", FILE)
history = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(history)
ROOT = FILE.parents[2]


def test_real_receipts_keep_unsubmitted_and_unknown_unknown():
    rows = history.import_history(ROOT)
    by_version = {r["version"]: r for r in rows if r["evidence_kind"] == "official_receipt"}
    assert by_version["V18F"]["official_score"] is None
    assert by_version["V18F"]["status"] == "withdrawn_unsubmitted"
    assert by_version["V19B_time_alt_trajectory_probe"]["official_score"] is None
    assert by_version["V20Y_Iron2p5_V18E_Time"]["official_score"] == 96.4786
    assert by_version["V20X_Aggressive_Dual_2p5x"]["wmape_time"] == .035482
    assert by_version["V20Y_Iron2p5_V18E_Time"]["wmape_iron"] == by_version["V20X_Aggressive_Dual_2p5x"]["wmape_iron"]


def test_history_summaries_cannot_masquerade_as_causal_replay():
    rows = history.import_history(ROOT)
    assert rows and all(r["historical_partial"] for r in rows)
    assert not any(history.causal_replay_eligible(r) for r in rows)
    assert all(r["started_at"] is None and r["completed_at"] is None for r in rows)
    assert all(r["parent_id"] is None for r in rows)
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({r["evidence_group"] for r in rows}) == 2


def test_official_scores_do_not_become_training_or_replay_targets():
    rows = history.import_history(ROOT)
    receipts = [r for r in rows if r["evidence_kind"] == "official_receipt"]
    assert all(all(v is None for v in r["outcome"].values()) for r in receipts)
    flows = [r for r in rows if r["evidence_kind"] == "local_cv_aggregate"]
    assert len(flows) == 8
    assert min(r["outcome"]["delta_score"] for r in flows) < 0
    assert all(r["official_score"] is None for r in flows)


def test_no_parent_proxy_score_fills_unknown_candidate(tmp_path):
    work = tmp_path / "work" / "example"
    work.mkdir(parents=True)
    (tmp_path / "CURRENT_BEST.json").write_text(json.dumps({"current_candidate": {
        "version": "UNKNOWN", "status": "unscored", "parent_score": 99,
        "proxy_score": 100, "official_score": None,
    }}))
    (work / "STATUS.json").write_text(json.dumps({"version": "UNKNOWN", "created": "2026-09-26", "parent": "MISSING", "recipe": {"family": "x"}}))
    rows = history.import_history(tmp_path)
    assert all(r["official_score"] is None for r in rows)
    assert all(r["available_at"] is None for r in rows)
    assert rows[-1]["declared_parent_reference"] == "MISSING"
    assert rows[-1]["parent_id"] is None
