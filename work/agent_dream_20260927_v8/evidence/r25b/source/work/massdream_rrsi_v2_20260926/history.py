"""Import historical *evidence*, never reconstruct missing discovery events.

Official scores live outside ``outcome`` and are not replay rewards. All imported
summaries are partial: report dates are not proposal/observation timestamps.
Repeated folds and studies share an evidence group because they reuse V2 rows.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

TRAIN_GROUP = "synthetic_round2_v2:shared_2754_training_rows"
TEST_GROUP = "synthetic_round2_v2:shared_322_official_rows"


def _number(value):
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def _record(identity, source, *, version=None, kind="summary", status=None):
    key = "historical-" + hashlib.sha256(identity.encode()).hexdigest()[:20]
    return {
        "id": key, "node_id": key, "version": version,
        "parent_id": None, "lineage_id": None, "depth": None,
        "family": "historical_summary", "island": "historical",
        "recipe": None, "status": status or "completed",
        "source": source, "evidence_kind": kind,
        "historical_partial": True, "replay_eligible": False,
        "missing_metadata": ["proposal_time", "completion_time", "visible_observations", "canonical_effective_recipe", "measured_cost"],
        "started_at": None, "completed_at": None, "available_at": None,
        "cost": None, "evidence_group": TEST_GROUP if kind == "official_receipt" else TRAIN_GROUP,
        "official_score": None, "wmape_iron": None, "wmape_time": None,
        "outcome": {"delta_score": None, "delta_iron": None, "delta_time": None},
    }


def _submission(record, payload):
    record["source_status"] = payload.get("status")
    record["official_score"] = _number(payload.get("official_score", payload.get("score")))
    for key in ("wmape_iron", "wmape_time"):
        record[key] = _number(payload.get(key))
    record["method"] = payload.get("method")
    record["archive"] = payload.get("archive", payload.get("canonical_path"))
    record["result_csv_sha256"] = payload.get("result_csv_sha256")
    # A missing score never becomes a failure or a zero reward.
    raw_status = str(payload.get("status", ""))
    if "withdrawn" in raw_status:
        record["status"] = "withdrawn_unsubmitted"
        record["official_score"] = None
    elif record["official_score"] is None:
        record["status"] = "unscored"
    else:
        record["status"] = "completed"
    return record


def causal_replay_eligible(record):
    """Conservative completeness check; the replay engine also checks ordering."""
    return bool(
        not record.get("historical_partial", True)
        and record.get("status") == "completed"
        and record.get("started_at") and record.get("completed_at")
        and isinstance(record.get("recipe"), dict) and record["recipe"]
        and _number(record.get("cost")) is not None
        and _number(record.get("outcome", {}).get("delta_score")) is not None
    )


def import_history(repo_root: Path) -> list[dict]:
    """Read ledger, current pointers and archived status summaries deterministically.

    Different provenance records are retained rather than pretending they are
    independent trials. CURRENT_BEST is the current authority on candidate state;
    stale status reports remain tagged as archival evidence, not a second score.
    No training CSV, hidden answer, leaderboard proxy or date-to-time conversion.
    """
    root = Path(repo_root)
    records = []
    known_hashes = {}
    known_versions = {}
    known_archives = {}
    ledger = root / "SUBMISSION_LEDGER.csv"
    if ledger.exists():
        with ledger.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                version = row["version"]
                rec = _submission(_record("ledger:" + version, "SUBMISSION_LEDGER.csv", version=version, kind="official_receipt"), row)
                records.append(rec)
                known_versions[version] = rec
                if rec.get("archive"):
                    known_archives[rec["archive"].rstrip("/")] = rec
                if rec.get("result_csv_sha256"):
                    known_hashes[rec["result_csv_sha256"]] = rec

    state_path = root / "CURRENT_BEST.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8-sig"))
        entries = [state.get("current_best"), state.get("current_candidate")]
        for field in ("other_candidates", "withdrawn_candidates", "unscored_candidates"):
            entries.extend(state.get(field, []))
        for item in filter(None, entries):
            version = item.get("version")
            existing = known_hashes.get(item.get("result_csv_sha256")) or known_versions.get(version)
            # Expanded state names can alias short ledger names. Only merge an
            # exact archive match with the exact same recorded score.
            archive_match = known_archives.get(str(item.get("archive", "")).rstrip("/"))
            if existing is None and archive_match is not None and archive_match["official_score"] == _number(item.get("score")):
                existing = archive_match
            if existing is not None:
                existing["state_alias"] = version
                existing["current_state_source"] = "CURRENT_BEST.json"
                # Current state is authoritative but never fills absent scores
                # from a parent's or proxy's score.
                if item.get("status"):
                    existing["current_state_status"] = item["status"]
                continue
            rec = _submission(_record("current:" + str(version), "CURRENT_BEST.json", version=version, kind="official_receipt"), item)
            records.append(rec)
            known_versions[version] = rec
            if rec.get("result_csv_sha256"):
                known_hashes[rec["result_csv_sha256"]] = rec

    work = root / "work"
    if work.exists():
        # Only existing project status files, not runtime-generated histories.
        for path in sorted(work.glob("*/*STATUS.json")):
            if path.parent.name.startswith("massdream_rrsi_v2_"):
                continue
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            source = path.relative_to(root).as_posix()
            version = data.get("version") or data.get("preferred_candidate") or path.parent.name
            rec = _record("status:" + source, source, version=version)
            rec["source_status"] = data.get("status", data.get("candidate_status", data.get("decision")))
            rec["archive_metadata"] = data
            rec["recipe"] = data.get("recipe") if isinstance(data.get("recipe"), dict) else None
            rec["declared_parent_reference"] = data.get("structural_parent", data.get("parent"))
            rec["report_date_only"] = data.get("recorded_at", data.get("created", data.get("date")))
            records.append(rec)

            # Aggregates remain one node per flow, not 10 synthetic worlds.
            for flow, gain in sorted(data.get("all_frozen_mean_gains", {}).items()):
                flow_rec = _record("cv:" + source + ":" + flow, source, version=flow, kind="local_cv_aggregate")
                flow_rec["family"] = "non_tree_frozen_flow"
                flow_rec["outcome"]["delta_score"] = _number(gain)
                flow_rec["comparison_baseline"] = data.get("official_champion_unchanged", {}).get("version")
                records.append(flow_rec)

            if path.parent.name == "structural_depth_20260926":
                candidate = data.get("candidate", {})
                candidate_id = candidate.get("id", "unknown")
                leaf = _submission(_record("receipt:" + source + ":" + candidate_id, source, version=candidate_id, kind="official_receipt"), candidate)
                receipt = candidate.get("official_result", {})
                for target in ("iron", "time"):
                    leaf["wmape_" + target] = _number(receipt.get("wmape_" + target))
                leaf["local_evidence"] = data.get("frozen_protocol", {})
                # Deliberately do not place its CV delta into official outcome.
                records.append(leaf)
    return records


def summarize_history(records):
    return {
        "records": len(records),
        "official_scored_receipts": sum(r["evidence_kind"] == "official_receipt" and r["official_score"] is not None for r in records),
        "local_cv_aggregate_records": sum(r["evidence_kind"] == "local_cv_aggregate" for r in records),
        "partial_records": sum(bool(r["historical_partial"]) for r in records),
        "causal_replay_eligible": sum(causal_replay_eligible(r) for r in records),
        "evidence_groups": sorted({r["evidence_group"] for r in records}),
        "limitation": "shared-row evidence groups, not independent worlds; no invented times/parents; official scores are receipt metadata only",
    }
