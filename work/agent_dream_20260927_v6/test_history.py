"""Cumulative evidence must preserve actual sources, contexts and parent identities."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
CUTOFF = "2026-09-28T00:00:00+00:00"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return path


def load_history():
    path = HERE / "history.py"
    assert path.exists(), "Cumulative history and policy adoption are not implemented"
    spec = importlib.util.spec_from_file_location("_history_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def context(split="dev0"):
    return dict(baseline="ProductAugmented_322", split=split, seed=260927,
                metric="joint_wmape_score_v1", evidence_group="same-data")


def stage(repo, number, *, name="same", parent=None, history=(), split="dev0", failed=False):
    ctx = context(split)
    created = f"2026-09-27T{number:02d}:00:00+00:00"
    done = f"2026-09-27T{number:02d}:01:00+00:00"
    run = repo / f"work/structural_r{number}/runs/{split}"
    source = repo / f"work/structural_r{number}/source.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("# immutable fixture source\n", encoding="utf-8")
    hashes = {source.relative_to(repo).as_posix(): sha(source)}
    job = dict(id=name, seed=260927, frozen_at=created, kind="candidate",
               parent_id=parent, mechanism_control=name, recipe={"family": "test-root"})
    write(run / "PROTOCOL.json", dict(confirmation_used=False, test_labels_used=False,
          baseline=ctx["baseline"], evidence_group=ctx["evidence_group"], inputs=hashes,
          fold=dict(fold=split, train=[0, 1], valid=[2])))
    batch_path = write(run / "BATCH.json", dict(jobs=[job], evidence_group=ctx["evidence_group"], source_hashes=hashes))
    result_path = write(run / "jobs" / name / "result.json", dict(id=name, proposal=job,
        status="failed" if failed else "completed", official_score=None, completed_at=done,
        evidence_group=ctx["evidence_group"], seconds=1., error="fixture error" if failed else None,
        active_target_diagnostics=dict(evaluation_wmape=.03, training_wmape=.02)))
    if not failed:
        write(run / "FEEDBACK.json", dict(evidence_group=ctx["evidence_group"], rows=[
            dict(id=name, status="completed", signed_delta_score=-.01)]))
    row = dict(id=name, status="completed", split_role="development", context=ctx,
        family="test-root", component=name, parent_id=parent, mechanism_control=name,
        created_at=created, completed_at=done, delta=-.01, gap=50*(.03-.02), seconds=1.,
        result_path=result_path.relative_to(repo).as_posix(), result_sha256=sha(result_path))
    proposal = dict(id=f"proposal{number}", family="test-root", component=name,
        parent_id=parent, based_on=[parent] if parent else [], created_at=created,
        split_role="development", uses_confirmation=False, context=ctx,
        hypothesis="Test a real mechanism", falsifier="No paired improvement",
        operations=[f"mechanism {number}"], candidate_job_ids=[name],
        batch_path=batch_path.relative_to(repo).as_posix())
    request = dict(context=ctx, cutoff=created, history=list(history), proposals=[proposal])
    request_path = write(repo / f"work/agent_dream_20260927/R{number}_REQUEST.json", request)
    return row, request_path, result_path


def two_generations(repo):
    parent, _, _ = stage(repo, 12)
    alias = {**parent, "id": "parent_alias", "mechanism_control": "parent_alias"}
    child, _, _ = stage(repo, 13, parent="parent_alias", history=[alias])
    return parent, child


def test_two_generations_deduplicate_sources_and_preserve_namespaced_parent(tmp_path):
    h = load_history()
    parent, child = two_generations(tmp_path)
    rows, receipt = h.build_history(tmp_path, context(), CUTOFF)
    assert len(rows) == 2  # parent appeared in both its original batch and later history
    by_path = {r["result_path"]: r for r in rows}
    assert len({r["id"] for r in rows}) == 2  # both raw IDs were "same"
    assert by_path[child["result_path"]]["parent_id"] == by_path[parent["result_path"]]["id"]
    h.v1.validate_history(h.v1.Inputs(tmp_path), rows, context(), h.v1.timestamp(CUTOFF), [])
    assert receipt["history_sha256"] == h.fingerprint(rows)
    assert any(p.endswith("R12_REQUEST.json") for p in receipt["input_sha256"])


def test_other_context_has_semantic_experience_but_no_numeric_reward(tmp_path):
    h = load_history()
    stage(tmp_path, 12)
    stage(tmp_path, 13, split="dev1")
    rows, receipt = h.build_history(tmp_path, context(), CUTOFF)
    assert len(rows) == 1 and rows[0]["context"] == context()
    other = [r for r in receipt["semantic_experiences"] if r["context"]["split"] == "dev1"]
    assert len(other) == 1 and other[0]["outcome"] == "no_gain_over_reference"
    assert not ({"delta", "gap", "seconds", "score"} & set(other[0]))


@pytest.mark.parametrize("field,value,match", [
    ("official_score", 96., "official"),
    ("completed_at", "2027-01-01T00:00:00+00:00", "future"),
])
def test_invalid_result_reward_or_future_is_rejected(tmp_path, field, value, match):
    h = load_history()
    _, _, path = stage(tmp_path, 12)
    result = json.loads(path.read_text()); result[field] = value; write(path, result)
    with pytest.raises(ValueError, match=match):
        h.build_history(tmp_path, context(), CUTOFF)


def test_missing_parent_is_rejected_instead_of_guessed_from_names(tmp_path):
    h = load_history()
    stage(tmp_path, 12)
    stage(tmp_path, 13, parent="same")  # no recorded history alias authorizes this edge
    with pytest.raises(ValueError, match="parent|Parent"):
        h.build_history(tmp_path, context(), CUTOFF)


def test_failed_execution_kept_as_semantic_evidence_not_model_reward(tmp_path):
    h = load_history()
    stage(tmp_path, 12, failed=True)
    rows, receipt = h.build_history(tmp_path, context(), CUTOFF)
    assert rows == []
    assert receipt["semantic_experiences"][0]["outcome"] == "execution_failed"
    assert receipt["semantic_experiences"][0]["error"] == "fixture error"


def test_original_source_hash_guards_are_not_relaxed(tmp_path):
    h = load_history()
    stage(tmp_path, 12)
    (tmp_path / "work/structural_r12/source.py").write_text("# changed\n")
    with pytest.raises(ValueError, match="hash"):
        h.build_history(tmp_path, context(), CUTOFF)


def test_v5_completed_generation_is_imported_but_declared_deferred_job_is_not(tmp_path):
    h = load_history()
    parent, _, _ = stage(tmp_path, 12)
    alias = {**parent, "id": "parent_alias", "mechanism_control": "parent_alias"}
    child, request_path, result_path = stage(tmp_path, 20, parent="parent_alias", history=[alias])
    new_request = tmp_path / "work/agent_dream_20260927_v5/R20_REQUEST_dev0.json"
    new_request.parent.mkdir(parents=True, exist_ok=True)
    request_path.replace(new_request)
    run = result_path.parents[2]
    batch = json.loads((run / "BATCH.json").read_text())
    deferred = {**batch["jobs"][0], "id": "deferred", "parent_id": None, "mechanism_control": "deferred"}
    batch["jobs"].append(deferred); write(run / "BATCH.json", batch)
    feedback = json.loads((run / "FEEDBACK.json").read_text())
    feedback["deferred_job_ids"] = ["deferred"]; write(run / "FEEDBACK.json", feedback)
    rows, receipt = h.build_history(tmp_path, context(), CUTOFF)
    assert len(rows) == 2 and any(r["result_path"] == child["result_path"] for r in rows)
    assert len(receipt["deferred_results"]) == 1 and not receipt["missing_results"]
    assert all("deferred" not in r["id"] for r in receipt["semantic_experiences"])


def replay(repo, improved=False):
    return write(repo / "work/agent_dream_20260927_v2/BUNDLED_REPLAY_R12_R13_V2.json",
        dict(retained_utility_improved=improved, chosen_policy={"id": "unverified_mutation"},
             evidence_role="Retrospective dev0 realized-menu replay; no independent policy validation"))


@pytest.mark.parametrize("improved,reason", [(False, "replay_no_improvement"), (True, "independent_audit_unavailable")])
def test_replay_never_silently_promotes_unverified_policy(tmp_path, improved, reason):
    h = load_history()
    path = replay(tmp_path, improved)
    artifact = h.adopt_policy(tmp_path)
    assert artifact["policy"] == dict(id="v2_lineage_causal", stall_patience=2,
                                      edit_budget=2, protected_novel_slots=1)
    assert artifact["reason"] == reason and artifact["adopted_mutation"] is False
    assert artifact["replay_sha256"] == sha(path)
    assert artifact["policy_sha256"] == h.fingerprint(artifact["policy"])


def bound_request(h, repo):
    stage(repo, 12); replay(repo)
    rows, receipt = h.build_history(repo, context(), CUTOFF)
    ledger = write(repo / "work/agent_dream_20260927_v5/ledger.json", receipt)
    artifact = h.adopt_policy(repo)
    adopted = write(repo / "work/agent_dream_20260927_v5/adoption.json", artifact)
    request = dict(context=context(), cutoff=CUTOFF, history=rows, policy=artifact["policy"],
        ledger_path=ledger.relative_to(repo).as_posix(), ledger_sha256=sha(ledger),
        adoption_path=adopted.relative_to(repo).as_posix(), adoption_sha256=sha(adopted))
    return write(repo / "work/agent_dream_20260927_v5/REQUEST.json", request)


def test_execution_policy_must_equal_bound_adoption(tmp_path, monkeypatch):
    h = load_history()
    request = bound_request(h, tmp_path)
    value = json.loads(request.read_text()); value["policy"]["stall_patience"] = 99; write(request, value)
    monkeypatch.setattr(h.v2, "execute_group", lambda *a, **kw: pytest.fail("must reject before dispatch"))
    with pytest.raises(ValueError, match="policy|Policy"):
        h.execute_group(tmp_path, [request], tmp_path / "output")


def test_dispatch_receives_bound_policy_and_detects_source_change_after_run(tmp_path, monkeypatch):
    h = load_history()
    request = bound_request(h, tmp_path)
    calls = []
    def executor(repo, requests, diagnostics, output, **kwargs):
        calls.append(json.loads(Path(requests[0]).read_text())["policy"])
        (tmp_path / "work/structural_r12/source.py").write_text("# changed during execution\n")
        return {"status": "completed"}
    monkeypatch.setattr(h.v2, "execute_group", executor)
    with pytest.raises(ValueError, match="hash|changed"):
        h.execute_group(tmp_path, [request], tmp_path / "output")
    assert calls == [h.CURRENT_POLICY]
