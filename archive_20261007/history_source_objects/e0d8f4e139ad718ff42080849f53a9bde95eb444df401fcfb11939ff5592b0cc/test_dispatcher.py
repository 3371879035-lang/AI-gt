"""Contract tests with temporary files and a fake executor; no model training."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
spec = importlib.util.spec_from_file_location("tested_dispatcher", HERE / "dispatcher.py")
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def sha(path):
    return d.digest(path.read_bytes())


@pytest.fixture
def request_files(tmp_path):
    root = tmp_path
    for rel in ("work/feedback_dream_20260927/controller.py", "work/structural_dream_20260927/resource_scheduler.py"):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REPO / rel).read_bytes())
    context = dict(baseline="fixture_baseline", split="dev0", seed=1,
                   metric=d.METRIC, evidence_group="fixture_evidence_group")
    inputs = root / "data.json"
    write(inputs, {"public_training_fixture": True})

    def batch(stage, names, frozen_at):
        stage_dir = root / "work" / stage
        worker = stage_dir / "research.py"
        worker.parent.mkdir(parents=True, exist_ok=True)
        worker.write_text("raise RuntimeError('Test fixture must never be executed')\n", encoding="utf-8")
        sources = {worker.relative_to(root).as_posix(): sha(worker)}
        run = stage_dir / "runs" / "dev0"
        jobs = [dict(id="baseline", kind="reference", seed=1, frozen_at=frozen_at,
                     source_hashes=sources, evidence_group=context["evidence_group"])]
        for name, control in names:
            jobs.append(dict(id=name, kind="candidate", seed=1, frozen_at=frozen_at,
                             mechanism_control=control, source_hashes=sources,
                             evidence_group=context["evidence_group"]))
        scheduled = []
        for job in jobs:
            queue = run / "queue" / (job["id"] + ".json")
            write(queue, job)
            scheduled.append(dict(id=job["id"], command=[sys.executable, str(worker), "worker", str(queue), "--fold", "dev0"],
                                  cwd=str(root), threads=1, estimate_gib=0.1))
        write(run / "BATCH.json", dict(frozen_at=frozen_at, jobs=jobs, scheduler_jobs=scheduled,
                                       source_hashes=sources, evidence_group=context["evidence_group"]))
        write(run / "PROTOCOL.json", dict(baseline=context["baseline"], evidence_group=context["evidence_group"],
                                           confirmation_used=False, test_labels_used=False,
                                           fold=dict(fold="dev0", train=[0, 1], valid=[2]), baseline_expert_seeds=[1],
                                           inputs={inputs.relative_to(root).as_posix(): sha(inputs)}))
        return run, jobs

    history_run, history_jobs = batch("history_fixture", [("past", "past")], "2026-09-27T00:00:00+00:00")
    result_path = history_run / "jobs" / "past" / "result.json"
    source = dict(id="past", status="completed", proposal=history_jobs[1], official_score=None,
                  completed_at="2026-09-27T00:00:30+00:00", evidence_group=context["evidence_group"],
                  seconds=1.0, active_target_diagnostics=dict(evaluation_wmape=0.1, training_wmape=0.1))
    write(result_path, source)
    write(history_run / "FEEDBACK.json", dict(evidence_group=context["evidence_group"],
                                               rows=[dict(id="past", status="completed", signed_delta_score=0.1)]))
    history = [dict(id="past", status="completed", split_role="development", context=context,
                    family="winning_family", component="fixture", parent_id=None,
                    created_at=history_jobs[1]["frozen_at"], completed_at=source["completed_at"],
                    delta=0.1, gap=0.0, seconds=1.0, result_path=result_path.relative_to(root).as_posix(),
                    result_sha256=sha(result_path))]
    run, _ = batch("candidate_fixture", [("control", "control"), ("winner", "control"), ("loser", "loser")], "2026-09-27T00:02:00+00:00")
    proposals = []
    for name, family in (("winner", "winning_family"), ("loser", "new_family")):
        proposals.append(dict(id=name, family=family, component="fixture", parent_id="past", based_on=["past"],
                              created_at="2026-09-27T00:01:00+00:00", split_role="development", uses_confirmation=False,
                              hypothesis="fixture hypothesis", falsifier="fixture failure", operations=["fixture edit"],
                              new_component=False, consecutive_mechanism_failures=0, context=context,
                              batch_path=(run / "BATCH.json").relative_to(root).as_posix(), candidate_job_ids=[name]))
    request = dict(schema_version=1, round_id="test_round", cutoff="2026-09-27T00:03:00+00:00",
                   proposal_budget=1, context=context, policy=dict(id="policy0", gain_weight=1., novelty_weight=.002,
                   gap_weight=0., cost_weight=0., stall_patience=3, edit_budget=2, protected_novel_slots=1),
                   history=history, proposals=proposals, resource_policy=dict(reserve_gib=1., reserve_threads=1))
    path = root / "request.json"
    write(path, request)
    return root, path, request, run


def test_default_plan_never_calls_executor(request_files):
    root, path, _, _ = request_files
    def forbidden(*args, **kwargs):
        pytest.fail("Planning invoked executor")
    out = d.dispatch(root, path, executor=forbidden)
    assert out["status"] == "planned" and out["actual_started_job_ids"] == []
    assert out["selected_proposal_ids"] == ["winner"]
    assert {m["frozen_job_id"] for m in out["job_provenance"]} == {"winner", "control", "baseline"}
    assert out["proposal_decisions"][1]["unselected_reason"] == "not_selected_within_proposal_budget"
    assert "request.json" in out["input_sha256"]


def test_execute_refuses_existing_frozen_job_output(request_files):
    root, path, _, run = request_files
    write(run / 'jobs' / 'winner' / 'result.json', {'status': 'completed'})
    with pytest.raises(ValueError, match='Existing job output'):
        d.dispatch(root, path, execute=True, executor=lambda *a, **k: pytest.fail('Old job relaunched'))


def test_producer_dependency_requires_separate_completed_stage(request_files):
    root, path, _, run = request_files
    batch = json.loads((run / 'BATCH.json').read_text())
    job = next(x for x in batch['jobs'] if x['id'] == 'winner')
    job['requires_completed_job_ids'] = ['control']
    write(run / 'BATCH.json', batch)
    write(run / 'queue' / 'winner.json', job)
    with pytest.raises(ValueError, match='Producer dependencies'):
        d.plan_dispatch(root, path)


def test_execute_only_selected_and_required_jobs_one_global_call(request_files):
    root, path, _, _ = request_files
    calls = []
    def fake(jobs, run_dir, **kwargs):
        calls.append((jobs, run_dir, kwargs))
        assert "max_workers" not in kwargs and "proposal_budget" not in kwargs
        actual_queue_jobs = [json.loads(Path(j["command"][3]).read_text())["id"] for j in jobs]
        assert set(actual_queue_jobs) == {"winner", "control", "baseline"}
        assert "loser" not in actual_queue_jobs
        return dict(status="completed", results=[dict(id=j["id"], status="completed", started_at=1., exit_code=0) for j in jobs])
    out = d.dispatch(root, path, execute=True, executor=fake)
    assert len(calls) == 1 and len(calls[0][0]) == 3  # Budget 1 permits required jobs, not one worker.
    assert out["status"] == "execution_completed"
    assert set(out["actual_started_job_ids"]) == {j["id"] for j in out["scheduler_jobs"]}


@pytest.mark.parametrize("defect", ["confirmation", "cross_context", "incomplete", "future", "missing_parent", "outside_result"])
def test_unsafe_history_rejected_before_ranking_or_execution(request_files, defect):
    root, path, request, _ = request_files
    row = request["history"][0]
    if defect == "confirmation":
        row.update(split_role="confirmation", delta=1000000.)
    elif defect == "cross_context":
        row["context"] = {**row["context"], "seed": 2}
    elif defect == "incomplete":
        row["status"] = "running"
    elif defect == "future":
        row["completed_at"] = "2026-09-27T00:10:00+00:00"
    elif defect == "missing_parent":
        request["proposals"][0]["based_on"] = ["uncompleted_parent"]
    else:
        row["result_path"] = str(Path(__file__).resolve())
    write(path, request)
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid history reached ranker/executor")
    with pytest.raises(ValueError):
        d.dispatch(root, path, execute=True, ranker=forbidden, executor=forbidden)


@pytest.mark.parametrize("defect", ["missing_dependency", "duplicate_job", "queue_changed", "wrong_queue_path", "wrong_source", "duplicate_primary", "confirmation_protocol"])
def test_frozen_batch_defects_fail_closed(request_files, defect):
    root, path, request, run = request_files
    batch_path = run / "BATCH.json"
    batch = json.loads(batch_path.read_text())
    if defect == "missing_dependency":
        batch["jobs"][2]["required_job_ids"] = ["missing_control"]
        write(run / "queue/winner.json", batch["jobs"][2])
    elif defect == "duplicate_job":
        batch["jobs"].append(copy.deepcopy(batch["jobs"][2]))
    elif defect == "queue_changed":
        changed = {**batch["jobs"][2], "seed": 2}
        write(run / "queue/winner.json", changed)
    elif defect == "wrong_queue_path":
        batch["scheduler_jobs"][2]["command"][3] = str(run / "queue/loser.json")
    elif defect == "wrong_source":
        worker = run.parents[1] / "research.py"
        worker.write_text("changed frozen source", encoding="utf-8")
    elif defect == "duplicate_primary":
        request["proposals"][1]["candidate_job_ids"] = ["winner"]
        write(path, request)
    else:
        proto_path = run / "PROTOCOL.json"
        proto = json.loads(proto_path.read_text())
        proto["confirmation_used"] = True
        write(proto_path, proto)
    write(batch_path, batch)
    with pytest.raises(ValueError):
        d.plan_dispatch(root, path)


def test_explicit_zero_budget_stops_without_launch(request_files):
    root, path, request, _ = request_files
    request.update(proposal_budget=0, stop_reason="development branch budget exhausted")
    write(path, request)
    def forbidden(*args, **kwargs):
        pytest.fail("Zero proposal budget launched work")
    out = d.dispatch(root, path, execute=True, executor=forbidden)
    assert out["status"] == "stopped_without_launch" and out["scheduler_jobs"] == []


def test_source_incomplete_even_when_history_claims_completed(request_files):
    root, path, request, _ = request_files
    row = request["history"][0]
    result_path = root / row["result_path"]
    source = json.loads(result_path.read_text())
    source["status"] = "running"
    write(result_path, source)
    row["result_sha256"] = sha(result_path)
    write(path, request)
    with pytest.raises(ValueError, match="Unfinished"):
        d.plan_dispatch(root, path)
