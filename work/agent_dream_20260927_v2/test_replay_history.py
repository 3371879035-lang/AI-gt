import importlib.util
from pathlib import Path

import pytest


def load():
    spec = importlib.util.spec_from_file_location("replay_history_tested", Path(__file__).with_name("replay_history.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixtures():
    context = dict(baseline="Product", split="dev0", seed=1,
                   metric="joint_wmape_score_v1", evidence_group="frozen")
    def proposal(ident, batch, primaries, at, parent=None):
        return dict(id=ident, family="memory", component=ident, context=context, batch_path=batch,
                    created_at=f"2026-09-27T00:00:{at:02d}+00:00", parent_id=parent,
                    based_on=[parent] if parent else [], candidate_job_ids=primaries,
                    hypothesis="recorded hypothesis", falsifier="recorded falsifier", operations=["recorded edit"],
                    split_role="development", uses_confirmation=False)
    first = proposal("root_proposal", "r12/BATCH.json", ["root"], 0)
    child = proposal("child_proposal", "r13/BATCH.json", ["child", "shuffle"], 10, "root")
    batches = {}
    results = {}
    feedback = {}
    for key, primaries, start, parent in [("r12/BATCH.json", ["root"], 1, None),
                                           ("r13/BATCH.json", ["child", "shuffle"], 11, "root")]:
        jobs = [dict(id="reference", kind="reference", frozen_at=f"2026-09-27T00:00:{start:02d}+00:00")]
        jobs += [dict(id=ident, kind="candidate", module="memory", parent_id=parent,
                      mechanism_control=ident, frozen_at=f"2026-09-27T00:00:{start:02d}+00:00") for ident in primaries]
        batches[key] = {"jobs": jobs}
        rows = []
        for job in jobs:
            results[key, job["id"]] = dict(id=job["id"], status="completed", proposal=job, seconds=2,
                completed_at=f"2026-09-27T00:00:{start+2:02d}+00:00", official_score=None,
                active_target_diagnostics={"evaluation_wmape": .2, "training_wmape": .1})
            if job["kind"] != "reference":
                rows.append(dict(id=job["id"], signed_delta_score=-1))
        feedback[key] = {"rows": rows}
    return [{"context": context, "proposals": [first]}, {"context": context, "proposals": [child]}], batches, results, feedback


def test_real_proposal_to_job_mapping_and_round_local_references():
    m = load()
    assembled = m.assemble(*fixtures())
    root, child = assembled["proposals"]
    assert child["parent_id"] == "r12/BATCH.json::root"
    assert child["candidate_job_ids"] == ["r13/BATCH.json::child", "r13/BATCH.json::shuffle"]
    assert child["hypothesis"] == "recorded hypothesis"
    assert len(assembled["outcomes"]) == 3
    assert assembled["jobs"]["r12/BATCH.json::root"]["required_job_ids"] == ["r12/BATCH.json::reference"]
    assert all(job.get("kind") != "reference" for job in assembled["jobs"].values())
    replay = m.policy.replay(assembled["proposals"], {}, 20, jobs=assembled["jobs"], outcomes=assembled["outcomes"])
    assert replay["seconds"] == 10
    assert replay["trace"][0]["job_ids"] == ["r12/BATCH.json::reference", "r12/BATCH.json::root"]
    assert replay["trace"][1]["job_ids"] == ["r13/BATCH.json::reference", "r13/BATCH.json::child", "r13/BATCH.json::shuffle"]


def test_missing_historical_prose_is_reported_not_invented():
    m = load()
    requests, batches, results, feedback = fixtures()
    del requests[0]["proposals"][0]["hypothesis"]
    with pytest.raises(ValueError, match="historical proposal rationale"):
        m.assemble(requests, batches, results, feedback)
