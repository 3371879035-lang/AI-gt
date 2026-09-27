"""Hash-checked reconstruction of recorded R12/R13 proposal bundles; no fits.

Proposal rationale is copied only from original REQUEST files. Job outcomes keep
their actual IDs, parents, controls and signed values. There is no imputed
aggregate reward for a proposal with multiple primary jobs.
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


policy = load("_bundled_history_policy", HERE / "policy.py")
v1 = load("_bundled_history_guards", HERE.parent / "agent_dream_20260927/dispatcher.py")


def key(batch, ident):
    return batch + "::" + ident


def assemble(requests, batches, results, feedbacks):
    """Pure namespacing/assembly after file authentication by import_recorded."""
    original = [p for request in requests for p in request["proposals"]]
    contexts = [request["context"] for request in requests]
    v1.require(contexts and all(context == contexts[0] for context in contexts), "Comparable contexts required")
    owners = {}
    for p in original:
        v1.require(all(p.get(field) for field in ("hypothesis", "falsifier", "operations")),
                   "Missing historical proposal rationale; do not impute it")
        for ident in p["candidate_job_ids"]:
            v1.require((p["batch_path"], ident) not in owners, "Ambiguous primary ownership")
            owners[p["batch_path"], ident] = p
    by_raw = {}
    for batch, feedback in feedbacks.items():
        for row in feedback["rows"]:
            by_raw.setdefault(row["id"], []).append((batch, row["id"]))

    def parent_id(ident, at):
        if not ident:
            return None
        matches = [(batch, job) for batch, job in by_raw.get(ident, [])
                   if v1.timestamp(results[batch, job]["completed_at"]) <= v1.timestamp(at)]
        v1.require(len(matches) == 1, "Missing or ambiguous recorded job parent: " + ident)
        return key(*matches[0])

    proposals = []
    for original_p in original:
        p = copy.deepcopy(original_p)
        p["parent_id"] = parent_id(p.get("parent_id"), p["created_at"])
        p["based_on"] = [parent_id(ident, p["created_at"]) for ident in p.get("based_on", [])]
        p["candidate_job_ids"] = [key(p["batch_path"], ident) for ident in p["candidate_job_ids"]]
        proposals.append(p)

    jobs, outcomes, origins = {}, [], {}
    for batch, frozen in batches.items():
        refs = [key(batch, job["id"]) for job in frozen["jobs"] if job.get("kind") == "reference"]
        feedback = {row["id"]: row for row in feedbacks[batch]["rows"]}
        for job in frozen["jobs"]:
            ident = job["id"]
            result = results[batch, ident]
            global_id = key(batch, ident)
            dependencies = [key(batch, dependency) for dependency in job.get("required_job_ids", [])]
            if job.get("kind") != "reference":
                dependencies = list(dict.fromkeys(refs + dependencies))
            # Reference prerequisites belong to this batch only. The replay's
            # global-reference shorthand must not charge future-round refs now.
            jobs[global_id] = dict(seconds=result["seconds"], required_job_ids=dependencies,
                                   historical_kind=job.get("kind"),
                                   mechanism_control=key(batch, job["mechanism_control"]) if job.get("mechanism_control") else None)
            if ident not in feedback:
                continue
            owner = owners.get((batch, ident))
            diagnostics = result.get("active_target_diagnostics") or {}
            evaluation, training = diagnostics.get("evaluation_wmape"), diagnostics.get("training_wmape")
            row = dict(id=global_id, status="completed", split_role="development", context=contexts[0],
                       family=owner["family"] if owner else job.get("module", "recorded_control"),
                       component=owner["component"] if owner else ident,
                       parent_id=parent_id(job.get("parent_id"), job["frozen_at"]),
                       created_at=job["frozen_at"], completed_at=result["completed_at"],
                       delta=feedback[ident]["signed_delta_score"], seconds=result["seconds"],
                       gap=None if evaluation is None or training is None else 50 * (evaluation - training),
                       mechanism_control=jobs[global_id]["mechanism_control"], official_score=None)
            if owner:
                # This is exact recorded proposal metadata, not prose inferred
                # from a winning/losing outcome or supplied to a control job.
                row["operations"] = copy.deepcopy(owner["operations"])
            outcomes.append(row)
            origins[global_id] = dict(batch_path=batch, job_id=ident,
                                     proposal_id=owner["id"] if owner else None,
                                     operation_provenance="original request" if owner else "unavailable for control; not imputed")
    return dict(proposals=proposals, jobs=jobs, outcomes=outcomes, outcome_origins=origins)


def import_recorded(repo_root=REPO):
    root = Path(repo_root)
    requests, batches, results, feedbacks, hashes = [], {}, {}, {}, {}
    for number in (12, 13):
        request_path = f"work/agent_dream_20260927/R{number}_REQUEST.json"
        inputs = v1.Inputs(root)
        request = inputs.json(request_path)
        execution = inputs.json(f"work/agent_dream_20260927/runs/r{number}_dev0/EXECUTION.json")
        selected = execution["selected_proposal_ids"]
        v1.require(set(selected) == {p["id"] for p in request["proposals"]},
                   "Historical unexecuted alternatives require an explicitly partial reconstruction")
        plan, guarded, _ = v1._plan(root, request_path, ranker=lambda *args: {"selected": selected})
        inputs.verify_hashes(guarded.hashes)
        v1.require(set(execution["actual_started_job_ids"]) == {job["id"] for job in plan["scheduler_jobs"]},
                   "Historical dispatch/start set mismatch")
        requests.append(request)
        for batch_path in dict.fromkeys(p["batch_path"] for p in request["proposals"]):
            batch = inputs.json(batch_path)
            run = Path(batch_path).parent
            feedback = inputs.json(run / "FEEDBACK.json")
            v1.require(feedback["status"] == "completed" and feedback["evidence_group"] == request["context"]["evidence_group"],
                       "Incomplete/cross-context feedback")
            batches[batch_path], feedbacks[batch_path] = batch, feedback
            fb = {row["id"]: row for row in feedback["rows"]}
            for job in batch["jobs"]:
                result = inputs.json(run / "jobs" / job["id"] / "result.json")
                v1.require(result["status"] == "completed" and result.get("official_score") is None,
                           "Unfinished or official reward rejected")
                v1.require(result["proposal"] == job and result["id"] == job["id"], "Historical result identity mismatch")
                inputs.read(run / "jobs" / job["id"] / "prediction.npz", result["prediction_sha256"])
                if job["id"] in fb:
                    row = fb[job["id"]]
                    v1.require(row["status"] == "completed" and abs(row["seconds"] - result["seconds"]) < 1e-9,
                               "Feedback/result runtime mismatch")
                    delta = row["metrics"]["score"] - feedback["baseline_metrics"]["score"]
                    v1.require(abs(delta - row["signed_delta_score"]) < 1e-9, "Unbacked signed feedback")
                results[batch_path, job["id"]] = result
        inputs.unchanged()
        hashes.update(inputs.hashes)
    v1.require(len({json.dumps(f["baseline_metrics"], sort_keys=True) for f in feedbacks.values()}) == 1,
               "Baseline metric differs between chronological batches")
    result = assemble(requests, batches, results, feedbacks)
    for path in (Path(__file__), HERE / "policy.py", Path(v1.__file__)):
        hashes[path.relative_to(root).as_posix()] = v1.digest(path.read_bytes())
    result["input_sha256"] = dict(sorted(hashes.items()))
    result["original_policy"] = requests[0]["policy"]
    return result


def run_report():
    source = import_recorded()
    policies = [source["original_policy"], {**source["original_policy"], "id": "v2_stall1", "stall_patience": 1},
                {**source["original_policy"], "id": "v2_stall2", "stall_patience": 2},
                {**source["original_policy"], "id": "v2_no_reservation", "protected_novel_slots": 0}]
    # 60/120 preserve the earlier retained-utility diagnostic. 300/600 are
    # explicitly retrospective longer-budget sensitivity, not new worlds.
    budgets = (60., 120., 300., 600.)
    comparisons = []
    for candidate in policies:
        runs = [policy.replay(source["proposals"], candidate, budget,
                              jobs=source["jobs"], outcomes=source["outcomes"]) for budget in budgets]
        for replay_run in runs:
            replay_run["job_elapsed_seconds_sum"] = replay_run["seconds"]
        comparisons.append(dict(policy=candidate, budgets=list(budgets), runs=runs,
                                selection_gain_auc=sum(run["gain_auc"] for run in runs[:2]) / 2,
                                audit_gain_auc=None))
    chosen = comparisons[0]
    for candidate in comparisons[1:]:
        if candidate["selection_gain_auc"] > chosen["selection_gain_auc"] + 1e-12:
            chosen = candidate
    report = dict(schema_version=1, reconstructed=source, comparisons=comparisons,
                  chosen_policy=chosen["policy"], retained_utility_improved=chosen is not comparisons[0],
                  cost_semantics=dict(field="job_elapsed_seconds_sum", unit="seconds",
                      definition="Sum of unique executed job perf_counter elapsed times, including a pending job's charged portion",
                      process_cpu_seconds=False, parallel_scheduler_wall_clock=False, historical_idle_included=False),
                  frozen_v2_labeling_erratum="The frozen API field seconds means job_elapsed_seconds_sum. It must not be described as CPU seconds or parallel wall-clock. Frozen policy.py remains unchanged; its budget_basis already states elapsed semantics.",
                  evidence_role="Retrospective dev0 realized-menu replay; no independent policy validation",
                  limitations=["Only the five proposals that were actually authored and executed exist in this menu.",
                    "Multi-primary outcomes are released separately; no bundle-average reward is invented.",
                    "Costs sum unique measured job elapsed times, not actual parallel scheduler wall time or CPU time.",
                    "Historical idle time is excluded; original creation/completion timestamps gate access.",
                    "There is no dev2 audit in these records; audit utility is unavailable (null).",
                    "Different trajectories or signed research progress do not establish better retained-best utility.",
                    "Longer 300/600-second budgets are retrospective sensitivity, not extra independent evidence."])
    destination = HERE / "BUNDLED_REPLAY_R12_R13_V2.json"
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return dict(path=str(destination), chosen_policy=chosen["policy"]["id"],
                retained_utility_improved=report["retained_utility_improved"],
                policies=[dict(id=c["policy"]["id"], runs=[dict(budget=b, completed=r["completed"],
                    seconds=r["seconds"], gain_auc=r["gain_auc"], trace=[(t["id"], t["status"]) for t in r["trace"]])
                    for b,r in zip(budgets,c["runs"])]) for c in comparisons])


if __name__ == "__main__":
    print(json.dumps(run_report(), ensure_ascii=False, indent=2))
