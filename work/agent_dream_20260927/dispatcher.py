"""Fail-closed bridge from an approved proposal subset to one resource queue.

This does not generate proposals or learn a policy. One request is one exact
baseline/split/seed/metric/evidence group. It may contain many structural lines.
The default mode only returns a plan; execution requires execute=True or the
explicit CLI execute action. Frozen historical controllers are never modified.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

CONTEXT_KEYS = {"baseline", "split", "seed", "metric", "evidence_group"}
METRIC = "joint_wmape_score_v1"
RESOURCE_KEYS = {"deadline", "timeout_seconds", "reserve_gib", "reserve_threads",
                 "target_cpu_percent", "default_estimate_gib", "sample_interval",
                 "ramp_interval", "warmup_seconds", "peak_margin", "max_idle_seconds"}
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def timestamp(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(result.tzinfo is not None, "Timezone-aware timestamps required")
    return result


def load_function(path, name):
    spec = importlib.util.spec_from_file_location("_dispatch_" + digest(str(path).encode())[:16], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


class Inputs:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.hashes = {}

    def path(self, value, *, exists=True):
        path = Path(value)
        path = (self.root / path).resolve(strict=exists) if not path.is_absolute() else path.resolve(strict=exists)
        require(path.is_relative_to(self.root), f"Path outside repository: {value}")
        return path

    def read(self, value, expected=None):
        path = self.path(value)
        require(path.is_file(), f"Expected file: {path}")
        data = path.read_bytes()
        key, sha = path.relative_to(self.root).as_posix(), digest(data)
        require(expected is None or sha == expected, f"Input hash mismatch: {key}")
        require(key not in self.hashes or self.hashes[key] == sha, f"Input changed: {key}")
        self.hashes[key] = sha
        return data

    def json(self, value, expected=None):
        return json.loads(self.read(value, expected).decode("utf-8-sig"))

    def verify_hashes(self, hashes):
        require(isinstance(hashes, dict) and hashes, "Frozen input/source hashes required")
        for path, sha in hashes.items():
            self.read(path, sha)

    def unchanged(self):
        for path, sha in list(self.hashes.items()):
            self.read(path, sha)


def validate_context(context):
    require(isinstance(context, dict) and set(context) == CONTEXT_KEYS, "Exact evidence context required")
    require(all(isinstance(context[k], str) and context[k] for k in CONTEXT_KEYS - {"seed"}), "Invalid context strings")
    require(type(context["seed"]) is int, "One concrete seed is required per comparable context")
    require(context["metric"] == METRIC, "Unknown metric contract")
    require(context["split"].startswith("dev") and "confirmation" not in context["split"].lower(), "Development split required")


def protocol(inputs, run, context):
    p = inputs.json(run / "PROTOCOL.json")
    require(p.get("confirmation_used") is False and p.get("test_labels_used") is False,
            "Confirmation/test-label protocol is not eligible for discovery")
    require(p.get("baseline") == context["baseline"] and p.get("evidence_group") == context["evidence_group"]
            and p.get("fold", {}).get("fold") == context["split"], "Protocol evidence context differs")
    require(not set(p["fold"]["train"]) & set(p["fold"]["valid"]), "Training/validation overlap")
    inputs.verify_hashes(p["inputs"])
    return p


def validate_history(inputs, rows, context, cutoff, proposals):
    require(isinstance(rows, list), "History must be a list")
    by_id = {}
    earliest = min([timestamp(p["created_at"]) for p in proposals] + [cutoff])
    for row in rows:
        require(row.get("id") and row["id"] not in by_id, "Duplicate/missing history ID")
        require(row.get("status") == "completed" and row.get("split_role") == "development", "Only completed development history is eligible")
        require(row.get("context") == context, "Unknown/cross-group history cannot enter family averages")
        require(timestamp(row["completed_at"]) <= earliest and timestamp(row["completed_at"]) <= cutoff,
                "Unfinished/future feedback relative to proposal or round cutoff")
        require(timestamp(row["created_at"]) <= timestamp(row["completed_at"]), "Noncausal history timestamps")
        for field in ("delta", "gap", "seconds"):
            require(type(row.get(field)) in (int, float) and math.isfinite(row[field]), "Finite observed history values required")
        require(row["seconds"] >= 0, "Negative observed cost")
        rp = inputs.path(row["result_path"])
        require(rp.name == "result.json" and rp.parent.parent.name == "jobs", "History result must belong to a frozen job")
        result = inputs.json(rp, row["result_sha256"])
        require(result.get("status") == "completed" and result.get("official_score") is None,
                "Unfinished or official reward source rejected")
        require(result["id"] == rp.parent.name and result["completed_at"] == row["completed_at"], "History result identity/time mismatch")
        require(result.get("evidence_group") == context["evidence_group"]
                and result["proposal"]["seed"] == context["seed"], "History result group/seed mismatch")
        require(result["proposal"]["frozen_at"] == row["created_at"], "History creation time differs from frozen job")
        run = rp.parents[2]
        protocol(inputs, run, context)
        batch = inputs.json(run / "BATCH.json")
        matches = [job for job in batch["jobs"] if job["id"] == result["id"]]
        require(batch.get("evidence_group") == context["evidence_group"] and len(matches) == 1
                and matches[0] == result["proposal"], "History result does not belong to its frozen batch")
        inputs.verify_hashes(batch["source_hashes"])
        feedback = inputs.json(run / "FEEDBACK.json")
        require(feedback.get("evidence_group") == context["evidence_group"], "Feedback evidence context differs")
        matches = [r for r in feedback["rows"] if r["id"] == result["id"]]
        require(len(matches) == 1 and matches[0].get("status") == "completed", "Missing completed feedback row")
        require(matches[0]["signed_delta_score"] == row["delta"] and result["seconds"] == row["seconds"], "History reward/cost differs from realized feedback")
        diag = result.get("active_target_diagnostics", {})
        require(diag.get("evaluation_wmape") is not None and diag.get("training_wmape") is not None, "Observed gap diagnostics required")
        gap = 50 * (diag["evaluation_wmape"] - diag["training_wmape"])
        require(abs(gap - row["gap"]) <= 1e-12, "History gap differs from observed diagnostics")
        by_id[row["id"]] = row
    for row in rows:
        parent = row.get("parent_id")
        require(not parent or (parent in by_id and timestamp(by_id[parent]["completed_at"]) <= timestamp(row["created_at"])), "Missing/uncompleted history parent")
    for proposal in proposals:
        for parent in set(proposal.get("based_on", [])) | ({proposal["parent_id"]} if proposal.get("parent_id") else set()):
            require(parent in by_id and timestamp(by_id[parent]["completed_at"]) <= timestamp(proposal["created_at"]), "Missing/uncompleted proposal parent")


def frozen_batch(inputs, path, context):
    path = inputs.path(path)
    require(path.name == "BATCH.json", "Batch source must be BATCH.json")
    batch = inputs.json(path)
    run = path.parent
    p = protocol(inputs, run, context)
    require(batch.get("evidence_group") == context["evidence_group"], "Batch evidence context differs")
    inputs.verify_hashes(batch["source_hashes"])
    jobs, scheduled = {}, {}
    for job in batch["jobs"]:
        require(not job.get("requires_completed_job_ids"), "Producer dependencies require a separately completed hash-bound stage")
        ident = job.get("id", "")
        require(SAFE_ID.fullmatch(ident) and ident not in jobs, "Invalid/duplicate frozen job ID")
        require(job.get("evidence_group") == context["evidence_group"] and job.get("source_hashes") == batch["source_hashes"], "Job does not bind frozen batch sources/context")
        queue = run / "queue" / (ident + ".json")
        require(inputs.json(queue) == job, "Queue file differs from frozen job")
        jobs[ident] = job
    for job in batch["scheduler_jobs"]:
        ident = job.get("id")
        require(ident in jobs and ident not in scheduled, "Duplicate/unknown scheduler job ID")
        command = job.get("command")
        require(isinstance(command, list) and len(command) in (4, 6) and all(isinstance(x, str) for x in command), "Unsupported frozen worker command")
        require(Path(command[0]).resolve() == Path(sys.executable).resolve(), "Worker interpreter differs from this Python runtime")
        worker = inputs.path(command[1])
        require(worker.parent == run.parents[1] and worker.suffix == ".py", "Worker does not belong to batch source directory")
        source_key = worker.relative_to(inputs.root).as_posix()
        require(source_key in batch["source_hashes"], "Worker is not covered by frozen source hash")
        require(command[2] == "worker" and inputs.path(command[3]) == run / "queue" / (ident + ".json"), "Worker queue path differs from frozen job")
        require(len(command) == 4 or command[4:] == ["--fold", context["split"]], "Unexpected worker arguments")
        require(inputs.path(job["cwd"]) == inputs.root, "Worker cwd differs from repository")
        scheduled[ident] = job
    require(set(jobs) == set(scheduled), "Frozen jobs and scheduler jobs differ")
    refs = {ident for ident, job in jobs.items() if job.get("kind") == "reference"}
    require(refs and {jobs[j]["seed"] for j in refs} == set(p["baseline_expert_seeds"]), "Missing or inconsistent mandatory baseline jobs")
    return {"path": path, "run": run, "batch": batch, "jobs": jobs, "scheduled": scheduled, "references": refs}


def closure(batch, primary):
    visited, active = set(), set()

    def visit(ident):
        require(ident in batch["jobs"], f"Missing required job dependency: {ident}")
        if ident in visited:
            return
        require(ident not in active, "Cyclic required job dependencies")
        active.add(ident)
        job = batch["jobs"][ident]
        dependencies = job.get("required_job_ids", [])
        require(isinstance(dependencies, list) and len(set(dependencies)) == len(dependencies), "Invalid/duplicate required job dependencies")
        control = job.get("mechanism_control")
        if job.get("kind") != "reference":
            require(isinstance(control, str) and control, "Candidate/mechanism job requires a frozen control")
        for dependency in dependencies + ([control] if control and control != ident else []):
            visit(dependency)
        active.remove(ident)
        visited.add(ident)

    for ident in sorted(set(primary) | batch["references"]):
        visit(ident)
    return visited


def _plan(repo_root, request_path, ranker=None):
    inputs = Inputs(repo_root)
    request = inputs.json(request_path)
    require(request.get("schema_version") == 1, "Unsupported request schema")
    require(isinstance(request.get("round_id"), str) and SAFE_ID.fullmatch(request["round_id"]), "Safe round ID required")
    context, proposals = request["context"], request["proposals"]
    validate_context(context)
    budget = request["proposal_budget"]
    require(type(budget) is int and budget >= 0, "Nonnegative proposal budget required; it is not a worker limit")
    require(budget or request.get("stop_reason"), "Zero budget requires an explicit stop reason")
    require(isinstance(proposals, list) and len({p["id"] for p in proposals}) == len(proposals), "Duplicate proposal IDs")
    cutoff = timestamp(request["cutoff"])
    for proposal in proposals:
        require(proposal.get("context") == context and proposal.get("split_role") == "development"
                and proposal.get("uses_confirmation") is False, "Proposal evidence boundary differs")
        require(timestamp(proposal["created_at"]) <= cutoff, "Proposal is after the round cutoff")
    validate_history(inputs, request["history"], context, cutoff, proposals)
    batches, roots, owners = {}, {}, {}
    for proposal in proposals:
        path = inputs.path(proposal["batch_path"])
        key = path.relative_to(inputs.root).as_posix()
        batch = batches.setdefault(key, frozen_batch(inputs, path, context)) if key not in batches else batches[key]
        require(timestamp(proposal["created_at"]) <= timestamp(batch["batch"]["frozen_at"]) <= cutoff, "Batch freeze does not follow proposal before cutoff")
        ids = proposal["candidate_job_ids"]
        require(isinstance(ids, list) and ids and len(set(ids)) == len(ids), "Unique nonempty candidate_job_ids required")
        for ident in ids:
            require(ident in batch["jobs"] and ident not in batch["references"], "Unknown/reference primary candidate job")
            require(batch["jobs"][ident]["seed"] == context["seed"], "Candidate seed differs from comparable context")
            require((key, ident) not in owners, "Duplicate primary job assigned to multiple proposals")
            owners[key, ident] = proposal["id"]
        required = closure(batch, ids)
        require(all(batch["jobs"][j]["seed"] == context["seed"] for j in required - batch["references"]), "Mechanism dependency seed differs")
        roots[proposal["id"]] = (key, required)
    if ranker is None:
        controller_path = inputs.path("work/feedback_dream_20260927/controller.py")
        inputs.read(controller_path)
        ranker = load_function(controller_path, "rank_proposals")
    selection = ranker(copy.deepcopy(proposals), copy.deepcopy(request["history"]), copy.deepcopy(request["policy"]), budget)
    selected = selection["selected"]
    require(isinstance(selected, list) and len(set(selected)) == len(selected) and len(selected) <= budget
            and set(selected) <= set(roots), "Ranker selected duplicate/unknown/over-budget proposals")
    all_required = set().union(*(set((key, j) for j in required) for key, required in (roots[p] for p in selected))) if selected else set()
    queue, mappings = [], []
    for key, ident in sorted(all_required):
        batch = batches[key]
        job = copy.deepcopy(batch["scheduled"][ident])
        global_id = digest((key + "\0" + ident).encode())[:20] + "_" + ident[:80]
        job["id"] = global_id
        queue.append(job)
        primary = owners.get((key, ident))
        mappings.append({"scheduler_job_id": global_id, "batch_path": key, "frozen_job_id": ident,
                         "role": "selected_candidate" if primary in selected else "required_baseline_or_mechanism_control",
                         "required_by": [p for p in selected if roots[p][0] == key and ident in roots[p][1]]})
    resources = request.get("resource_policy", {})
    require(isinstance(resources, dict) and set(resources) <= RESOURCE_KEYS, "Unknown resource policy or forbidden fixed worker count")
    scheduler_path = inputs.path("work/structural_dream_20260927/resource_scheduler.py")
    inputs.read(scheduler_path)
    # Reuse the scheduler's validation without launching anything.
    normalizer = load_function(scheduler_path, "_normalize_jobs")
    normalizer(queue, resources.get("default_estimate_gib", 1.25), resources.get("timeout_seconds", 2700))
    run_dir = inputs.path(f"work/agent_dream_20260927/runs/{request['round_id']}/scheduler", exists=False)
    inputs.unchanged()
    receipt = {"schema_version": 1, "status": "planned", "round_id": request["round_id"], "context": context,
               "request_path": inputs.path(request_path).relative_to(inputs.root).as_posix(),
               "proposal_budget": budget, "worker_limit": None, "selected_proposal_ids": selected,
               "proposal_decisions": [{"id": p["id"], "selected": p["id"] in selected,
                                       "unselected_reason": None if p["id"] in selected else (request.get("stop_reason") if budget == 0 else "not_selected_within_proposal_budget")}
                                      for p in proposals], "selection": selection,
               "scheduler_jobs": queue, "job_provenance": mappings,
               "excluded_frozen_jobs": [{"batch_path": key, "frozen_job_id": ident, "reason": "not_selected_and_not_required_dependency"}
                                        for key, batch in batches.items() for ident in batch["jobs"] if (key, ident) not in all_required],
               "scheduler_run_dir": str(run_dir), "resource_policy": resources,
               "input_sha256": dict(sorted(inputs.hashes.items())), "actual_started_job_ids": [],
               "limitations": ["Selection-to-dispatch adapter only; no autonomous proposal or new-policy invention claimed.",
                               "One exact comparable context per request; no cross-group family averages.",
                               "Planning does not train. Execution uses one global resource queue, not proposal_budget workers."]}
    receipt["plan_sha256"] = fingerprint(receipt)
    return receipt, inputs, scheduler_path


def plan_dispatch(repo_root, request_path, *, ranker=None):
    return _plan(repo_root, request_path, ranker)[0]


def dispatch(repo_root, request_path, *, execute=False, executor=None, ranker=None):
    receipt, inputs, scheduler_path = _plan(repo_root, request_path, ranker)
    if not execute:
        return receipt
    if not receipt["scheduler_jobs"]:
        receipt["status"] = "stopped_without_launch"
        return receipt
    inputs.unchanged()
    executor = executor or load_function(scheduler_path, "execute_jobs")
    for row in receipt["job_provenance"]:
        output = inputs.path(row["batch_path"]).parent / "jobs" / row["frozen_job_id"]
        require(not output.exists(), "Existing job output; refuse to relaunch or overwrite: " + str(output))
    outcome = executor(copy.deepcopy(receipt["scheduler_jobs"]), Path(receipt["scheduler_run_dir"]), **receipt["resource_policy"])
    rows = outcome["results"]
    expected = {job["id"] for job in receipt["scheduler_jobs"]}
    require(len(rows) == len(expected) and {row["id"] for row in rows} == expected, "Executor result IDs differ from approved global queue")
    receipt["execution"] = outcome
    receipt["actual_started_job_ids"] = [row["id"] for row in rows if row.get("started_at") is not None]
    receipt["status"] = "execution_completed" if outcome["status"] == "completed" else "execution_partial"
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "execute"), nargs="?", default="plan")
    parser.add_argument("--request", required=True)
    parser.add_argument("--receipt")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    result = dispatch(root, args.request, execute=args.action == "execute")
    if args.receipt:
        destination = Inputs(root).path(args.receipt, exists=False)
        require(destination.is_relative_to(root / "work/agent_dream_20260927/runs"), "Receipt output must be in the new controller runs directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
