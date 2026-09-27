"""Authenticated R12--R22 fixed-menu replay and bounded experimental adoption.

No worker, subprocess, fit, network call or promotion of a model occurs here.
The frozen v2 ranker/replay remains the implementation used for decisions.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


history = _load("_v7_cumulative_history", HERE.parent / "agent_dream_20260927_v6/history.py")
v1 = history.v1
policy = _load("_v7_frozen_policy", HERE.parent / "agent_dream_20260927_v2/policy.py")
BASE = copy.deepcopy(history.CURRENT_POLICY)
# Declared before either temporal partition is scored. At most four variants.
VARIANTS = [BASE,
    {**BASE, "id": "v7_protected_depth_trial", "stall_patience": 3, "protected_novel_slots": 2},
    {**BASE, "id": "v7_fast_pivot_trial", "stall_patience": 1},
    {**BASE, "id": "v7_cost_aware_trial", "cost_weight": 1e-5}]
TRIAL_BUDGET = dict(max_live_batches=2, max_selected_proposals_per_context_per_batch=3,
                    worker_cap=False, expansion_requires_new_explicit_budget=True)
PHASES = dict(earlier=(12, 19), later=(20, 22))


def _key(batch, ident):
    return batch + "::" + ident


def evaluate_group(group, candidate, phase):
    """Replay one exact context and one chronological partition.

    Missing outcomes or costs exclude the whole proposal from utility, retain an
    explicit unknown receipt, and never receive a zero or optimistic score.
    Later replay starts with actually observed earlier history; it is not a
    simulated continuation of an earlier counterfactual policy trajectory.
    """
    low, high = PHASES[phase]
    nodes = [copy.deepcopy(p) for p in group["proposals"] if low <= p["round_number"] <= high]
    rows = group["outcomes"]
    v1.require(all(row["context"] == group["context"] for row in nodes + rows), "Cross-context replay rejected")
    by_id = {row["id"]: row for row in rows}
    v1.require(len(by_id) == len(rows), "Duplicate outcome IDs")
    unknown, eligible, used_jobs = [], [], set()
    for node in nodes:
        closure = policy.ordered_job_closure(group["jobs"], node["candidate_job_ids"])
        missing = [ident for ident in node["candidate_job_ids"] if ident not in by_id]
        missing_cost = [ident for ident in closure if group["jobs"][ident].get("seconds") is None]
        if missing or missing_cost:
            unknown.append(dict(id=node["id"], status="unknown", missing_outcome_ids=missing,
                recorded_elapsed_seconds_by_job={ident: group["jobs"][ident].get(
                    "observed_elapsed_seconds", group["jobs"][ident].get("seconds")) for ident in closure},
                missing_cost_job_ids=missing_cost, reason="partial, failed or unexecuted bundle; no imputation"))
        else:
            eligible.append(node)
            used_jobs.update(closure)
    if not eligible:
        return dict(context=group["context"], phase=phase, run=None, unknown_proposals=unknown,
                    eligible_proposal_count=0, recorded_proposal_count=len(nodes))
    first = min(v1.timestamp(p["created_at"]) for p in eligible)
    initial = [row for row in rows if v1.timestamp(row["completed_at"]) <= first]
    initial_ids = {row["id"] for row in initial}
    # All authenticated outcomes remain in the hidden realized mapping. v2 only
    # releases rows belonging to a selected, completed dependency closure.
    outcomes = [row for row in rows if row["id"] not in initial_ids]
    jobs = {ident: group["jobs"][ident] for ident in group["jobs"] if ident in used_jobs}
    budget = max(1., sum(job["seconds"] for job in jobs.values()))
    result = policy.replay(eligible, candidate, budget, jobs=jobs,
                           initial_history=initial, outcomes=outcomes)
    return dict(context=group["context"], phase=phase, run=result, budget_seconds=budget,
                unknown_proposals=unknown, eligible_proposal_count=len(eligible),
                recorded_proposal_count=len(nodes), initial_observed_history_ids=sorted(initial_ids),
                conditioning="Actual earlier observations, not a counterfactual prior-phase continuation")


def choose_trial(comparisons):
    """Earlier utility selects; a predeclared exploratory tie-break permits use."""
    base = comparisons[0]
    chosen = base
    for candidate in comparisons[1:]:
        value, best = candidate["earlier_gain_auc"], chosen["earlier_gain_auc"]
        if value is not None and (best is None or value > best + 1e-12):
            chosen = candidate
    if chosen is base:
        chosen = comparisons[1]
        reason = "predeclared_experimental_trial_after_tie"
        if base["earlier_gain_auc"] is None:
            reason = "predeclared_experimental_trial_without_comparable_utility"
        elif chosen["earlier_gain_auc"] is not None and chosen["earlier_gain_auc"] < base["earlier_gain_auc"] - 1e-12:
            reason = "predeclared_experimental_trial_despite_lower_retrospective_utility"
    else:
        reason = "earlier_retrospective_utility_selection_for_experimental_trial"
    return dict(policy=copy.deepcopy(chosen["policy"]), selection_reason=reason,
                validated_improvement=False)


def import_recorded(repo):
    """Finite known REQUEST directories, guarded outcomes and explicit costs."""
    inputs = v1.Inputs(repo)
    request_paths = sorted(path for directory in history.REQUEST_DIRS
        for path in (inputs.root / "work" / directory).glob("R*_REQUEST*.json"))
    requests = []
    for path in request_paths:
        number = int(re.match(r"R(\d+)", path.name).group(1))
        if 12 <= number <= 22:
            requests.append((path.relative_to(inputs.root).as_posix(), inputs.json(path), number))
    v1.require(requests, "No R12-R22 request evidence")
    cutoff = datetime.now(timezone.utc).isoformat()
    contexts = {v1.fingerprint(req["context"]): req["context"] for _, req, _ in requests}
    groups, ledger_receipts = {}, []
    for fingerprint, context in contexts.items():
        rows, receipt = history.build_history(inputs.root, context, cutoff)
        inputs.verify_hashes(receipt["input_sha256"])
        groups[fingerprint] = dict(context=context, outcomes=rows, proposals=[], jobs={})
        ledger_receipts.append(receipt)
    batches = {}
    for request_path, request, number in requests:
        group = groups[v1.fingerprint(request["context"])]
        aliases = {row["id"]: history._identity(row["result_path"]) for row in request["history"]}
        def resolve(ident):
            if not ident:
                return None
            v1.require(ident in aliases, "Missing parent in originating request history")
            return aliases[ident]
        for original in request["proposals"]:
            proposal = copy.deepcopy(original)
            proposal["id"] = request_path + "::" + original["id"]
            proposal["parent_id"] = resolve(original.get("parent_id"))
            proposal["based_on"] = [resolve(ident) for ident in original.get("based_on", [])]
            batch_path = inputs.path(original["batch_path"]).relative_to(inputs.root).as_posix()
            proposal["candidate_job_ids"] = [_key(batch_path, ident) for ident in original["candidate_job_ids"]]
            proposal.update(round_number=number, source_request_path=request_path,
                            original_proposal_id=original["id"])
            group["proposals"].append(proposal)
            if batch_path not in batches:
                frozen = v1.frozen_batch(inputs, batch_path, request["context"])
                batch = frozen["batch"]
                run = inputs.path(batch_path).parent
                refs = [_key(batch_path, job["id"]) for job in batch["jobs"] if job.get("kind") == "reference"]
                jobs = {}
                for job in batch["jobs"]:
                    ident = _key(batch_path, job["id"])
                    result_path = run / "jobs" / job["id"] / "result.json"
                    result = inputs.json(result_path) if result_path.is_file() else None
                    seconds = None
                    if result is not None:
                        history._boundary(result)
                        v1.require(result["id"] == job["id"] and result["proposal"] == job,
                                   "Frozen job differs from outcome")
                        v1.require(v1.timestamp(job["frozen_at"]) <= v1.timestamp(result["completed_at"]) <= v1.timestamp(cutoff),
                                   "Noncausal result timestamp")
                        if result["status"] == "completed":
                            seconds = policy._number(result["seconds"], "measured elapsed seconds")
                            v1.require(seconds >= 0, "Negative measured cost")
                            inputs.read(result_path.parent / "prediction.npz", result["prediction_sha256"])
                    deps = [_key(batch_path, d) for d in job.get("required_job_ids", [])]
                    if job.get("kind") != "reference":
                        deps = list(dict.fromkeys(refs + deps))
                    jobs[ident] = dict(seconds=seconds, required_job_ids=deps,
                        observed_elapsed_seconds=result.get("seconds") if result else None,
                        mechanism_control=_key(batch_path, job["mechanism_control"]) if job.get("mechanism_control") else None,
                        historical_kind=job.get("kind"), result_path=result_path.relative_to(inputs.root).as_posix(),
                        status=result["status"] if result else "unexecuted", created_at=job["frozen_at"],
                        completed_at=result.get("completed_at") if result else None)
                feedback = inputs.json(run / "FEEDBACK.json") if (run / "FEEDBACK.json").is_file() else {}
                for row in feedback.get("rows", []):
                    if row.get("status") == "completed":
                        expected = row["metrics"]["score"] - feedback["baseline_metrics"]["score"]
                        v1.require(abs(expected - row["signed_delta_score"]) < 1e-9, "Unbacked signed feedback")
                        v1.require(row["seconds"] == jobs[_key(batch_path, row["id"])]["seconds"], "Feedback cost mismatch")
                batches[batch_path] = jobs
            group["jobs"].update(batches[batch_path])
    for path in (Path(__file__), Path(history.__file__), Path(v1.__file__), Path(policy.__file__),
                 HERE.parent / "agent_dream_20260927_v2/dispatcher.py"):
        inputs.read(path)
    inputs.unchanged()
    # Every context remains separate; no cross-context delta averaging per model.
    return dict(groups=list(groups.values()), cutoff=cutoff,
        provenance=dict(input_sha256=dict(sorted(inputs.hashes.items())), request_paths=[p for p, _, _ in requests]),
        coverage=dict(rounds=sorted({n for _, _, n in requests}), contexts=len(groups),
            request_count=len(requests), completed_outcomes=sum(len(g["outcomes"]) for g in groups.values()),
            recorded_proposals=sum(len(g["proposals"]) for g in groups.values()),
            missing_results=ledger_receipts[0]["missing_results"],
            deferred_results=ledger_receipts[0]["deferred_results"],
            exclusions="Earlier than R12, later than R22, and research outside original recorded REQUEST menus excluded"))


def produce_report(repo):
    source = import_recorded(repo)
    comparisons = []
    for candidate in VARIANTS:
        phases = {phase: [evaluate_group(group, candidate, phase) for group in source["groups"]]
                  for phase in PHASES}
        def mean(phase):
            values = [r["run"]["gain_auc"] for r in phases[phase] if r["run"] is not None]
            return sum(values) / len(values) if values else None
        comparisons.append(dict(policy=copy.deepcopy(candidate), phases=phases,
                                 earlier_gain_auc=mean("earlier"), later_gain_auc=mean("later")))
    chosen = choose_trial(comparisons)
    unknown = [p for phase in comparisons[0]["phases"].values() for group in phase for p in group["unknown_proposals"]]
    return dict(schema_version=1, trial_policy=chosen["policy"],
        policy_sha256=v1.fingerprint(chosen["policy"]), adoption_mode="experimental_trial",
        adopted_mutation=chosen["policy"] != BASE, validated_improvement=False,
        selection_reason=chosen["selection_reason"], trial_budget=copy.deepcopy(TRIAL_BUDGET),
        provenance=source["provenance"], cutoff=source["cutoff"],
        coverage={**source["coverage"], "unknown_proposals": unknown}, comparisons=comparisons,
        reconstructed_groups=source["groups"],
        chronological_partition=dict(earlier="R12-R19B selection", later="R20-R22 reused retrospective check",
            independent_audit=False, later_used_for_selection=False),
        limits=["All historical development data and outcomes were previously reviewed; no fresh audit.",
            "Actual recorded menus only; missing, failed and partially executed bundles are unknown.",
            "Each exact baseline/split/seed/metric/evidence_group is replayed separately.",
            "Mean policy utility across contexts is a descriptive scalar, not pooled model gain or significance.",
            "Reference/control costs sum unique observed job elapsed seconds, excluding idle and parallel speedup.",
            "Full observed menu cost sets each context budget; this hindsight diagnostic does not predict future cost.",
            "Frozen serial replay selects one proposal per decision, so it cannot identify the effect of two protected slots at live capacity three.",
            "Observed failed/partial-job costs remain diagnostic provenance but unknown bundles receive no replay utility.",
            "Later replay conditions on actual earlier history, not an earlier policy counterfactual.",
            "Original proposal creation and result completion constrain visibility; no invented future proposals.",
            "A bounded trial is authorized experimentation, not validated policy or model improvement.",
            "Trial budget must be enforced by the live request/dispatch wrapper; this module launches nothing."])


def verify_adoption(repo, report):
    v1.require(report.get("adoption_mode") == "experimental_trial" and report.get("validated_improvement") is False,
               "Only explicitly unvalidated experimental adoption is supported")
    candidate = report["trial_policy"]
    v1.require(candidate in VARIANTS and candidate != BASE, "Unregistered trial policy")
    v1.require(v1.fingerprint(candidate) == report["policy_sha256"], "Policy hash mismatch")
    v1.require(report["trial_budget"] == TRIAL_BUDGET, "Trial budget differs from predeclared limits")
    inputs = v1.Inputs(repo)
    inputs.verify_hashes(report["provenance"]["input_sha256"])
    inputs.unchanged()
    return copy.deepcopy(candidate)


def save_report(repo, output_path=None):
    report = produce_report(repo)
    verify_adoption(repo, report)
    destination = Path(output_path) if output_path else Path(repo) / "work/agent_dream_20260927_v7/POLICY_TRIAL.json"
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return report


if __name__ == "__main__":
    report = save_report(HERE.parents[1])
    print(json.dumps(dict(trial_policy=report["trial_policy"], coverage=report["coverage"],
                          validated_improvement=False), ensure_ascii=False, indent=2))
