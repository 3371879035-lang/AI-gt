"""Pure development-only selection shared by live dispatch and causal replay.

The caller authenticates source/result files (the frozen dispatcher does this).
This module validates the supplied causal records, not the truth of mechanism
prose or model implementation. ``new_component`` and declared failure counts
never determine admission. No fit, subprocess, persistence, or network access.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
import hashlib
import json
import math
import re


DEFAULT = dict(id="policy_v2", gain_weight=1., novelty_weight=.002,
               gap_weight=0., cost_weight=0., stall_patience=3, edit_budget=2,
               protected_novel_slots=1, progress_epsilon=1e-12)
CONTEXT_KEYS = {"baseline", "split", "seed", "metric", "evidence_group"}
PUBLIC_KEYS = {"id", "family", "component", "parent_id", "based_on", "created_at",
               "split_role", "uses_confirmation", "context", "world", "hypothesis",
               "falsifier", "operations", "candidate_job_ids", "batch_path"}
TUNING_ONLY = re.compile(r"\b(epochs?|learning.rate|batch.size|width|depth|patience|seeds?)\b", re.I)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _time(value):
    _require(isinstance(value, str), "Explicit timestamp required")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    _require(result.tzinfo is not None, "Timezone-aware timestamp required")
    return result


def _number(value, name):
    _require(type(value) in (int, float) and math.isfinite(value), f"Finite {name} required")
    return value


def _policy(value):
    result = {**DEFAULT, **(value or {})}
    for key in ("gain_weight", "novelty_weight", "gap_weight", "cost_weight", "progress_epsilon"):
        _require(_number(result[key], key) >= 0, f"Nonnegative {key} required")
    for key, minimum in (("stall_patience", 1), ("edit_budget", 1), ("protected_novel_slots", 0)):
        _require(type(result[key]) is int and result[key] >= minimum, f"Invalid {key}")
    return result


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _boundary(row):
    _require(row.get("split_role") == "development", "Development evidence required")
    _require(row.get("official_score") is None, "Official reward is forbidden")
    _require(not any(row.get(k, False) for k in ("uses_confirmation", "confirmation_used", "test_labels_used")),
             "Confirmation/test-label reward is forbidden")
    if "context" in row:
        context = row["context"]
        _require(isinstance(context, dict) and set(context) == CONTEXT_KEYS, "Exact comparable context required")
        _require(type(context["seed"]) is int and all(isinstance(context[k], str) and context[k]
                 for k in CONTEXT_KEYS - {"seed"}), "Invalid context values")
        _require(context["metric"] == "joint_wmape_score_v1", "Unknown score contract")
        split = context["split"].lower()
        identity = ("context", _fingerprint(context))
    else:
        world = row.get("world")
        _require(isinstance(world, str) and world, "Context or legacy development world required")
        split = world.split("/")[0].lower()
        identity = ("world", world)
    _require(split.startswith("dev") and not any(x in split for x in ("confirmation", "official", "test")),
             "Only development context is allowed")
    return identity


def _observations(rows, identity, cutoff):
    by_id = {}
    for row in rows:
        _require(isinstance(row.get("id"), str) and row["id"] and row["id"] not in by_id,
                 "Unique history IDs required")
        _require(row.get("status") == "completed", "Completed history required")
        _require(_boundary(row) == identity, "Cross-context history rejected")
        _require(_time(row["created_at"]) <= _time(row["completed_at"]) <= cutoff,
                 "Future or noncausal feedback rejected")
        _number(row.get("delta"), "signed development delta")
        _require(_number(row.get("seconds"), "observed seconds") >= 0, "Negative cost")
        if row.get("gap") is not None:
            _number(row["gap"], "observed gap")
        by_id[row["id"]] = row
    for row in rows:
        _parents(row, by_id)
    return by_id


def _parents(row, by_id):
    parents = set(row.get("based_on", []))
    if row.get("parent_id"):
        parents.add(row["parent_id"])
    for parent in parents:
        _require(parent != row["id"] and parent in by_id and
                 _time(by_id[parent]["completed_at"]) <= _time(row["created_at"]),
                 "Missing or unavailable causal parent")


def _chain(ident, by_id):
    result, seen = [], set()
    while ident:
        _require(ident not in seen, "Cyclic lineage")
        seen.add(ident)
        row = by_id[ident]
        result.append(row)
        ident = row.get("parent_id")
    return result


def _progress(row, by_id):
    """Observed paired progress when available, else signed parent/baseline gain."""
    control = row.get("mechanism_control")
    if control and control != row["id"] and control in by_id:
        return row["delta"] - by_id[control]["delta"], "matched_control"
    parent = row.get("parent_id")
    if parent:
        return row["delta"] - by_id[parent]["delta"], "discovery_parent"
    return row["delta"], "baseline"


def _operations(row):
    return tuple(sorted(" ".join(operation.lower().split()) for operation in row.get("operations", [])))


def rank_proposals(proposals, history, policy=None, capacity=1):
    """Return approved subset/order and evidence-derived critic receipts.

    ``policy.as_of`` is an optional decision timestamp. Default is the latest
    proposal creation (or latest history completion for an empty menu). Feedback
    acquired after proposal creation can rank a frozen proposal only if available
    by as_of; discovery parents must always predate that proposal's creation.
    Every invocation is exactly one baseline/split/seed/metric/evidence context.
    """
    p = _policy(policy)
    _require(type(capacity) is int and capacity >= 0, "Nonnegative integer capacity required")
    _require(isinstance(proposals, list) and isinstance(history, list), "Lists required")
    all_rows = proposals + history
    if not all_rows:
        return dict(selected=[], ranking=[], protected=[], critic_receipts={}, policy=p)
    identity = _boundary(all_rows[0])
    decision_at = _time(p["as_of"]) if p.get("as_of") else max(
        [_time(x["created_at"]) for x in proposals] or [_time(x["completed_at"]) for x in history])
    by_id = _observations(history, identity, decision_at)
    _require(len({x["id"] for x in proposals}) == len(proposals), "Duplicate proposal IDs")
    receipts, priorities = {}, {}
    for proposal in proposals:
        _require(_boundary(proposal) == identity, "Cross-context proposal rejected")
        _require(proposal["id"] not in by_id, "Completed proposal cannot be resubmitted")
        _require(_time(proposal["created_at"]) <= decision_at, "Future proposal rejected")
        _parents(proposal, by_id)
        _require(proposal.get("uses_confirmation") is False, "Explicit development-only declaration required")
        _require(isinstance(proposal.get("hypothesis"), str) and proposal["hypothesis"].strip()
                 and isinstance(proposal.get("falsifier"), str) and proposal["falsifier"].strip(),
                 "Explicit hypothesis and falsifier required")
        operations = proposal.get("operations")
        _require(isinstance(operations, list) and 0 < len(operations) <= p["edit_budget"]
                 and all(isinstance(x, str) and x.strip() for x in operations), "Invalid mechanism edit budget")
        chain = _chain(proposal["parent_id"], by_id) if proposal.get("parent_id") else []
        lineage = chain[-1]["id"] if chain else proposal["id"]
        lineage_rows = [row for row in history if _chain(row["id"], by_id)[-1]["id"] == lineage]
        stall = 0
        for row in chain:
            if _progress(row, by_id)[0] > p["progress_epsilon"]:
                break
            stall += 1
        signature = _operations(proposal)
        known = {_operations(row) for row in chain if row.get("operations")}
        meaningful_edit = signature not in known and any(not TUNING_ONLY.search(op) for op in operations)
        first_child = bool(len(chain) == 1 and len(lineage_rows) == 1 and meaningful_edit
                           and chain[0]["id"] in proposal.get("based_on", []))
        protection = "first_trial" if not chain else ("first_evidence_justified_child" if first_child else None)
        approved = stall < p["stall_patience"] or first_child
        parent = chain[0] if chain else None
        expected = parent["delta"] if parent else 0.
        progress, progress_source = _progress(parent, by_id) if parent else (None, None)
        gap = parent.get("gap") if parent else None
        if gap is None and p["gap_weight"]:
            approved, reason = False, "gap_evidence_unavailable"
        else:
            reason = "approved" if approved else "lineage_stalled"
        value = p["gain_weight"] * expected + p["novelty_weight"] / (1 + len(lineage_rows))
        value -= p["gap_weight"] * max(0., gap or 0.) + p["cost_weight"] * (parent["seconds"] if parent else 0.)
        priorities[proposal["id"]] = (-value, _time(proposal["created_at"]), proposal["id"])
        receipts[proposal["id"]] = dict(approved=approved, reason=reason, lineage_id=lineage,
            derived_stall=stall, parent_progress=progress, progress_source=progress_source,
            protection_reason=protection if approved else None, lineage_observations=len(lineage_rows),
            meaningful_edit=meaningful_edit, proposal_sha256=_fingerprint(proposal), policy_sha256=_fingerprint(p),
            evidence_limit="Mechanism prose requires source review; declared novelty/failure counts are ignored")
    ranking = sorted((ident for ident, receipt in receipts.items() if receipt["approved"]), key=priorities.get)
    # A low-scoring lineage is not excluded from its first measured repair by a
    # different lineage's favorable average. Age/ID make reservation reproducible.
    protected_menu = sorted((x for x in proposals if receipts[x["id"]]["protection_reason"]),
                            key=lambda x: (receipts[x["id"]]["lineage_observations"], _time(x["created_at"]), x["id"]))
    protected, seen = [], set()
    for proposal in protected_menu:
        lineage = receipts[proposal["id"]]["lineage_id"]
        if lineage not in seen and len(protected) < min(capacity, p["protected_novel_slots"]):
            protected.append(proposal["id"])
            seen.add(lineage)
    selected = protected + [ident for ident in ranking if ident not in protected][:capacity - len(protected)]
    return dict(selected=selected, ranking=ranking, protected=protected, critic_receipts=receipts,
                decision_at=decision_at.isoformat(), policy=p)


def ordered_job_closure(jobs, primary_job_ids, reference_job_ids=()):
    """Dependency-first DFS, preserving selected primary order and deduplicating.

    IDs must be unique across this mapping; namespace batch IDs before combining
    batches. References are visited in the caller's order. No global sorting.
    """
    result, visited, active = [], set(), set()
    def visit(ident):
        _require(ident in jobs, f"Missing job dependency: {ident}")
        if ident in visited:
            return
        _require(ident not in active, "Cyclic job dependency")
        active.add(ident)
        job = jobs[ident]
        dependencies = job.get("required_job_ids", [])
        _require(isinstance(dependencies, list) and len(set(dependencies)) == len(dependencies), "Invalid job dependencies")
        for dependency in dependencies:
            visit(dependency)
        control = job.get("mechanism_control")
        if control and control != ident:
            visit(control)
        active.remove(ident)
        visited.add(ident)
        result.append(ident)
    for ident in list(reference_job_ids) + list(primary_job_ids):
        visit(ident)
    return result


def replay(nodes, policy=None, budget=120., *, jobs=None, initial_history=None, outcomes=None):
    """Serial fixed-menu replay using the exact live rank_proposals function.

    Nodes are proposals with completed delta/gap/seconds/timestamps, or original
    proposals plus a separate ``outcomes`` list keyed by actual job IDs. The
    latter preserves multi-primary bundles without inventing scalar rewards.
    ``jobs`` is required for candidate_job_ids and includes control/reference
    durations. Cost is the sum of unique observed job elapsed seconds, excluding
    historical idle time; it is not process CPU time or concurrent wall time.
    Private durations/outcomes are never exposed to selection. All
    bundle jobs must finish before releasing any candidate research feedback.
    Actual creation/completion dates gate retrospective availability; this is
    not a counterfactual generator of proposals or a concurrency speed estimate.
    """
    p = _policy(policy)
    _require(_number(budget, "budget") > 0, "Positive budget required")
    _require(nodes, "Nonempty replay menu required")
    history = list(initial_history or [])
    identity = _boundary(nodes[0])
    recorded = list(nodes if outcomes is None else outcomes)
    final_time = max(_time(x["completed_at"]) for x in recorded + history)
    realized = _observations(recorded + history, identity, final_time)
    # Replay only proposals with recorded mechanism rationale. No invented
    # hypothesis/operations are imputed to old incomplete history snapshots.
    menu = {row["id"]: {key: row[key] for key in PUBLIC_KEYS if key in row} for row in nodes}
    _require(len(menu) == len(nodes), "Duplicate replay proposal IDs")
    for node in nodes:
        _require(_boundary(node) == identity, "Cross-context replay proposal")
        _parents(node, realized)
        _require(all(ident in realized for ident in node.get("candidate_job_ids", [node["id"]])),
                 "Missing primary outcome evidence")
    clock = min(_time(row["created_at"]) for row in nodes)
    _require(all(_time(row["completed_at"]) <= clock for row in history), "Initial history is not yet accessible")
    jobs = dict(jobs) if jobs is not None else None
    if jobs is None:
        _require(not any(row.get("candidate_job_ids") for row in nodes), "Bundle jobs/cost evidence required")
        jobs = {row["id"]: {"seconds": row["seconds"]} for row in nodes}
    references = [ident for ident, job in jobs.items() if job.get("kind") == "reference"]
    signed_best = max((row["delta"] for row in history), default=None)
    spent, area, best = 0., 0., max(0., signed_best or 0.)
    trace, decisions, completed_jobs = [], [], set()
    for row in history:
        # Only exact recorded bundle membership establishes paid dependencies;
        # family names or matching model descriptions are never enough.
        if row.get("candidate_job_ids"):
            completed_jobs.update(ordered_job_closure(jobs, row["candidate_job_ids"], references))
    while menu and spent < budget:
        observed_ids = {row["id"] for row in history}
        accessible = [row for row in menu.values() if (set(row.get("based_on", [])) |
                      ({row["parent_id"]} if row.get("parent_id") else set())) <= observed_ids]
        available = [row for row in accessible if _time(row["created_at"]) <= clock]
        if not available:
            future = [_time(row["created_at"]) for row in accessible if _time(row["created_at"]) > clock]
            if not future:
                break
            clock = min(future)
            continue
        decision = rank_proposals(available, history, {**p, "as_of": clock.isoformat()}, 1)
        decisions.append(decision)
        if not decision["selected"]:
            for row in available:
                del menu[row["id"]]
            continue
        ident = decision["selected"][0]
        node = menu[ident]
        primaries = node.get("candidate_job_ids", [ident])
        closure = ordered_job_closure(jobs, primaries, references)
        required = [job for job in closure if job not in completed_jobs]
        entry = dict(id=ident, selection_at=clock.isoformat(), job_ids=required,
                     status="budget_exhausted", released_delta=None, released_outcomes={})
        finished = True
        for job_id in required:
            seconds = _number(jobs[job_id].get("seconds"), "observed job seconds")
            _require(seconds >= 0, "Negative job cost")
            duration = min(seconds, budget - spent)
            area += best * duration
            spent += duration
            clock += timedelta(seconds=duration)
            if duration < seconds:
                finished = False
                break
            completed_jobs.add(job_id)
        if not finished:
            entry["spent"] = spent
            trace.append(entry)
            break
        released = [realized[job] for job in closure if job in realized and job not in observed_ids]
        clock = max([clock] + [_time(row["completed_at"]) for row in released])
        history.extend(released)
        del menu[ident]
        known = {row["id"]: row for row in history}
        gains = {job: realized[job]["delta"] for job in primaries}
        progress = {job: _progress(realized[job], known) for job in primaries}
        best = max([best] + list(gains.values()))
        signed_best = max(list(gains.values()) + ([] if signed_best is None else [signed_best]))
        entry.update(status="completed", released_delta=next(iter(gains.values())) if len(gains) == 1 else None,
                     released_outcomes=gains, released_history_ids=[row["id"] for row in released], spent=spent,
                     research_progress=next(iter(progress.values()))[0] if len(progress) == 1 else None,
                     progress_source=next(iter(progress.values()))[1] if len(progress) == 1 else None,
                     research_progress_by_job={job: dict(delta=value[0], source=value[1]) for job, value in progress.items()},
                     feedback_at=clock.isoformat())
        trace.append(entry)
    area += best * (budget - spent)
    return dict(trace=trace, decisions=decisions, gain_auc=area / budget, retained_gain=best,
                signed_best=signed_best, seconds=spent, completed=sum(row["status"] == "completed" for row in trace),
                completed_job_ids=[job for job in jobs if job in completed_jobs],
                families=len({realized[job]["family"] for row in trace for job in row["released_outcomes"]}),
                budget_basis="sum of unique observed job elapsed seconds; historical idle and concurrency excluded",
                limitation="Fixed realized menu; research progress is diagnostic, not retained-best policy utility")


def compare_policies(nodes, policies, budgets=(60., 120.), *, jobs=None):
    """Choose only on retained-best dev0/dev1 utility; dev2 is audit-only."""
    _require(isinstance(policies, list) and policies, "Nonempty explicit policy candidates required")
    groups = defaultdict(list)
    for node in nodes:
        groups[_boundary(node)].append(node)
    reports = []
    for policy in policies:
        selection, audit, worlds = [], [], {}
        for identity, rows in groups.items():
            split = rows[0].get("context", {}).get("split") or rows[0]["world"].split("/")[0]
            _require(split in ("dev0", "dev1", "dev2"), "Policy selection/audit split must be explicit dev0/dev1/dev2")
            results = [replay(rows, policy, budget, jobs=jobs) for budget in budgets]
            worlds["/".join(identity)] = results
            (audit if split == "dev2" else selection).extend(results)
        mean = lambda rows: sum(row["gain_auc"] for row in rows) / len(rows) if rows else None
        reports.append(dict(policy=_policy(policy), worlds=worlds,
                            selection_gain_auc=mean(selection), audit_gain_auc=mean(audit)))
    base, chosen = reports[0], reports[0]
    for report in reports[1:]:
        if report["selection_gain_auc"] is not None and chosen["selection_gain_auc"] is not None and \
                report["selection_gain_auc"] > chosen["selection_gain_auc"] + 1e-12:
            chosen = report
    return dict(chosen=chosen["policy"], comparisons=reports, utility_improved=chosen is not base,
                caveat="Retrospective fixed menus; tied retained utility is not evidence of an effective new policy")
