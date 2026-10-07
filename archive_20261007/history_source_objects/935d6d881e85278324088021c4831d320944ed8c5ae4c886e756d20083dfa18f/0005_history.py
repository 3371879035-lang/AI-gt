"""Small cumulative evidence adapter over frozen v1 guards and the v2 dispatcher.

Recorded R12--R19B and subsequent v5/v6/v7 requests are imported. Numeric evidence stays in one
exact context; the separate semantic index contains no numeric search rewards.
This module neither invents experiments nor trains models during import.
"""
from __future__ import annotations

import copy
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REQUEST_DIRS = ("agent_dream_20260927", "agent_dream_20260927_v2",
                "agent_dream_20260927_v3", "agent_dream_20260927_v4", "agent_dream_20260927_v5", "agent_dream_20260927_v6", "agent_dream_20260927_v7")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


v1 = _load("_v7_history_guards", HERE.parent / "agent_dream_20260927/dispatcher.py")
v2 = _load("_v7_history_dispatcher", HERE.parent / "agent_dream_20260927_v2/dispatcher.py")
fingerprint = v1.fingerprint


def _boundary(row):
    v1.require(row.get("official_score") is None, "official reward is forbidden")
    v1.require(not any(row.get(k, False) for k in
        ("uses_confirmation", "confirmation_used", "test_labels_used")),
        "Confirmation/test-label evidence is forbidden")


def _relative(inputs, path):
    return inputs.path(path).relative_to(inputs.root).as_posix()


def _identity(result_path):
    path = Path(result_path)
    return (path.parents[2] / "BATCH.json").as_posix() + "::" + path.parent.name


def build_history(repo, context, cutoff):
    """Return (same-context rows, hash-bound receipt with semantic experiences).

    Parent aliases are resolved only in the original request that declared the
    job. Same-named jobs from other directories are never inferred as parents.
    Incomplete/missing results are reported, failed executions are semantic
    evidence only, and completed results must pass unmodified v1 source guards.
    A cutoff earlier than supplied evidence is rejected, never silently leaked.
    """
    inputs = v1.Inputs(repo)
    v1.validate_context(context)
    boundary = v1.timestamp(cutoff)
    requests, batches, aliases, historical, owners = [], {}, {}, defaultdict(list), defaultdict(list)
    request_paths = sorted(path for name in REQUEST_DIRS
                           for path in (inputs.root / "work" / name).glob("R*_REQUEST*.json"))
    v1.require(request_paths, "No recorded R12-R19B requests found")
    for path in request_paths:
        key = _relative(inputs, path)
        request = inputs.json(path)
        _boundary(request)
        ctx = request["context"]
        v1.validate_context(ctx)
        request_cutoff = v1.timestamp(request["cutoff"])
        v1.require(request_cutoff <= boundary, "future request relative to history cutoff")
        for row in request["history"]:
            _boundary(row)
        for proposal in request["proposals"]:
            _boundary(proposal)
            v1.require(proposal["context"] == ctx and proposal["split_role"] == "development",
                       "Cross-context proposal rejected")
            v1.require(v1.timestamp(proposal["created_at"]) <= request_cutoff,
                       "future proposal relative to original cutoff")
        # Preserve every old source, context, time, metric and parent check.
        v1.validate_history(inputs, request["history"], ctx, request_cutoff, request["proposals"])
        amap = {}
        for row in request["history"]:
            rp = _relative(inputs, row["result_path"])
            v1.require(row["id"] not in amap, "Duplicate request history alias")
            amap[row["id"]] = rp
            historical[rp].append((key, row))
        aliases[key] = amap
        requests.append((key, request))
        for proposal in request["proposals"]:
            bp = _relative(inputs, proposal["batch_path"])
            batch = inputs.json(bp)
            v1.protocol(inputs, inputs.path(bp).parent, ctx)
            inputs.verify_hashes(batch["source_hashes"])
            v1.require(batch["evidence_group"] == ctx["evidence_group"], "Batch context mismatch")
            entry = batches.setdefault(bp, dict(batch=batch, requests=[]))
            if key not in entry["requests"]:
                entry["requests"].append(key)
            job_ids = {job["id"] for job in batch["jobs"]}
            v1.require(set(proposal["candidate_job_ids"]) <= job_ids, "Unknown proposal primary")
            for ident in proposal["candidate_job_ids"]:
                rp = (Path(bp).parent / "jobs" / ident / "result.json").as_posix()
                owners[rp].append((key, proposal))

    request_map = dict(requests)
    records, absent, deferred = {}, [], []
    for bp, entry in batches.items():
        feedback_path = inputs.root / Path(bp).parent / "FEEDBACK.json"
        feedback = inputs.json(feedback_path) if feedback_path.is_file() else {}
        deferred_ids = set(feedback.get("deferred_job_ids", []))
        for job in entry["batch"]["jobs"]:
            if job.get("kind") == "reference":
                continue
            rp = (Path(bp).parent / "jobs" / job["id"] / "result.json").as_posix()
            if not (inputs.root / rp).is_file():
                (deferred if job["id"] in deferred_ids else absent).append(rp)
                continue
            v1.require(job["id"] not in deferred_ids, "Deferred job unexpectedly has a result")
            result = inputs.json(rp)
            _boundary(result)
            v1.require(result["id"] == job["id"] and result["proposal"] == job,
                       "Result does not equal its frozen batch job")
            v1.require(v1.timestamp(job["frozen_at"]) <= v1.timestamp(result["completed_at"]) <= boundary,
                       "future/noncausal result relative to history cutoff")
            ctx = {**request_map[entry["requests"][0]]["context"], "seed": job["seed"]}
            records[rp] = dict(result=result, job=job, context=ctx, batch=bp,
                               request_keys=entry["requests"])
    v1.require(set(historical) <= set(records), "Historical source is outside recorded request batches")

    def resolve(record, raw, *, parent):
        if not raw:
            return None
        # A parent comes from explicit request history. A same-batch control
        # comes from that exact batch; neither resolution scans similar names.
        matches = set()
        for req_key in record["request_keys"]:
            if request_map[req_key]["context"] != record["context"]:
                continue
            if raw in aliases[req_key]:
                matches.add(aliases[req_key][raw])
        if not parent:
            local = (Path(record["batch"]).parent / "jobs" / raw / "result.json").as_posix()
            if local in records:
                return _identity(local)
        v1.require(len(matches) == 1, f"Missing/ambiguous recorded {'parent' if parent else 'control'} alias: {raw}")
        target = matches.pop()
        v1.require(target in records, "Recorded parent/control result missing")
        v1.require(records[target]["context"] == record["context"], "Cross-context parent/control rejected")
        return _identity(target)

    rows, semantics = [], []
    for rp, record in records.items():
        job, result, ctx = record["job"], record["result"], record["context"]
        metadata = owners.get(rp, [])
        owner = metadata[0][1] if metadata else None
        if metadata:
            v1.require(all(p == owner for _, p in metadata), "Conflicting primary proposal provenance")
        old = historical.get(rp, [])
        family = owner["family"] if owner else old[0][1]["family"] if old else job.get("recipe", {}).get("family", "recorded_control")
        component = owner["component"] if owner else old[0][1]["component"] if old else job["id"]
        raw_parent = job.get("parent_id")
        if owner and owner.get("parent_id"):
            v1.require(raw_parent in (None, owner["parent_id"]), "Frozen job/proposal parents conflict")
            raw_parent = owner["parent_id"]
        parent = resolve(record, raw_parent, parent=True)
        control = resolve(record, job.get("mechanism_control"), parent=False)
        ident = _identity(rp)
        common = dict(id=ident, context=ctx, family=family, component=component, parent_id=parent,
                      status=result["status"], result_path=rp, result_sha256=inputs.hashes[rp],
                      source_request_paths=sorted(set(record["request_keys"]) | {key for key, _ in old}))
        semantic = {**common, "created_at": job["frozen_at"], "completed_at": result["completed_at"],
                    "operations": copy.deepcopy(owner.get("operations", [])) if owner else [],
                    "hypothesis": owner.get("hypothesis") if owner else job.get("hypothesis"),
                    "falsifier": owner.get("falsifier") if owner else None,
                    "rationale_source": "original request" if owner else "recorded control; no invented rationale"}
        if result["status"] == "failed":
            semantic.update(outcome="execution_failed", error=result.get("error"),
                            limitation="Execution failure is not a model score or a scientific negative result")
        else:
            v1.require(result["status"] == "completed", "Unfinished result cannot enter history")
            feedback = inputs.json(Path(record["batch"]).parent / "FEEDBACK.json")
            matches = [r for r in feedback["rows"] if r["id"] == job["id"]]
            v1.require(len(matches) == 1, "Missing/duplicate completed feedback")
            _boundary(matches[0])
            delta = matches[0]["signed_delta_score"]
            diag = result["active_target_diagnostics"]
            row = {**common, "split_role": "development", "mechanism_control": control,
                   "created_at": job["frozen_at"], "completed_at": result["completed_at"],
                   "delta": delta, "gap": 50 * (diag["evaluation_wmape"] - diag["training_wmape"]),
                   "seconds": result["seconds"], "official_score": None}
            if owner:
                row["operations"] = copy.deepcopy(owner["operations"])
            rows.append(row)
            semantic.update(outcome="gain_over_reference" if delta > 0 else "no_gain_over_reference",
                            limitation="Categorical experience only; cross-context scores never enter ranking")
        semantics.append(semantic)
    grouped = defaultdict(list)
    for row in rows:
        grouped[fingerprint(row["context"])].append(row)
    for group in grouped.values():
        v1.validate_history(inputs, group, group[0]["context"], boundary, [])
    selected = sorted((row for row in rows if row["context"] == context),
                      key=lambda row: (row["created_at"], row["id"]))
    if Path(__file__).is_relative_to(inputs.root):
        inputs.read(Path(__file__))
    inputs.unchanged()
    receipt = dict(schema_version=1, context=copy.deepcopy(context), cutoff=cutoff,
        coverage="Recorded R12-R19B and subsequent v5/v6/v7 REQUEST batches only; older research is not claimed as structured history",
        numeric_contexts=len(grouped), history_count=len(selected), history_sha256=fingerprint(selected),
        imported_completed_results=len(rows), semantic_experiences=sorted(semantics, key=lambda r: r["id"]),
        missing_results=absent, deferred_results=deferred, request_paths=[key for key, _ in requests], input_sha256=dict(sorted(inputs.hashes.items())),
        limitation="Semantic annotations remain agent-reviewed; names and operation strings do not establish mechanistic novelty")
    return selected, receipt



def execute_group(repo, requests, output, *, execute=True, executor=None):
    """Check cumulative-ledger/adoption bindings around the existing dispatcher."""
    inputs = v1.Inputs(repo)
    request_paths = list(requests)
    v1.require(request_paths, "At least one bound request required")
    bindings = []
    replay = _load('_v7_adoption', HERE/'replay.py')
    generation_names=set()
    for path in request_paths:
        request = inputs.json(path)
        ledger = inputs.json(request["ledger_path"], request["ledger_sha256"])
        adopted = inputs.json(request["adoption_path"], request["adoption_sha256"])
        inputs.verify_hashes(ledger["input_sha256"])
        v1.require(ledger["context"] == request["context"], "Ledger context differs from request")
        v1.require(v1.timestamp(ledger["cutoff"]) <= v1.timestamp(request["cutoff"]), "future ledger cutoff")
        v1.require(ledger["history_sha256"] == fingerprint(request["history"]), "Cumulative history differs from bound ledger")
        chosen=replay.verify_adoption(Path(repo),adopted)
        v1.require(request['policy']==chosen,'Request differs from adopted trial policy')
        v1.require(request['proposal_budget']<=adopted['trial_budget']['max_selected_proposals_per_context_per_batch'],'Trial proposal budget exceeded')
        cycle_guard=_load('_v7_cycle_guard',HERE/'cycle.py')
        cycle_path=inputs.path(request['cycle_proposal_path'])
        cycle_guard.validate(cycle_path.parent)
        cycle=inputs.json(cycle_path,request['cycle_proposal_sha256'])
        contract=inputs.json(cycle_path.parent/'CYCLE.json',cycle['cycle_sha256'])
        v1.require(1<=contract['max_batches']<=2,'Invalid live batch budget')
        generations=sorted(cycle_path.parent.glob('PROPOSAL_*.json'))
        v1.require(cycle_path in generations and len(generations)<=contract['max_batches'],'Unbound cycle generation')
        for proposal in request['proposals']:
            run=str(inputs.path(proposal['batch_path']).parent.resolve())
            v1.require(run in cycle['decision']['run_dirs'],'Candidate batch outside declared generation')
        generation_names.add(cycle['name'])
        bindings.append(dict(request_path=_relative(inputs, path), ledger_path=request["ledger_path"],
                             ledger_sha256=request["ledger_sha256"], adoption_path=request["adoption_path"],
                             adoption_sha256=request["adoption_sha256"], policy_sha256=adopted["policy_sha256"]))
    v1.require(len(generation_names)==1,'Mixing research generations forbidden')
    inputs.unchanged()
    result = v2.execute_group(repo, request_paths, [], output, execute=execute, executor=executor)
    inputs.unchanged()
    binding = dict(schema_version=1, bindings=bindings, input_sha256=dict(sorted(inputs.hashes.items())),
                   inputs_unchanged_after_dispatch=True, execute=execute)
    if execute:
        out = inputs.path(output, exists=False)
        if out.is_dir():
            (out / "V7_BINDING.json").write_text(json.dumps(binding, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {**result, "v7_binding": binding}
