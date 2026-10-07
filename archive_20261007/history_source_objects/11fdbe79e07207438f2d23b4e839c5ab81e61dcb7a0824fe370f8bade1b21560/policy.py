"""Bounded development-only feedback policy; inspired subset, not full Dream-RSI.

Pure audit/propose/update accept caller-authenticated records. CLI authenticates
latest v7 evidence. No training, network, official ranking, or RL is performed.
"""
from __future__ import annotations
import argparse
import ast
import copy
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
import sys

HERE = Path(__file__).resolve().parent
CONTEXT_KEYS = {'baseline', 'split', 'seed', 'metric', 'evidence_group'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _time(value):
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    _require(result.tzinfo is not None, 'Timezone-aware timestamps required')
    return result


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _boundary(row):
    _require(row.get('official_score') is None, 'Official score forbidden')
    _require(not any(row.get(k) for k in ('uses_confirmation', 'confirmation_used', 'test_labels_used')),
             'Confirmation/test labels forbidden')
    _require(row.get('split_role', 'development') == 'development', 'Development only')
    ctx = row.get('context', {})
    _require(set(ctx) == CONTEXT_KEYS, 'Exact context required')
    _require(type(ctx['seed']) is int and all(isinstance(ctx[k], str) and ctx[k] for k in CONTEXT_KEYS - {'seed'}), 'Invalid context')
    _require(ctx['metric'] == 'joint_wmape_score_v1', 'Unknown metric')
    split = ctx['split'].lower()
    _require(split.startswith('dev') and not any(k in split for k in ('confirmation', 'official', 'test')), 'Development context only')
    return fingerprint(ctx)


def _validate(records):
    by_id = {}
    for row in records:
        _boundary(row)
        _require(isinstance(row.get('id'), str) and row['id'] not in by_id, 'Unique record IDs required')
        if row.get('status') == 'completed':
            _require(_number(row.get('delta')) and _number(row.get('seconds')) and row['seconds'] >= 0, 'Finite observed reward/cost required')
            _require(_time(row['created_at']) <= _time(row['completed_at']), 'Noncausal record')
        by_id[row['id']] = row
    for row in records:
        for key in ('parent_id', 'mechanism_control'):
            ident = row.get(key)
            if not ident or ident == row['id']:
                _require(not ident or key == 'mechanism_control', 'Self parent forbidden')
                continue
            _require(ident in by_id and by_id[ident].get('status') == 'completed', 'Missing completed parent/control')
            _require(row['context'] == by_id[ident]['context'], 'Cross-context parent/control')
            if key == 'parent_id':
                _require(_time(by_id[ident]['completed_at']) <= _time(row['created_at']), 'Unavailable causal parent')
    return by_id


def _comparison(row, by_id):
    if row.get('status') != 'completed':
        return dict(status='unknown', delta=None, comparison_id=None)
    parent = row.get('mechanism_control') or row.get('parent_id')
    if parent == row['id']:
        parent = row.get('parent_id')
    if not parent:
        return dict(status='reference_only', delta=row['delta'], comparison_id=None)
    other = by_id[parent]
    return dict(status='matched_control' if row.get('mechanism_control') == parent else 'exact_context_parent',
                delta=row['delta'] - other['delta'], comparison_id=parent)


def _variability(records, by_id):
    groups = defaultdict(dict)
    families = {r['family'] for r in records}
    for row in records:
        match = _comparison(row, by_id)
        if not row.get('repeat_group') or match['status'] not in ('matched_control', 'exact_context_parent'):
            continue
        ctx = {k: v for k, v in row['context'].items() if k != 'seed'}
        key = (row['family'], row['repeat_group'], fingerprint(ctx))
        seed = row['context']['seed']
        _require(seed not in groups[key], 'Duplicate seed in repeat group')
        groups[key][seed] = match['delta']
    results = {}
    for family in sorted(families):
        entries = []
        for (fam, identity, ctx), values in groups.items():
            if fam == family:
                sufficient = len(values) >= 3
                entries.append(dict(repeat_group=identity, context_without_seed=ctx,
                    matched_seed_count=len(values), standard_deviation=statistics.stdev(values.values()) if sufficient else None,
                    mean=statistics.mean(values.values()) if sufficient else None,
                    status='empirical_matched_seed_spread' if sufficient else 'unknown'))
        # Never pool implementations or development splits to manufacture repeats.
        chosen = max(entries, key=lambda r: r['matched_seed_count']) if entries else dict(
            status='unknown', matched_seed_count=0, standard_deviation=None, mean=None)
        results[family] = {**chosen, 'groups': entries,
            'limitation': 'Descriptive sample spread, not a significance test; fewer than 3 matched seeds is unknown'}
    return results


def audit(records, sources=None):
    """Validate records and report exact comparisons, without official ranking."""
    by_id = _validate(records)
    return dict(completed_count=sum(r.get('status') == 'completed' for r in records),
        unknown_outcomes=[dict(id=r['id'], status=r.get('status', 'unknown'), delta=None) for r in records if r.get('status') != 'completed'],
        comparisons={r['id']: _comparison(r, by_id) for r in records},
        seed_variability=_variability(records, by_id),
        source_critics={ident: source_novelty(**source) for ident, source in (sources or {}).items()},
        official_ranking=False)


def source_novelty(before, after, entrypoints=None):
    """Conservative reachable AST operation comparison, not semantic proof.

    Ignores docstrings and literal tuning. Added unreachable helpers do not count.
    Explicit entrypoints are preferable for real model source.
    """
    try:
        trees = [ast.parse(before), ast.parse(after)]
    except SyntaxError as exc:
        return dict(status='unknown', structural_change=False, reason=f'syntax_error: {exc.msg}')
    functions = [{n.name: n for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))} for t in trees]
    roots = list(entrypoints) if entrypoints is not None else sorted(set(functions[0]) & set(functions[1]))
    if not roots or any(name not in functions[1] for name in roots):
        return dict(status='unknown', structural_change=False, reason='No verifiable implementation entrypoint')

    def signatures(table):
        seen, result, pending = set(), {}, list(roots)
        while pending:
            name = pending.pop()
            if name in seen or name not in table:
                continue
            seen.add(name)
            function = table[name]
            operations = []
            def walk(node):
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    return
                if isinstance(node, (ast.Load, ast.Store, ast.arg, ast.Constant)):
                    return
                if isinstance(node, ast.Name):
                    return
                if isinstance(node, ast.Call):
                    callee = ast.unparse(node.func)
                    operations.append('call:' + callee)
                    if isinstance(node.func, ast.Name) and node.func.id in table:
                        pending.append(node.func.id)
                elif isinstance(node, ast.Attribute):
                    operations.append('attribute:' + node.attr)
                else:
                    operations.append(type(node).__name__)
                for child in ast.iter_child_nodes(node):
                    walk(child)
            for item in function.body:
                walk(item)
            result[name] = operations
        return result
    left, right = map(signatures, functions)
    changed = sorted(k for k in set(left) | set(right) if left.get(k) != right.get(k))
    return dict(status='operational_ast_change' if changed else 'no_operational_ast_change',
        structural_change=bool(changed), changed_functions=changed,
        before_sha256=hashlib.sha256(before.encode()).hexdigest(), after_sha256=hashlib.sha256(after.encode()).hexdigest(),
        operations_before=left, operations_after=right,
        limitation='AST operation difference is source evidence only; no claim of semantic novelty or predictive benefit')


def _state(value=None):
    result = dict(version=0, protected_slots=1, stall_patience=2, families={}, processed_ids=[], updates=[])
    result.update(copy.deepcopy(value or {}))
    _require(result['stall_patience'] in (2, 3), 'Pivot patience must be 2 or 3')
    _require(type(result['protected_slots']) is int and 1 <= result['protected_slots'] <= 3, 'Protected slots must be 1..3')
    return result


def _family_key(row):
    return _boundary(row) + '::' + row['family']


def update(state, records, feedback):
    """Mutate policy from newly observed feedback, idempotently; return new state.

    Unknown executions are counted as uninformative research rounds, never as
    negative scores. Any positive exact comparison interrupts a no-gain streak;
    its repeatability remains unknown until sufficient matched seeds exist.
    """
    result = _state(state)
    combined = {r['id']: r for r in records}
    for row in feedback:
        if row['id'] in combined:
            _require(combined[row['id']] == row, 'Conflicting feedback identity')
        combined[row['id']] = row
    by_id = _validate(list(combined.values()))
    fresh = [r for r in feedback if r['id'] not in result['processed_ids']]
    if not fresh:
        return result
    grouped = defaultdict(list)
    for row in fresh:
        round_id = row.get('round_number')
        _require(type(round_id) is int, 'Explicit feedback round_number required')
        grouped[(_family_key(row), round_id)].append(row)
    for (key, round_id), rows in sorted(grouped.items(), key=lambda item: item[0][1]):
        family = result['families'].setdefault(key, dict(stall_rounds=0, pivot=False, rounds={}))
        round_key = str(round_id)
        comparisons = [_comparison(r, by_id) for r in rows]
        positive = any(c['status'] in ('matched_control', 'exact_context_parent') and c['delta'] > 0 for c in comparisons)
        old = family['rounds'].get(round_key, {})
        family['rounds'][round_key] = dict(observed_positive=positive or old.get('observed_positive', False),
            feedback_ids=sorted(set(old.get('feedback_ids', [])) | {r['id'] for r in rows}))
        streak = 0
        for _, evidence in sorted(family['rounds'].items(), key=lambda item: int(item[0]), reverse=True):
            if evidence['observed_positive']:
                break
            streak += 1
        family.update(stall_rounds=streak, pivot=streak >= result['stall_patience'])
    result['processed_ids'] = sorted(set(result['processed_ids']) | {r['id'] for r in fresh})
    pivot = any(v['pivot'] for v in result['families'].values())
    result['protected_slots'] = 2 if pivot else 1
    result['version'] += 1
    result['updates'].append(dict(version=result['version'], feedback_ids=[r['id'] for r in fresh],
        exploration_mode='pivot' if pivot else 'balanced', protected_slots=result['protected_slots']))
    return result


def propose(records, proposals, sources=None, state=None, capacity=1):
    """Select finite caller-generated structural proposals in one exact context.

    Unknown source novelty may receive protected exploration, labeled unknown.
    A stalled family's root-level source change may pivot; a continuation of a
    stalled branch must supply an actual operational AST change to be admitted.
    """
    p = _state(state)
    _require(type(capacity) is int and capacity >= 0, 'Nonnegative capacity required')
    by_id = _validate(records)
    _require(len({r['id'] for r in proposals}) == len(proposals), 'Duplicate proposal IDs')
    if not proposals:
        return dict(selected=[], protected=[], receipts={}, policy=p, policy_sha256=fingerprint(p))
    context = proposals[0]['context']
    decision = max(_time(r['created_at']) for r in proposals)
    _require(all(r['context'] == context for r in records + proposals), 'One exact context per selection')
    _require(all(r.get('status') != 'completed' or _time(r['completed_at']) <= decision for r in records), 'Future feedback rejected')
    receipts, priorities, protected = {}, {}, []
    for row in proposals:
        _boundary(row)
        _require(row['id'] not in by_id, 'Completed/recorded proposal cannot be resubmitted')
        parent = row.get('parent_id')
        if parent:
            _require(parent in by_id and by_id[parent].get('status') == 'completed', 'Missing parent')
            _require(_time(by_id[parent]['completed_at']) <= _time(row['created_at']), 'Unavailable causal parent')
        critic = source_novelty(**sources[row['id']]) if sources and row['id'] in sources else dict(status='unknown', structural_change=False)
        family = p['families'].get(_family_key(row), {})
        pivot = family.get('pivot', False)
        approved = not (pivot and parent and not critic['structural_change'])
        exploratory = not parent or critic['structural_change']
        receipt = dict(approved=approved, reason='approved' if approved else 'pivot_after_uninformative_rounds',
            novelty=critic, exploratory=exploratory, parent_id=parent, repeatability='unknown')
        receipts[row['id']] = receipt
        expected = by_id[parent]['delta'] if parent else 0.
        priorities[row['id']] = (-expected, row['created_at'], row['id'])
    seen = set()
    for row in sorted(proposals, key=lambda r: (r['created_at'], r['id'])):
        receipt = receipts[row['id']]
        if receipt['approved'] and receipt['exploratory'] and row['family'] not in seen and len(protected) < min(capacity, p['protected_slots']):
            protected.append(row['id'])
            seen.add(row['family'])
    ranking = sorted((ident for ident, r in receipts.items() if r['approved']), key=priorities.get)
    selected = protected + [i for i in ranking if i not in protected][:max(0, capacity-len(protected))]
    return dict(selected=selected, protected=protected, receipts=receipts, policy=p, policy_sha256=fingerprint(p),
        evidence_limit='Development observations allocate exploration; no official ranking or unseen structure validation')


def _closure(jobs, primary):
    result, active = [], set()
    def visit(ident):
        _require(ident in jobs and ident not in active, 'Missing/cyclic replay dependency')
        if ident in result:
            return
        active.add(ident)
        for dep in jobs[ident].get('required_job_ids', []):
            visit(dep)
        control = jobs[ident].get('mechanism_control')
        if control and control != ident:
            visit(control)
        active.remove(ident)
        result.append(ident)
    for ident in primary:
        visit(ident)
    return result


def menu_cost(proposals, jobs):
    """Unique observed dependency cost of this menu, excluding old batches."""
    used = set()
    for row in proposals:
        used.update(_closure(jobs, row.get('candidate_job_ids', [row['id']])))
    return sum(jobs[i]['seconds'] for i in used if _number(jobs[i].get('seconds')))


def replay(proposals, outcomes, budgets=(1., 2.), capacities=(1, 2, 3), *, jobs=None, initial_history=None, sources=None, initial_state=None):
    """Bounded fixed-menu replay; hidden outcomes never reach proposal ranking.

    Capacity is a decision reservation, not concurrent speed. Sum unique elapsed
    job costs, release only complete bundles, update from released observations.
    """
    initial = list(initial_history or [])
    realized = _validate(initial + outcomes)
    jobs = jobs or {r['id']: dict(seconds=r.get('seconds')) for r in outcomes}
    unknown, eligible = [], []
    for row in proposals:
        _boundary(row)
        closure = _closure(jobs, row.get('candidate_job_ids', [row['id']]))
        if any(i not in realized or realized[i].get('status') != 'completed' for i in row.get('candidate_job_ids', [row['id']])) or any(not _number(jobs[i].get('seconds')) or jobs[i]['seconds'] < 0 for i in closure):
            unknown.append(row['id'])
        else:
            eligible.append(row)
    results = []
    for capacity in capacities:
        _require(type(capacity) is int and capacity >= 1, 'Positive replay capacity required')
        for budget in budgets:
            _require(_number(budget) and budget > 0, 'Positive replay budget required')
            history, p, paid, remaining = list(initial), _state(initial_state), set(), list(eligible)
            spent, completed, decisions, released_ids, selected_ids = 0., 0, [], [], []
            blocked_bundle_cost = None
            clock = min((_time(r['created_at']) for r in remaining), default=datetime.now(timezone.utc))
            _require(all(_time(r['completed_at']) <= clock for r in initial), 'Initial feedback unavailable')
            while remaining and spent < budget:
                known = {r['id'] for r in history}
                accessible = [r for r in remaining if not r.get('parent_id') or r['parent_id'] in known]
                if not accessible:
                    break
                available = [r for r in accessible if _time(r['created_at']) <= clock]
                if not available:
                    clock = min(_time(r['created_at']) for r in accessible)
                    continue
                # Proposal timestamps remain frozen, but actual earlier completions can
                # be visible at a later decision. Explicit decision wrapper preserves that.
                current = copy.deepcopy(available)
                for row in current:
                    row['created_at'] = clock.isoformat()
                decision = propose(history, current, sources, p, capacity)
                decisions.append(decision)
                if not decision['selected']:
                    remaining = [r for r in remaining if r not in available]
                    continue
                exhausted = False
                for ident in decision['selected']:
                    row = next(r for r in available if r['id'] == ident)
                    selected_ids.append(ident)
                    closure = _closure(jobs, row.get('candidate_job_ids', [ident]))
                    cost = sum(jobs[i]['seconds'] for i in closure if i not in paid)
                    if spent + cost > budget:
                        blocked_bundle_cost = cost
                        exhausted = True
                        break
                    spent += cost
                    paid.update(closure)
                    fresh = [realized[i] for i in closure if i in realized and i not in known]
                    if fresh:
                        clock = max([clock] + [_time(r['completed_at']) for r in fresh])
                        p = update(p, history, fresh)
                        history.extend(fresh)
                        known.update(r['id'] for r in fresh)
                        released_ids.extend(r['id'] for r in fresh)
                    remaining.remove(row)
                    completed += 1
                if exhausted:
                    break
            values = [r['delta'] for r in history if r.get('status') == 'completed']
            results.append(dict(capacity=capacity, budget_seconds=budget, spent_seconds=spent,
                blocked_bundle_cost=blocked_bundle_cost, remaining_budget_seconds=budget-spent,
                completed=completed, selected_ids=selected_ids, released_ids=released_ids,
                signed_best=max(values) if values else None, unknown_proposals=list(unknown),
                decisions=decisions, final_policy=p,
                limitation='Fixed realized menu only; unknowns excluded without imputation; capacities reserve slots, not parallel speed'))
    return results


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def import_latest(repo):
    """Authenticate latest v7 history, including requests R23 and R24."""
    history = _load('_v8_latest_v7_history', HERE.parent / 'agent_dream_20260927_v7/history.py')
    repo = Path(repo).resolve()
    inputs = history.v1.Inputs(repo)
    requests = [(path, inputs.json(path)) for directory in history.REQUEST_DIRS for path in sorted((repo / 'work' / directory).glob('R*_REQUEST*.json'))]
    contexts = {fingerprint(req['context']): req['context'] for _, req in requests}
    cutoff = datetime.now(timezone.utc).isoformat()
    groups, receipts = {}, []
    for key, context in contexts.items():
        rows, receipt = history.build_history(repo, context, cutoff)
        inputs.verify_hashes(receipt['input_sha256'])
        for row in rows:
            row['round_number'] = min(int(re.search(r'/R(\d+)', path).group(1)) for path in row['source_request_paths'])
        groups[key] = dict(context=context, records=rows, proposals=[], jobs={})
        receipts.append(receipt)
    for path, req in requests:
        group = groups[fingerprint(req['context'])]
        aliases = {r['id']: history._identity(r['result_path']) for r in req['history']}
        for original in req['proposals']:
            proposal = copy.deepcopy(original)
            proposal['id'] = path.relative_to(repo).as_posix() + '::' + original['id']
            proposal['parent_id'] = aliases[original['parent_id']] if original.get('parent_id') else None
            proposal['round_number'] = int(re.match(r'R(\d+)', path.name).group(1))
            batch_path = inputs.path(original['batch_path']).relative_to(repo).as_posix()
            proposal['candidate_job_ids'] = [batch_path + '::' + ident for ident in original['candidate_job_ids']]
            group['proposals'].append(proposal)
            batch = inputs.json(batch_path)
            refs = [batch_path + '::' + r['id'] for r in batch['jobs'] if r.get('kind') == 'reference']
            for job in batch['jobs']:
                ident = batch_path + '::' + job['id']
                rp = inputs.path(batch_path).parent / 'jobs' / job['id'] / 'result.json'
                result = inputs.json(rp) if rp.is_file() else None
                deps = [batch_path + '::' + i for i in job.get('required_job_ids', [])]
                if job.get('kind') != 'reference':
                    deps = list(dict.fromkeys(refs + deps))
                group['jobs'][ident] = dict(seconds=result['seconds'] if result and result['status'] == 'completed' else None,
                    required_job_ids=deps, mechanism_control=batch_path + '::' + job['mechanism_control'] if job.get('mechanism_control') else None)
    inputs.unchanged()
    return dict(groups=list(groups.values()), coverage=dict(rounds=sorted({p['round_number'] for g in groups.values() for p in g['proposals']}),
        completed_outcomes=sum(len(g['records']) for g in groups.values()),
        missing_results=receipts[0]['missing_results'], deferred_results=receipts[0]['deferred_results']),
        cutoff=cutoff, input_sha256=dict(sorted(inputs.hashes.items())))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['audit'])
    parser.add_argument('--repo', type=Path, default=HERE.parents[1])
    args = parser.parse_args()
    source = import_latest(args.repo)
    reports = []
    for group in source['groups']:
        rows = group['records']
        summary = audit(rows)
        state = update(None, [], rows)
        latest = [r for r in group['proposals'] if r['round_number'] >= 23]
        runs = []
        if latest:
            first = min(_time(r['created_at']) for r in latest)
            initial = [r for r in rows if _time(r['completed_at']) <= first]
            outcomes = [r for r in rows if r not in initial]
            total = menu_cost(latest, group['jobs'])
            initial_state = update(None, [], initial) if initial else None
            runs = replay(latest, outcomes, budgets=tuple(max(1., total*f) for f in (.15, .4, .75, 1.)),
                          capacities=(1, 2, 3), jobs=group['jobs'], initial_history=initial, initial_state=initial_state)
        reports.append(dict(context=group['context'], audit=summary, updated_policy=state, replay_slices=runs))
    report = dict(schema_version=1, coverage=source['coverage'], cutoff=source['cutoff'],
        input_sha256=source['input_sha256'], policy_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), groups=reports,
        official_ranking=False, validated_policy_improvement=False,
        limitation='Bounded inspired subset; replay cannot validate unseen structures. Policy/source diffs must be frozen before live jobs.')
    destination = HERE / 'POLICY_AUDIT.json'
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(dict(path=str(destination), coverage=report['coverage']), ensure_ascii=False))

if __name__ == '__main__':
    main()
