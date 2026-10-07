"""Feedback-driven research policy, with private replay outcomes and open proposals.

The active conversation model authors mechanism and policy edits; this module
checks and executes the policy. It is not an LLM API and cannot invent code or
unknown experiment outcomes. Offline menu replay is not independent validation.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text('utf8'))


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf8', newline='\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


DEFAULT = dict(id='policy0', gain_weight=1., novelty_weight=.002,
               gap_weight=0., cost_weight=0., stall_patience=3,
               edit_budget=2, protected_novel_slots=1)


def public(node):
    return {k: node[k] for k in ('id', 'family', 'component', 'created_at', 'parent_id')}


def priority(node, observations, policy):
    """No unreleased score or cost is accepted by this function."""
    peers = [o for o in observations.values() if o['family'] == node['family']]
    n = len(peers)
    expected = sum(o['delta'] for o in peers)/n if n else 0.
    gap = sum(max(0., o['gap']) for o in peers)/n if n else 0.
    cost = sum(o['seconds'] for o in peers)/n if n else 0.
    value = (policy['gain_weight']*expected + policy['novelty_weight']/(1+n)
             - policy['gap_weight']*gap - policy['cost_weight']*cost)
    return -value, node['created_at'], node['id']


def replay(nodes, policy, budget):
    if not nodes or len({n['world'] for n in nodes}) != 1:
        raise ValueError('One nonempty comparable development world required')
    if any(n['split_role'] != 'development' for n in nodes):
        raise ValueError('Confirmation/official outcomes cannot train a search policy')
    by_id = {n['id']: n for n in nodes}
    if len(by_id) != len(nodes):
        raise ValueError('Duplicate nodes')
    for n in nodes:
        if n['parent_id'] and (n['parent_id'] not in by_id or
            by_id[n['parent_id']]['completed_at'] > n['created_at']):
            raise ValueError('Unobserved or noncausal parent')
    menu = {n['id']: public(n) for n in nodes}
    observed, trace = {}, []
    spent, area, best, signed_best = 0., 0., 0., None
    while menu and spent < budget:
        available = [n for n in menu.values() if not n['parent_id'] or n['parent_id'] in observed]
        if not available:
            break
        choice = min(available, key=lambda n: priority(n, observed, policy))
        # Only after selection can the simulator release cost and outcome.
        actual = by_id[choice['id']]
        duration = min(actual['seconds'], budget-spent)
        area += best*duration
        spent += duration
        if duration < actual['seconds']:
            trace.append(dict(id=choice['id'], status='budget_exhausted', released_delta=None))
            break
        observed[choice['id']] = dict(family=actual['family'], delta=actual['delta'],
                                    gap=actual['gap'], seconds=actual['seconds'])
        del menu[choice['id']]
        best = max(best, actual['delta'])
        signed_best = actual['delta'] if signed_best is None else max(signed_best, actual['delta'])
        trace.append(dict(id=choice['id'], status='completed', released_delta=actual['delta'], spent=spent))
    area += best*(budget-spent)
    return dict(trace=trace, gain_auc=area/budget, retained_gain=best,
                signed_best=signed_best, seconds=spent, completed=len(observed),
                families=len({v['family'] for v in observed.values()}))


def mutate(policy):
    """Change search rules, not learner hyperparameters; no RL or bandit update."""
    values = [('novelty_weight', .01), ('gap_weight', .05),
              ('cost_weight', .00002), ('stall_patience', 2)]
    out = [copy.deepcopy(policy)]
    for key, value in values:
        if policy[key] == value:
            continue
        q = {**policy, key: value, 'id': policy['id']+'_'+key}
        q['edit'] = dict(component=key, before=policy[key], after=value)
        out.append(q)
    q = {**policy, 'id': policy['id']+'_novel_gap', 'novelty_weight': .01,
         'gap_weight': .05, 'edit': {'components': ['novelty_weight','gap_weight']}}
    out.append(q)
    return out


def compare_policies(history, current):
    groups = defaultdict(list)
    for n in history:
        if n['split_role'] != 'development':
            raise ValueError('Blocked nondevelopment reward')
        groups[n['world']].append(n)
    reports = []
    for p in mutate(current):
        worlds = {}
        for world, rows in sorted(groups.items()):
            # Both budgets declared before replay. Groups reuse historical rows.
            worlds[world] = [replay(rows, p, b) for b in (60., 120.)]
        tune = [r for w, rs in worlds.items() if not w.startswith('dev2/') for r in rs]
        audit = [r for w, rs in worlds.items() if w.startswith('dev2/') for r in rs]
        mean = lambda rs, key: sum(r[key] for r in rs)/len(rs) if rs else 0.
        reports.append(dict(policy=p, worlds=worlds,
            selection_gain_auc=mean(tune,'gain_auc'), audit_gain_auc=mean(audit,'gain_auc')))
    # No novelty/gap/cost success inferred from a tied replay score.
    best = max(reports, key=lambda r: r['selection_gain_auc'])
    if best['selection_gain_auc'] <= reports[0]['selection_gain_auc']+1e-12:
        best = reports[0]
    return dict(chosen=best['policy'], comparisons=reports,
        selection_worlds='dev0/dev1', audit_worlds='dev2; not used to choose policy',
        caveat='Retrospective scheduling on realized fixed menus, not an exact counterfactual proposal generator or new independent worlds.')


def import_history():
    folders = ['structural_dream_20260927_r04', 'structural_dream_20260927_r04_complement',
        'structural_dream_20260927_r05_interaction', 'structural_dream_20260927_r05_objective',
        'structural_dream_20260927_r05_stopping', 'structural_dream_20260927_r06_exact']
    history, hashes = [], {}
    for folder in folders:
        for fold in ('dev0','dev1','dev2'):
            base = WORK/folder/'runs'/fold
            if not (base/'FEEDBACK.json').exists():
                continue
            batch, feedback = read(base/'BATCH.json'), read(base/'FEEDBACK.json')
            rows = {n['id']: n for n in feedback['rows'] if n['status']=='completed'}
            for name in ('BATCH.json', 'FEEDBACK.json'):
                hashes[str((base/name).relative_to(WORK))] = sha(base/name)
            for job in batch['jobs']:
                ident = job['id']
                if job.get('kind') == 'reference' or job.get('mechanism_control') == ident or ident not in rows:
                    continue
                rp = base/'jobs'/ident/'result.json'
                result = read(rp)
                if result['status'] != 'completed':
                    continue
                hashes[str(rp.relative_to(WORK))] = sha(rp)
                diag = result.get('active_target_diagnostics') or {}
                gap = 50*((diag.get('evaluation_wmape') or 0.)-(diag.get('training_wmape') or 0.))
                family = ident.rsplit('_s',1)[0]
                history.append(dict(id=f'{folder}/{fold}/{ident}', family=family, component=folder,
                    parent_id=None, mechanism_control=job.get('mechanism_control'),
                    lineage_note='Imported same-batch mechanism control is NOT a discovery parent',
                    split_role='development', world=f'{fold}/{job["seed"]}',
                    created_at=job['frozen_at'], completed_at=result['completed_at'],
                    delta=rows[ident]['signed_delta_score'], gap=gap, seconds=result['seconds'],
                    source=str(rp.relative_to(WORK)), source_sha256=sha(rp)))
    return history, hashes


def approve_proposal(proposal, history, policy):
    """RRSI-style trajectory checks; poor parent score does not prohibit novelty."""
    by_id = {n['id']: n for n in history}
    if not proposal.get('hypothesis') or not proposal.get('falsifier'):
        raise ValueError('Explicit hypothesis and falsifier required')
    if not proposal.get('operations') or len(proposal['operations']) > policy['edit_budget']:
        raise ValueError('Edit budget exceeded')
    for parent in proposal.get('based_on', []):
        if parent not in by_id or by_id[parent]['completed_at'] > proposal['created_at']:
            raise ValueError('Proposal claims feedback unavailable at creation')
    if proposal.get('split_role') != 'development' or proposal.get('uses_confirmation', True):
        raise ValueError('Search must not use confirmation scores')
    failures = proposal.get('consecutive_mechanism_failures', 0)
    if failures >= policy['stall_patience'] and not proposal.get('new_component'):
        raise ValueError('Stall requires an untouched component, not another parameter sweep')
    return dict(approved=True, proposal_sha256=fingerprint(proposal),
                policy_sha256=fingerprint(policy), critic='development-only; actual source tests required before execution')


def rank_proposals(proposals, history, policy, capacity):
    observations = {n['id']: dict(family=n['family'], delta=n['delta'], gap=n['gap'], seconds=n['seconds']) for n in history}
    receipts = {p['id']: approve_proposal(p, history, policy) for p in proposals}
    ranked = sorted(proposals, key=lambda p: priority(p, observations, policy))
    novel = [p for p in ranked if p.get('new_component')]
    protected = novel[:min(policy['protected_novel_slots'], capacity)]
    selected = protected + [p for p in ranked if p not in protected][:max(0, capacity-len(protected))]
    return dict(selected=[p['id'] for p in selected], ranking=[p['id'] for p in ranked],
                protected=[p['id'] for p in protected], critic_receipts=receipts)


def replay_semantic_families():
    """Refine public family ontology after discovering singleton groups tie.

    The original import/replay remain intact. This is a metadata edit based on
    code mechanism, not a label derived from whether the experiment won.
    """
    history = read(HERE/'HISTORY.json')
    for n in history:
        n['original_family'] = n['family']
        frozen = '_frozen_' in n['id'] or '/structural_dream_20260927_r06_exact/' in '/'+n['id']
        n['family'] = 'attention_frozen' if frozen else 'attention_joint'
    result = compare_policies(history, read(HERE/'POLICY.json'))
    result['metadata_edit'] = 'Group by frozen versus joint Attention training; previous per-recipe family labels were singletons in each replay world.'
    result['parent_history_sha256'] = sha(HERE/'HISTORY.json')
    write(HERE/'HISTORY_V1.json', history)
    write(HERE/'POLICY_REPLAY_V1.json', result)
    write(HERE/'POLICY_V1.json', result['chosen'])
    return result


def initialize():
    if (HERE/'HISTORY.json').exists():
        raise FileExistsError('Do not rewrite the recorded history snapshot')
    history, hashes = import_history()
    report = compare_policies(history, DEFAULT)
    write(HERE/'HISTORY.json', history)
    write(HERE/'INPUT_HASHES.json', hashes)
    write(HERE/'POLICY_REPLAY.json', report)
    write(HERE/'POLICY.json', report['chosen'])
    print(json.dumps(dict(nodes=len(history), policy=report['chosen'],
        gains=[(r['policy']['id'],r['selection_gain_auc'],r['audit_gain_auc']) for r in report['comparisons']]),indent=2))


if __name__ == '__main__':
    initialize()
