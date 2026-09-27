"""Bounded, auditable research-program evolution (not an autonomous LLM).

Results are score-point improvements; unknown is never zero.  Replay is a
retrospective simulator over recorded experiments, not a predictor of new jobs.
Actual execution and chronological outer validation belong to the runner.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import Counter
from datetime import datetime

FAMILIES = ('resmlp', 'feature_attention', 'rff_ridge', 'local_ridge',
            'spline_interactions', 'residual_mlp')
ISLANDS = ('exploitation', 'time_reboot', 'fresh_origin', 'representation',
           'history_teacher', 'revival')
TARGETS = ('raw', 'log', 'latent', 'rate')
REPRESENTATIONS = ('standard', 'pressure', 'fourier')
NEURAL = frozenset(('resmlp', 'feature_attention', 'residual_mlp'))
DOMAINS = dict(family=FAMILIES, target=TARGETS, representation=REPRESENTATIONS,
              depth=(0, 1, 2), width=(64, 128), epochs=(120, 240, 360),
              ridge=(0.1, 1.0, 10.0), mix=(0.15, 0.25, 0.5, 1.0, 1.5),
              target_scope=('both', 'iron', 'time'), teacher_kind=('spline', 'v16_components'))


def effective_recipe(recipe: dict) -> dict:
    """Remove display/provenance and genuinely inactive learner parameters."""
    recipe = recipe.get('recipe', recipe)
    family = recipe['family']
    if family not in FAMILIES:
        raise ValueError(f'Unsupported family: {family}')
    names = ['family', 'target', 'representation', 'mix', 'target_scope', 'depth', 'width', 'ridge']
    if family in NEURAL:
        names += ['epochs']
    if family == 'residual_mlp':
        names += ['teacher_kind']
    defaults = dict(target_scope='both', teacher_kind='spline')
    out = {key: recipe.get(key, defaults[key]) if key in defaults else recipe[key] for key in names}
    for key, value in out.items():
        if value not in DOMAINS[key]:
            raise ValueError(f'Invalid {key}: {value}')
    # Linear multi-output fits commute with these invertible log-target maps.
    if family not in NEURAL and out['target'] in ('latent', 'rate'):
        out['target'] = 'log'
    return out


def fingerprint(recipe: dict) -> str:
    raw = json.dumps(effective_recipe(recipe), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(raw.encode()).hexdigest()


def _time(value):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
        except ValueError:
            pass
    return None


def _outcome(node):
    source = node.get('outcome') or node.get('metrics') or node
    out = {key: source.get(key) for key in ('delta_score', 'delta_iron', 'delta_time')}
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in out.values()):
        return None
    return out


def _completed(history):
    return [n for n in history if n.get('status') == 'completed'
            and _outcome(n) is not None and isinstance(n.get('recipe'), dict)
            and n['recipe'].get('family') in FAMILIES]


def _node_id(node):
    return str(node.get('id', node.get('node_id', '')))


def specialist_frontier(history: list[dict]) -> list[dict]:
    """Return nondominated observed vectors, retaining single-target specialists."""
    nodes = _completed(history)
    keys = ('delta_score', 'delta_iron', 'delta_time')
    return [copy.deepcopy(n) for n in nodes if not any(
        all(_outcome(m)[k] >= _outcome(n)[k] for k in keys)
        and any(_outcome(m)[k] > _outcome(n)[k] for k in keys)
        for m in nodes if m is not n)]


def _lineage(node):
    return str(node.get('lineage_id') or _node_id(node))


def _stalled(parent, nodes):
    lineage = sorted((n for n in nodes if _lineage(n) == _lineage(parent)),
                     key=lambda n: (_time(n.get('completed_at')) or 0, n.get('depth', 0)))
    tail = lineage[-2:]
    # An improving target specialist is not a stalled branch.
    return len(tail) >= 2 and all(max(_outcome(n).values()) <= 0 for n in tail)


def _choose_parent(nodes, island, rng):
    if not nodes or island == 'fresh_origin':
        return None
    if island == 'revival':
        expanded = {n.get('parent_id') for n in nodes if n.get('parent_id')}
        protected = [n for n in nodes if n.get('depth', 0) < 2
                     and _node_id(n) not in expanded
                     and (n.get('structural_novelty', True) or n.get('protected_depth', 2))]
        pool = protected or nodes
        # Protect expansion of an observed negative root, not only current winners.
        return min(pool, key=lambda n: (_outcome(n)['delta_score'], n.get('depth', 0)))
    key = 'delta_time' if island == 'time_reboot' else 'delta_iron' if island == 'exploitation' else 'delta_score'
    ranked = sorted(nodes, key=lambda n: _outcome(n)[key], reverse=True)
    # A specialist is retained; other parents are still sampled for cross-lineage work.
    return ranked[0] if rng.random() < 0.7 else rng.choice(ranked[:max(1, len(ranked)//2)])


def _random_recipe(rng):
    return {k: rng.choice(values) for k, values in DOMAINS.items()}


def _change(recipe, key, rng):
    old = recipe[key]
    recipe[key] = rng.choice([x for x in DOMAINS[key] if x != old])
    return {'op': {'family': 'SWITCH_INDUCTIVE_BIAS', 'target': 'ROTATE_TARGET',
                   'representation': 'CHANGE_REPRESENTATION'}.get(key, 'EDIT_PARAMETER'),
            'parameter': key, 'before': old, 'after': recipe[key]}


def generate_population(history: list[dict], n=4096, seed=260926,
                        round_index=0, proposals=None) -> list[dict]:
    """Create effective-unique executable programs from results and earlier programs.

    Agent authored proposals can be added as history entries with kind='agent_proposal',
    recipe and rationale. They are proposals only and never receive replay rewards.
    The grammar is explicitly bounded; this function does not call an LLM.
    """
    if n < 0:
        raise ValueError('n must be nonnegative')
    rng = random.Random(seed + 100003 * round_index)
    nodes = _completed(history)
    proposals = list(proposals or []) + [h for h in history if h.get('kind', h.get('type')) == 'agent_proposal'
                                        and isinstance(h.get('recipe'), dict)]
    population, seen = [], set()
    attempts = 0
    while len(population) < n and attempts < max(10000, n * 100):
        attempts += 1
        # Rotate attempts, not accepted counts: a constrained island must not
        # block the remaining population when its finite recipe subset fills.
        island = ISLANDS[(attempts - 1) % len(ISLANDS)]
        parent = _choose_parent(nodes, island, rng)
        base = _random_recipe(rng)
        operations = []
        policy_parent = None
        proposal_pool = [p for p in proposals if p.get('island', island) == island]
        faithful_founder = bool(proposal_pool and attempts <= len(ISLANDS))
        if proposal_pool and (faithful_founder or rng.random() < 0.7):
            proposal = proposal_pool[0] if faithful_founder else rng.choice(proposal_pool)
            base.update({k: v for k, v in proposal['recipe'].items() if k in DOMAINS})
            base['teacher_kind'] = proposal['recipe'].get('teacher_kind', 'spline')
            operations.append({'op': 'IMPORT_AGENT_PROPOSAL', 'proposal_id': _node_id(proposal),
                               'rationale': proposal.get('rationale', ''),
                               'source_operations': copy.deepcopy(proposal.get('operations', []))})
        elif parent:
            base.update({k: v for k, v in parent['recipe'].items() if k in DOMAINS})
            operations.append({'op': 'OBSERVED_PARENT', 'node_id': _node_id(parent)})
        elif proposals and rng.random() < 0.25:
            proposal = rng.choice(proposals)
            base.update({k: v for k, v in proposal['recipe'].items() if k in DOMAINS})
            base['teacher_kind'] = proposal['recipe'].get('teacher_kind', 'spline')
            operations.append({'op': 'IMPORT_AGENT_PROPOSAL', 'proposal_id': _node_id(proposal),
                               'rationale': proposal.get('rationale', '')})
        else:
            operations.append({'op': 'NEW_ORIGIN', 'family': base['family']})
        # Later candidates inherit and modify earlier program recipes, not just labels.
        if population and not faithful_founder and rng.random() < 0.3:
            ancestor = rng.choice(population)
            policy_parent = ancestor['program_id']
            for key in rng.sample(['family', 'target', 'representation'], 2):
                before = base[key]
                base[key] = ancestor['recipe'][key]
                operations.append({'op': 'HYBRIDIZE', 'parameter': key, 'before': before,
                                   'after': base[key], 'program_id': policy_parent})
        edit_budget = max(2, 5-min(round_index, 3))
        for key in ([] if faithful_founder else rng.sample(list(DOMAINS), rng.randint(2, edit_budget))):
            operations.append(_change(base, key, rng))
        if parent and _stalled(parent, nodes):
            key = 'representation' if island == 'history_teacher' else 'family'
            tried = {x['recipe'][key] for x in nodes if _lineage(x) == _lineage(parent)}
            available = [f for f in DOMAINS[key] if f not in tried]
            before = base[key]
            base[key] = rng.choice(available or [f for f in DOMAINS[key] if f != parent['recipe'][key]])
            operations.append({'op': 'STALL_REDIRECT', 'parameter': key, 'before': before, 'after': base[key],
                               'reason': 'two completed descendants without any target gain'})
        if island == 'fresh_origin':
            base['mix'] = 1.0
            parent = None
        base['target_scope'] = 'time' if island == 'time_reboot' else 'iron' if island == 'exploitation' else 'both'
        if island == 'history_teacher':
            base['family'] = 'residual_mlp'
            operations.append({'op': 'DISTILL_HISTORY', 'teacher_contract': 'outer_training_only_oof',
                               'teacher_kind': base['teacher_kind']})
        if island == 'revival' and parent:
            base['epochs'] = 360 if parent['recipe'].get('epochs', 120) >= 240 else 240
            operations.append({'op': 'REVIVE', 'node_id': _node_id(parent), 'protected_until_depth': 2})
        fp = fingerprint(base)
        if fp in seen:
            continue
        seen.add(fp)
        depth = min(2, int(parent.get('depth', 0)) + 1) if parent else 0
        pid = f'p-{round_index}-{fp[:16]}'
        population.append(dict(program_id=pid, island=island, recipe=base, fingerprint=fp,
            operations=operations, parent_id=_node_id(parent) if parent else None,
            lineage_id=_lineage(parent) if parent else f'lineage-{pid}', depth=depth,
            policy_parent_id=policy_parent, protected_depth=2,
            objective='delta_time' if island == 'time_reboot' else 'delta_iron' if island == 'exploitation' else 'delta_score',
            round_index=round_index, seed=seed, engine_kind='bounded_typed_program_evolution',
            edit_budget=edit_budget, faithful_agent_founder=faithful_founder))
    if len(population) != n:
        raise ValueError(f'Effective recipe space exhausted: generated {len(population)} of {n}')
    return population


def replay(program: dict, history: list[dict], budget=12) -> dict:
    """Causal recorded-tree replay. Each cost is consumed, never fabricated.

    A node may launch only at/after its recorded start and after simulated parents
    complete. Its outcome is revealed no earlier than its recorded completion or
    simulated duration. Future nodes remain invisible; dead ends are reported.
    Budget uses recorded cost units (seconds for runner-produced records).
    """
    if budget < 0:
        raise ValueError('budget must be nonnegative')
    trusted, excluded = [], Counter()
    for node in history:
        if node.get('status') != 'completed' or _outcome(node) is None:
            excluded['unobserved_or_invalid_outcome'] += 1
            continue
        start, end = _time(node.get('started_at')), _time(node.get('completed_at'))
        cost = node.get('cost')
        if node.get('historical_partial', False) or not node.get('evidence_group') or start is None or end is None or end < start or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost <= 0 or not node.get('recipe'):
            excluded['partial_or_missing_provenance'] += 1
            continue
        trusted.append(node)
    clock = min((_time(n['started_at']) for n in trusted), default=0)
    observed, executed, used, events = {}, set(), 0.0, []
    keys = ('delta_score', 'delta_iron', 'delta_time')
    best = dict.fromkeys(keys, 0.0)
    area = 0.0
    target = program.get('objective', 'delta_score')
    desired = program.get('recipe', {})
    while True:
        frontier = [node for node in trusted if _node_id(node) not in executed
                    and _time(node['started_at']) <= clock
                    and (not node.get('parent_id') or node['parent_id'] in executed)
                    and used + node['cost'] <= budget]
        if not frontier:
            # Do not advance to an unavailable descendant or infer missing parents.
            roots = [node for node in trusted if _node_id(node) not in executed
                     and (not node.get('parent_id') or node['parent_id'] in executed)
                     and used + node['cost'] <= budget]
            if not roots:
                break
            clock = max(clock, min(_time(n['started_at']) for n in roots))
            continue
        def priority(node):
            recipe = node['recipe']
            similarity = sum(recipe.get(k) == desired.get(k) for k in ('family', 'target', 'representation'))
            parent_gain = observed.get(node.get('parent_id'), {}).get(target, 0.0)
            return (-similarity, -parent_gain, _time(node['started_at']), _node_id(node))
        node = min(frontier, key=priority)
        launch = clock
        end = _time(node['completed_at'])
        clock = max(end, launch + end - _time(node['started_at']))
        used += node['cost']
        outcome = _outcome(node)
        # Outcome becomes visible only here, never in priority().
        observed[_node_id(node)] = outcome
        executed.add(_node_id(node))
        for key in keys:
            best[key] = max(best[key], outcome[key])
        area += best[target] * node['cost']
        events.append(dict(node_id=_node_id(node), launched_at=launch, revealed_at=clock,
                           outcome=outcome, cost=node['cost']))
    groups = sorted({n['evidence_group'] for n in trusted if _node_id(n) in executed})
    proposal_fp = fingerprint(desired) if desired.get('family') in FAMILIES else None
    matched = [n for n in trusted if proposal_fp and fingerprint(n['recipe']) == proposal_fp]
    return dict(program_id=program.get('program_id'), events=events, executed_count=len(events), consumed_cost=used,
                best=best, area_under_best=area, evidence_groups=groups,
                evidence_group_count=len(groups), excluded=dict(excluded),
                proposal_observed=bool(matched), proposal_outcome=None,
                replay_scope='retrospective_recorded_nodes_only',
                unknown_proposal_reward=None, blocked_count=len(trusted)-len(events))


def screen_program(program, history=()):
    """Pre-execution structural critic; runtime leakage audit remains runner-owned."""
    reasons = []
    try:
        fp = fingerprint(program.get('recipe', program))
    except (KeyError, ValueError, TypeError) as exc:
        return dict(accepted=False, reasons=[f'invalid_recipe:{exc}'])
    if program.get('uses_test_labels') or program.get('uses_future_information'):
        reasons.append('declared_forbidden_information')
    if program.get('recipe', program).get('mix') == 0:
        reasons.append('inert_champion_copy')
    if any(fingerprint(n['recipe']) == fp for n in _completed(history)):
        reasons.append('duplicate_completed_recipe')
    return dict(accepted=not reasons, reasons=reasons,
                scope='static_contract_only; runner_must_audit_training_row_provenance')


def select_jobs(population, history, round_index, count=6, replay_results=None):
    """Reserve island slots; select effective-new programs, with protected depth.

    Selection uses completed prior results, NEVER the unexecuted candidate result.
    Replaying an unrelated past node is not a forecast of a new recipe's score.
    """
    nodes = _completed(history)
    if replay_results is None:
        costs = [n['cost'] for n in nodes if isinstance(n.get('cost'), (int, float)) and n['cost'] > 0]
        replay_budget = max(min(costs), sum(costs)*0.5) if costs else 0
        replay_map = {p['program_id']: replay(p, history, replay_budget) for p in population}
    elif isinstance(replay_results, dict):
        replay_map = replay_results
    else:
        replay_map = {r['program_id']: r for r in replay_results}
    trusted_replay_available = any(r.get('executed_count', 0) > 0 for r in replay_map.values())
    seen = {fingerprint(n['recipe']) for n in nodes}
    seen.update(fingerprint(n['recipe']) for n in history if n.get('status') in ('running', 'queued') and n.get('recipe'))
    front = {_node_id(n) for n in specialist_frontier(history)}
    selected = []
    selected_fps = set()
    for index in range(count):
        island = ISLANDS[index % len(ISLANDS)]
        candidates = [p for p in population if p['island'] == island
                      and p['fingerprint'] not in seen | selected_fps
                      and p['recipe']['mix'] != 0 and screen_program(p)['accepted']]
        if not candidates:
            continue
        def rank(p):
            parent = next((n for n in nodes if _node_id(n) == p.get('parent_id')), None)
            goal = p.get('objective', 'delta_score')
            redirect = any(op['op'] == 'STALL_REDIRECT' for op in p['operations'])
            protected = island == 'revival' and parent is not None and parent.get('depth', 0) < 2
            specialist = p.get('parent_id') in front
            gain = _outcome(parent)[goal] if parent else 0.0
            novel_family = p['recipe']['family'] not in {n['recipe']['family'] for n in nodes}
            # Bias deep real training in neural islands; mixed0 excluded as inert job.
            substantive = p['recipe']['epochs'] if p['recipe']['family'] in NEURAL else 0
            agent_authored = any(op['op'] == 'IMPORT_AGENT_PROPOSAL' for op in p['operations'])
            rr = replay_map.get(p['program_id'], {})
            # These are measured retrospective POLICY discoveries, never rewards
            # assigned to the new proposal. Unknown proposal values stay None.
            replay_gain = rr.get('best', {}).get(goal, 0.0)
            replay_area = rr.get('area_under_best', 0.0) / max(rr.get('consumed_cost', 0.0), 1e-12)
            reliable_replay = rr.get('executed_count', 0) > 0
            first_founder = p.get('faithful_agent_founder', False) and not trusted_replay_available
            return (protected, redirect, first_founder, agent_authored,
                    novel_family, replay_gain, replay_area, reliable_replay,
                    specialist, gain, substantive,
                    hashlib.sha256(f'{round_index}:{p["program_id"]}'.encode()).hexdigest())
        chosen = copy.deepcopy(max(candidates, key=rank))
        selected_fps.add(chosen['fingerprint'])
        chosen.update({k: v for k, v in chosen['recipe'].items() if k != 'depth'})
        chosen['lineage_depth'] = chosen['depth']
        chosen['id'] = f'r{round_index}-{island}-{chosen["fingerprint"][:12]}'
        chosen['status'] = 'queued'
        chosen['replay_selection'] = copy.deepcopy(replay_map.get(chosen['program_id'], {}))
        chosen['selection_reason'] = 'reserved_island; protected_depth; stall_redirect; agent_proposal; novelty; retrospective_policy_replay_vector_and_cost; observed_specialist'
        selected.append(chosen)
    return selected
