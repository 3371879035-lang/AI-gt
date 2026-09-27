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
            'spline_interactions', 'residual_mlp', 'teacher_calibration')
ISLANDS = ('exploitation', 'time_reboot', 'fresh_origin', 'representation',
           'history_teacher', 'revival')
TARGETS = ('raw', 'log', 'latent', 'rate')
REPRESENTATIONS = ('standard', 'pressure', 'fourier')
NEURAL = frozenset(('resmlp', 'feature_attention', 'residual_mlp'))
DOMAINS = dict(family=FAMILIES, target=TARGETS, representation=REPRESENTATIONS,
              depth=(0, 1, 2), width=(64, 128), epochs=(120, 240, 360),
              ridge=(0.1, 1.0, 10.0), mix=(0.15, 0.25, 0.5, 1.0, 1.5),
              target_scope=('both', 'iron', 'time'), teacher_kind=('spline', 'v16_components', 'v20y_full'),
              calibration_mode=('identity','bias_lad','affine_lad','context_ridge','context_lad'),
              calibration_penalty=(0.0,0.0001,0.001,0.01,1.0,10.0))


def effective_recipe(recipe: dict) -> dict:
    """Remove display/provenance and genuinely inactive learner parameters."""
    recipe = recipe.get('recipe', recipe)
    family = recipe['family']
    if family == 'teacher_calibration':
        mode = recipe.get('calibration_mode', 'affine_lad')
        kind = recipe.get('teacher_kind', 'v16_components')
        coordinate = recipe.get('target', 'raw')
        penalty = recipe.get('calibration_penalty', 0.0001)
        if mode not in DOMAINS['calibration_mode'] or kind not in ('v16_components', 'v20y_full'):
            raise ValueError('Invalid calibration teacher/mode')
        if coordinate not in ('raw', 'log') or penalty not in DOMAINS['calibration_penalty']:
            raise ValueError('Invalid calibration coordinate/penalty')
        mix = recipe.get('mix', 1.0)
        scope = recipe.get('target_scope', 'both')
        if mix not in DOMAINS['mix'] or scope not in DOMAINS['target_scope']:
            raise ValueError('Invalid calibration deployment')
        out = dict(family=family, teacher_kind=kind, calibration_mode=mode, mix=mix, target_scope=scope)
        if mode != 'identity': out['target'] = coordinate
        if mode not in ('identity', 'bias_lad'): out['calibration_penalty'] = penalty
        # Teacher architectures are frozen. depth/width/ridge/epochs do nothing
        # for this family and MUST NOT create fake variants.
        return out
    if recipe.get('lr', .001) != .001 or recipe.get('batch_size', 256) != 256:
        raise ValueError('This grammar fixes lr=.001 and batch_size=256; do not silently drop overrides')
    if recipe.get('teacher_kind', 'spline') not in ('spline', 'v16_components'):
        raise ValueError('Unsupported teacher_kind')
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
    for proposal in proposals:
        effective_recipe(proposal['recipe'])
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
        selected_proposal = None
        proposal_pool = [p for p in proposals if p.get('island', island) == island]
        faithful_founder = bool(proposal_pool and attempts <= len(ISLANDS))
        if proposal_pool and (faithful_founder or rng.random() < 0.7):
            proposal = proposal_pool[0] if faithful_founder else rng.choice(proposal_pool)
            selected_proposal = proposal
            desired_parent = proposal.get('desired_parent_id', proposal.get('parent_id'))
            if desired_parent and island != 'fresh_origin':
                matches = [n for n in nodes if _node_id(n) == desired_parent]
                if not matches:
                    raise ValueError(f'Agent requested unobserved parent: {desired_parent}')
                parent = matches[0]
            base.update({k: v for k, v in proposal['recipe'].items() if k in DOMAINS})
            base['teacher_kind'] = proposal['recipe'].get('teacher_kind', 'spline')
            operations.append({'op': 'IMPORT_AGENT_PROPOSAL', 'proposal_id': _node_id(proposal),
                               'rationale': proposal.get('rationale', ''),
                               'based_on_node_ids': proposal.get('based_on_node_ids', []),
                               'desired_parent_id': desired_parent,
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
        if parent and _stalled(parent, nodes) and not faithful_founder and island != 'revival':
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
            if base['family'] != 'teacher_calibration':
                base['family'] = 'residual_mlp'
            operations.append({'op': 'DISTILL_HISTORY', 'teacher_contract': 'outer_training_only_oof',
                               'teacher_kind': base['teacher_kind']})
        if island == 'revival' and parent:
            if not faithful_founder and parent.get('depth', 0) < 2:
                # A protected child is an actual continuation of its learner,
                # not a different family bearing the same lineage label.
                for key in ('family', 'target', 'representation'):
                    base[key] = parent['recipe'][key]
                if base['family'] in NEURAL:
                    base['epochs'] = 360 if parent['recipe'].get('epochs', 120) >= 240 else 240
                    base['depth'] = min(2, parent['recipe'].get('depth', 0) + 1)
                else:
                    base['ridge'] = rng.choice([v for v in DOMAINS['ridge'] if v != parent['recipe']['ridge']])
            operations.append({'op': 'REVIVE', 'node_id': _node_id(parent), 'protected_until_depth': 2})
        if base['family'] == 'teacher_calibration':
            if base['teacher_kind'] == 'spline': base['teacher_kind'] = 'v16_components'
            if base['target'] in ('latent','rate'): base['target'] = 'log'
        elif base['teacher_kind'] == 'v20y_full':
            # Complete V20Y teacher is implemented only for calibration here.
            base['teacher_kind'] = 'v16_components'
        fp = fingerprint(base)
        if fp in seen:
            continue
        seen.add(fp)
        learner_view = lambda r: {k: v for k, v in effective_recipe(r).items() if k not in ('mix', 'target_scope')}
        substantive_edit = parent is None or learner_view(base) != learner_view(parent['recipe'])
        depth = min(2, int(parent.get('depth', 0)) + int(substantive_edit)) if parent else 0
        if faithful_founder and selected_proposal:
            faithful_founder = fp == fingerprint(selected_proposal['recipe'])
        pid = f'p-{round_index}-{fp[:16]}'
        population.append(dict(program_id=pid, island=island, recipe=base, fingerprint=fp,
            operations=operations, parent_id=_node_id(parent) if parent else None,
            lineage_id=_lineage(parent) if parent else f'lineage-{pid}', depth=depth,
            policy_parent_id=policy_parent, protected_depth=2,
            objective='delta_time' if island == 'time_reboot' else 'delta_iron' if island == 'exploitation' else 'delta_score',
            round_index=round_index, seed=seed, engine_kind='bounded_typed_program_evolution',
            edit_budget=edit_budget, faithful_agent_founder=faithful_founder,
            substantive_edit=substantive_edit,
            proposal_id=_node_id(selected_proposal) if selected_proposal else None,
            based_on_node_ids=selected_proposal.get('based_on_node_ids', []) if selected_proposal else [],
            desired_parent_id=selected_proposal.get('desired_parent_id', selected_proposal.get('parent_id')) if selected_proposal else None,
            agent_estimated_cost_seconds=selected_proposal.get('estimated_cost_seconds') if selected_proposal else None))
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
    recipe = program.get('recipe', program)
    if recipe.get('family') == 'teacher_calibration' and recipe.get('teacher_kind') == 'v20y_full' and recipe.get('calibration_mode') == 'identity':
        reasons.append('inert_full_champion_copy')
    if program.get('uses_test_labels') or program.get('uses_future_information'):
        reasons.append('declared_forbidden_information')
    if program.get('recipe', program).get('mix') == 0:
        reasons.append('inert_champion_copy')
    if any(fingerprint(n['recipe']) == fp for n in _completed(history)):
        reasons.append('duplicate_completed_recipe')
    return dict(accepted=not reasons, reasons=reasons,
                scope='static_contract_only; runner_must_audit_training_row_provenance')


def capacity_status(program, history=(), budget_seconds=300):
    """Defer high-cost jobs without judging their scientific promise."""
    recipe = program['recipe']
    reasons = []
    estimate = program.get('agent_estimated_cost_seconds') if program.get('faithful_agent_founder') else None
    method = 'agent_estimate' if isinstance(estimate, (int, float)) else 'unmeasured'
    if recipe['family'] == 'feature_attention':
        if not (recipe['representation'] == 'standard' and recipe['width'] == 64
                and recipe['depth'] <= 1 and recipe['epochs'] <= 240):
            reasons.append('attention_exceeds_current_profiled_CPU_tier')
        matched = [n for n in _completed(history)
                   if all(n['recipe'].get(k) == recipe.get(k) for k in ('family', 'representation', 'width', 'depth'))
                   and isinstance(n.get('cost'), (int, float))]
        if matched:
            latest = max(matched, key=lambda n: _time(n.get('completed_at')) or 0)
            estimate = latest['cost'] * recipe['epochs'] / latest['recipe']['epochs']
            method = 'observed_same_architecture_cost_scaled_by_epochs'
    if isinstance(estimate, (int, float)) and estimate > budget_seconds:
        reasons.append('estimated_three_fold_cost_exceeds_current_budget')
    return dict(eligible=not reasons, deferred=bool(reasons), reasons=reasons,
                estimated_cost_seconds=estimate, estimate_method=method,
                cost_budget_seconds=budget_seconds,
                followup='larger_CPU_budget_or_GPU_profile' if reasons else None)


def _family_assignment_possible(groups, used=None):
    """Small capacity matching keeps late constrained islands from starvation."""
    counts = Counter(used or {})
    groups = sorted((set(group) for group in groups), key=len)
    def visit(index):
        if index == len(groups):
            return True
        for family in sorted(groups[index]):
            if counts[family] < 2:
                counts[family] += 1
                if visit(index+1):
                    counts[family] -= 1
                    return True
                counts[family] -= 1
        return False
    return visit(0)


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
    families_used = Counter()
    capacity = {p['program_id']: capacity_status(p, nodes) for p in population}
    available = [p for p in population if p['fingerprint'] not in seen
                 and screen_program(p)['accepted'] and capacity[p['program_id']]['eligible']]
    # Reserve two distinct islands for exact feedback-authored model proposals
    # even when sparse replay favors one familiar family. Other slots remain
    # available to evolved programs and replay-directed allocation.
    reservations = {}
    reserved_families = Counter()
    active_islands = list(ISLANDS[:min(count, len(ISLANDS))])
    shift = round_index % len(active_islands) if active_islands else 0
    reserve_order = active_islands[shift:] + active_islands[:shift]
    for island in reserve_order:
        founders = [p for p in available if p['island'] == island
                    and p.get('faithful_agent_founder') and reserved_families[p['recipe']['family']] < 2]
        if founders:
            winner = min(founders, key=lambda p: p['program_id'])
            proposed_reservations = dict(reservations, **{island: winner})
            groups = [{proposed_reservations[a]['recipe']['family']} if a in proposed_reservations
                      else {p['recipe']['family'] for p in available if p['island'] == a}
                      for a in active_islands]
            if _family_assignment_possible(groups):
                reservations[island] = winner
                reserved_families[winner['recipe']['family']] += 1
        if len(reservations) >= min(2, count):
            break
    for index in range(count):
        island = ISLANDS[index % len(ISLANDS)]
        reserved = reservations.pop(island, None)
        if reserved:
            reserved_families[reserved['recipe']['family']] -= 1
        candidates = [p for p in available if p['island'] == island
                      and p['fingerprint'] not in seen | selected_fps
                      and families_used[p['recipe']['family']] + reserved_families[p['recipe']['family']] < 2]
        if reserved and reserved['fingerprint'] not in selected_fps:
            candidates = [reserved]
        if not candidates:
            continue
        def rank(p):
            parent = next((n for n in nodes if _node_id(n) == p.get('parent_id')), None)
            goal = p.get('objective', 'delta_score')
            redirect = any(op['op'] == 'STALL_REDIRECT' for op in p['operations'])
            protected = (island == 'revival' and parent is not None and parent.get('depth', 0) < 2
                         and p.get('substantive_edit', True))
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
                    replay_gain, replay_area, reliable_replay, novel_family,
                    specialist, gain, substantive,
                    hashlib.sha256(f'{round_index}:{p["program_id"]}'.encode()).hexdigest())
        ordered = sorted(candidates, key=rank, reverse=True)
        chosen_program = None
        future_islands = active_islands[index+1:]
        future_groups = [{reservations[a]['recipe']['family']} if a in reservations
                         else {p['recipe']['family'] for p in available if p['island'] == a
                               and p['fingerprint'] not in selected_fps}
                         for a in future_islands]
        for candidate in ordered:
            trial_counts = families_used.copy()
            trial_counts[candidate['recipe']['family']] += 1
            if _family_assignment_possible(future_groups, trial_counts):
                chosen_program = candidate
                break
        if chosen_program is None:
            continue
        chosen = copy.deepcopy(chosen_program)
        families_used[chosen['recipe']['family']] += 1
        selected_fps.add(chosen['fingerprint'])
        chosen.update({k: v for k, v in chosen['recipe'].items() if k != 'depth'})
        chosen['lineage_depth'] = chosen['depth']
        chosen['id'] = f'r{round_index}-{island}-{chosen["fingerprint"][:12]}'
        chosen['status'] = 'queued'
        chosen['replay_selection'] = copy.deepcopy(replay_map.get(chosen['program_id'], {}))
        chosen['agent_founder_budget_reserved'] = reserved is not None
        chosen['capacity'] = capacity[chosen['program_id']]
        chosen['capacity_deferred_program_count'] = sum(c['deferred'] for c in capacity.values())
        chosen['selection_reason'] = 'reserved_island; family_cap2; two_exact_agent_trials; protected_depth; stall_redirect; agent_proposal; retrospective_policy_replay_vector_and_cost; novelty; observed_specialist'
        selected.append(chosen)
    return selected
