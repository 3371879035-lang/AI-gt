import copy
import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('engine', Path(__file__).parents[1] / 'engine.py')
engine = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(engine)


def recipe(**changes):
    r = dict(family='resmlp', target='raw', representation='standard', depth=0,
             width=64, epochs=120, ridge=1.0, mix=1.0, target_scope='both')
    r.update(changes)
    return r


def node(name='a', start=0, end=1, gain=1, **changes):
    n = dict(id=name, recipe=recipe(), status='completed', started_at=start,
             completed_at=end, cost=end-start, evidence_group='study1',
             outcome=dict(delta_score=gain, delta_iron=gain, delta_time=gain),
             lineage_id='lineage-a', depth=0)
    n.update(changes)
    return n


def test_effective_fingerprint_cosmetics_and_inactive_knobs():
    a = recipe()
    assert engine.fingerprint(a) == engine.fingerprint(dict(a, label='new'))
    assert engine.fingerprint(a) != engine.fingerprint(dict(a, ridge=10))
    assert engine.fingerprint(a) != engine.fingerprint(dict(a, epochs=240))
    assert engine.fingerprint(a) != engine.fingerprint(dict(a, target_scope='time'))
    assert engine.fingerprint(recipe(family='rff_ridge')) == engine.fingerprint(recipe(family='rff_ridge', epochs=360))
    assert engine.fingerprint(recipe(family='rff_ridge')) != engine.fingerprint(recipe(family='rff_ridge', depth=1))
    assert engine.fingerprint(recipe(family='spline_interactions')) != engine.fingerprint(recipe(family='spline_interactions', width=128))
    assert engine.fingerprint(recipe(family='rff_ridge', target='latent')) == engine.fingerprint(recipe(family='rff_ridge', target='rate'))
    assert engine.fingerprint(recipe(family='residual_mlp')) != engine.fingerprint(recipe(family='residual_mlp', teacher_kind='v16_components'))
    assert engine.fingerprint(recipe()) == engine.fingerprint(recipe(teacher_kind='v16_components'))


def test_two_deterministic_effective_unique_dream_batches():
    for round_index in (0, 1):
        p = engine.generate_population([], round_index=round_index)
        assert len(p) == len({x['fingerprint'] for x in p}) == 4096
        assert p == engine.generate_population([], round_index=round_index)
        assert set(x['island'] for x in p) == set(engine.ISLANDS)
        assert any(x['policy_parent_id'] for x in p)
        assert all(x['recipe']['mix'] > 0 for x in p)
        assert all(x['recipe']['mix'] == 1 for x in p if x['island'] == 'fresh_origin')


def test_replay_never_selects_using_current_node_outcome():
    history = [node('a', gain=-1), node('b', gain=10)]
    program = dict(recipe=recipe(), objective='delta_score')
    first = engine.replay(program, history, budget=1)
    changed = copy.deepcopy(history)
    changed[0]['outcome'] = dict(delta_score=-999, delta_iron=-999, delta_time=-999)
    changed[1]['outcome'] = dict(delta_score=9999, delta_iron=9999, delta_time=9999)
    second = engine.replay(program, changed, budget=1)
    assert first['events'][0]['node_id'] == second['events'][0]['node_id'] == 'a'


def test_unknown_partial_and_missing_parent_cannot_receive_credit():
    unknown = node('u', status='unknown', outcome=None)
    partial = node('p', historical_partial=True)
    orphan = node('o', parent_id='u', gain=100)
    result = engine.replay(dict(recipe=recipe(target='latent')), [unknown, partial, orphan], 5)
    assert result['executed_count'] == 0
    assert result['unknown_proposal_reward'] is None
    assert result['proposal_outcome'] is None
    assert result['best']['delta_score'] == 0


def test_reveal_after_start_completion_and_real_cost():
    root = node('a', start=10, end=14)
    child = node('b', start=15, end=20, parent_id='a')
    result = engine.replay(dict(recipe=recipe()), [child, root], budget=9)
    assert result['consumed_cost'] == 9
    assert [e['node_id'] for e in result['events']] == ['a', 'b']
    assert result['events'][0]['revealed_at'] == 14
    assert result['events'][1]['launched_at'] >= 15
    assert result['events'][1]['revealed_at'] >= 20
    assert result['evidence_group_count'] == 1


def test_specialists_survive_negative_combined_result():
    specialist = node('iron', outcome=dict(delta_score=-1, delta_iron=5, delta_time=-6))
    generalist = node('both', outcome=dict(delta_score=1, delta_iron=.5, delta_time=.5))
    assert {n['id'] for n in engine.specialist_frontier([specialist, generalist])} == {'iron', 'both'}


def test_two_weak_nodes_redirect_but_specialist_gain_does_not():
    root = node('a', gain=-1)
    child = node('b', start=2, end=3, gain=-.5, parent_id='a', depth=1)
    population = engine.generate_population([root, child], n=120)
    assert any(op['op'] == 'STALL_REDIRECT' for p in population for op in p['operations'])
    child['outcome']['delta_iron'] = .1
    recovered = engine.generate_population([root, child], n=120)
    assert not any(op['op'] == 'STALL_REDIRECT' for p in recovered for op in p['operations'])


def test_negative_novel_root_gets_protected_child_and_observations_change_jobs():
    root = node('bad_root', gain=-1)
    initial = engine.select_jobs(engine.generate_population([], n=240), [], 0)
    evolved = engine.select_jobs(engine.generate_population([root], n=240, round_index=1), [root], 1)
    revive = next(p for p in evolved if p['island'] == 'revival')
    assert revive['parent_id'] == 'bad_root'
    assert revive['depth'] == 1
    assert len(evolved) == len(initial) == 6
    assert len({p['fingerprint'] for p in evolved}) == 6
    assert [p['fingerprint'] for p in initial] != [p['fingerprint'] for p in evolved]


def test_agent_proposals_are_imported_but_not_fabricated_as_observed():
    proposal = dict(kind='agent_proposal', id='agent-1', recipe=recipe(family='feature_attention'), rationale='new hypothesis')
    population = engine.generate_population([proposal], n=240)
    assert any(op['op'] == 'IMPORT_AGENT_PROPOSAL' for p in population for op in p['operations'])
    result = engine.replay(population[0], [proposal])
    assert result['executed_count'] == 0


def test_replay_changes_actual_allocation_without_forecasting_unknown_candidate():
    programs = [p for p in engine.generate_population([], n=120) if p['island'] == 'exploitation'][:2]
    for p in programs:
        p['recipe']['family'] = 'resmlp'
        p['fingerprint'] = engine.fingerprint(p['recipe'])
    history = [node('past', recipe=recipe(mix=.25))]
    def results(winner):
        return {p['program_id']: dict(program_id=p['program_id'], executed_count=1,
                consumed_cost=1, best=dict(delta_score=0, delta_time=0,
                                          delta_iron=10 if i == winner else 0),
                area_under_best=0, unknown_proposal_reward=None)
                for i, p in enumerate(programs)}
    a = engine.select_jobs(programs, history, 1, count=1, replay_results=results(0))[0]
    b = engine.select_jobs(programs, history, 1, count=1, replay_results=results(1))[0]
    assert a['program_id'] == programs[0]['program_id']
    assert b['program_id'] == programs[1]['program_id']
    assert a['replay_selection']['unknown_proposal_reward'] is None


def test_exact_agent_founders_execute_when_replay_has_no_trusted_records():
    proposals = []
    for i, island in enumerate(engine.ISLANDS):
        r = recipe(target=engine.TARGETS[i % 4], ridge=(.1, 1, 10)[i % 3],
                   target_scope='time' if island == 'time_reboot' else 'iron' if island == 'exploitation' else 'both',
                   family='residual_mlp' if island == 'history_teacher' else 'resmlp')
        proposals.append(dict(id=f'agent-{i}', island=island, recipe=r, rationale='hypothesis'))
    population = engine.generate_population([], n=240, proposals=proposals)
    jobs = engine.select_jobs(population, [], 0)
    exact = [j for j in jobs if j['faithful_agent_founder']]
    assert len(exact) >= 2
    assert all(j['fingerprint'] in {engine.fingerprint(p['recipe']) for p in proposals} for j in exact)


def test_static_critic_rejects_declared_forbidden_information_and_duplicates():
    assert not engine.screen_program(dict(recipe=recipe(), uses_test_labels=True))['accepted']
    assert not engine.screen_program(dict(recipe=recipe()), [node()])['accepted']


def test_revival_progresses_to_grandchild_instead_of_repeating_bad_root():
    root = node('a', gain=-1)
    child = node('b', start=2, end=3, parent_id='a', depth=1, gain=-.5,
                 recipe=recipe(width=128))
    jobs = engine.select_jobs(engine.generate_population([root, child], n=240, round_index=2),
                              [root, child], 2)
    revival = next(p for p in jobs if p['island'] == 'revival')
    assert revival['parent_id'] == 'b'
    assert revival['depth'] == 2
    teacher = next(p for p in jobs if p['island'] == 'history_teacher')
    redirection = next(op for op in teacher['operations'] if op['op'] == 'STALL_REDIRECT')
    assert teacher['recipe'][redirection['parameter']] == redirection['after']


def test_diversity_cap_preserves_all_six_islands_and_two_exact_feedback_trials():
    past = node('old', recipe=recipe(family='rff_ridge'), gain=-1)
    proposals = []
    for i, island in enumerate(engine.ISLANDS):
        family = 'residual_mlp' if island == 'history_teacher' else ('resmlp', 'local_ridge', 'rff_ridge')[i % 3]
        r = recipe(family=family, ridge=(.1, 1., 10.)[i % 3],
                   target=engine.TARGETS[i % 4], mix=1 if island == 'fresh_origin' else .5,
                   target_scope='time' if island == 'time_reboot' else 'iron' if island == 'exploitation' else 'both')
        proposals.append(dict(id=f'feedback-{i}', island=island, recipe=r, desired_parent_id='old' if island != 'fresh_origin' else None))
    population = engine.generate_population([past], n=4096, round_index=1, proposals=proposals)
    replayed = {p['program_id']: dict(executed_count=1, best=dict(delta_score=100, delta_iron=100, delta_time=100),
                 consumed_cost=1, area_under_best=100) if p['recipe']['family'] == 'local_ridge'
                else dict(executed_count=1, best={}, consumed_cost=1, area_under_best=0) for p in population}
    jobs = engine.select_jobs(population, [past], 1, replay_results=replayed)
    counts = engine.Counter(j['recipe']['family'] for j in jobs)
    assert len(jobs) == 6
    assert set(j['island'] for j in jobs) == set(engine.ISLANDS)
    assert max(counts.values()) <= 2
    assert sum(j['faithful_agent_founder'] for j in jobs) >= 2


def test_desired_parent_is_honored_and_feedback_references_preserved():
    bad = node('bad', gain=-10, lineage_id='bad-lineage')
    desired = node('desired', gain=-1, lineage_id='chosen-lineage', depth=1)
    r = recipe(width=128, epochs=240)
    p = dict(id='agent-feedback', island='revival', recipe=r, desired_parent_id='desired',
             based_on_node_ids=['bad', 'desired'])
    population = engine.generate_population([bad, desired], n=120, round_index=2, proposals=[p])
    founder = next(x for x in population if x['island'] == 'revival' and x['faithful_agent_founder'])
    assert founder['parent_id'] == 'desired'
    assert founder['lineage_id'] == 'chosen-lineage'
    assert founder['depth'] == 2
    assert founder['recipe'] == dict(r, teacher_kind='spline')
    assert founder['based_on_node_ids'] == ['bad', 'desired']


def test_mapping_only_edit_does_not_fake_protected_depth_progress():
    root = node('root')
    p = dict(id='mix-only', island='revival', recipe=recipe(mix=.5), desired_parent_id='root')
    population = engine.generate_population([root], n=60, proposals=[p])
    founder = next(x for x in population if x['island'] == 'revival' and x['faithful_agent_founder'])
    assert not founder['substantive_edit']
    assert founder['depth'] == root['depth']


def test_oversized_attention_is_deferred_not_assigned_false_score():
    large = dict(recipe=recipe(family='feature_attention', width=128, depth=2, epochs=360))
    small = dict(recipe=recipe(family='feature_attention', width=64, depth=0, epochs=120))
    assert engine.capacity_status(large)['deferred']
    assert engine.capacity_status(large)['followup'] == 'larger_CPU_budget_or_GPU_profile'
    assert engine.capacity_status(small)['eligible']
    assert 'score' not in engine.capacity_status(large)


def test_unsupported_active_overrides_are_rejected_not_silently_dropped():
    import pytest
    with pytest.raises(ValueError, match='fixes lr'):
        engine.generate_population([], n=6, proposals=[dict(recipe=recipe(lr=.01))])
    with pytest.raises(ValueError, match='teacher_kind'):
        engine.fingerprint(recipe(teacher_kind='unknown'))
