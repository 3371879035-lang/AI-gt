from engine.dream import dream, mutate_policy
from engine.schema import Policy, DiscoveryTree
from engine.history import History, EditRecord


def sample_pool():
    return (
        DiscoveryTree.chain([('a',1.0,0.001),('b',1.0,0.003),('c',2.0,-0.002)]),
        DiscoveryTree.chain([('d',1.0,0.0),('e',1.5,0.004)]),
    )


def test_incumbent_policy_is_always_candidate():
    p = Policy.default()
    report = dream(sample_pool(), p, History(), seed=3, count=8)
    assert p.policy_id in [x.policy.policy_id for x in report.candidates]


def test_mutations_reserve_high_risk_budget():
    p = Policy.default()
    ms = mutate_policy(p, History(), seed=4, count=20)
    assert all(m.island_budget['aggressive'] >= p.min_high_risk_share - 1e-12 for m in ms)


def test_fixed_seed_is_deterministic():
    p = Policy.default()
    a=dream(sample_pool(),p,History(),11,12).to_dict()
    b=dream(sample_pool(),p,History(),11,12).to_dict()
    assert a==b


def test_stall_increases_independent_origin_share():
    p=Policy.default()
    h=History(stall_window=3)
    for i in range(3):
        h.append(EditRecord(i,('time_attack',),f'h{i}',f'f{i}',0.0,1.0,False))
    ms=mutate_policy(p,h,seed=9,count=20)
    assert any(m.island_budget['independent_origin'] > p.island_budget['independent_origin'] for m in ms)


def test_mutations_respect_annealed_edit_budget():
    from engine.history import edit_budget
    p=Policy.default()
    h=History(stall_window=3)
    for i in range(16):
        h.append(EditRecord(i,('time_attack',),f'h{i}',f'f{i}',0.01,1.0,True))
    assert h.is_stalled() is False
    limit=edit_budget(round_index=len(h.records), stalled=False)
    assert limit == 1
    ms=mutate_policy(p,h,seed=19,count=30)
    assert all(m.edit_radius <= limit for m in ms)


def test_exact_replay_tie_keeps_incumbent_policy():
    from engine.schema import DiscoveryNode
    pool=(DiscoveryTree('partial',(
        DiscoveryNode.simple('a',status='completed',score_gain=.01,cost=1,recipe={'id':'a'},history_quality='historical_partial'),
        DiscoveryNode.simple('b',status='completed',score_gain=.02,cost=1,recipe={'id':'b'},history_quality='historical_partial'),
    ),history_quality='historical_partial'),)
    p=Policy.default()
    report=dream(pool,p,History(),seed=23,count=16)
    assert report.winner_policy_id == p.policy_id


def test_all_partial_history_emits_underidentified_limitation():
    from engine.schema import DiscoveryNode
    pool=(DiscoveryTree('partial',(
        DiscoveryNode.simple('a',status='completed',score_gain=.01,cost=1,recipe={'id':'a'},history_quality='historical_partial'),
    ),history_quality='historical_partial'),)
    report=dream(pool,Policy.default(),History(),seed=1,count=4)
    assert any('underidentified' in x for x in report.limitations)
