import pytest
from evaluation.windowed_replay import build_windows,replay_window,replay_pool


def node(ident,window,start,end,gain,parent=None,role='development'):
    return {'id':ident,'replay_window':window,'split_role':role,'status':'completed','historical_partial':False,'evidence_group':'same_dataset',
            'started_at':start,'completed_at':end,'cost':1.,'recipe':{'family':'resmlp','target':'raw','representation':'standard'},
            'outcome':{'delta_score':gain,'delta_iron':gain,'delta_time':0.},'parent_id':parent}

P={'program_id':'p','objective':'delta_score','recipe':{'family':'resmlp','target':'raw','representation':'standard'}}


def test_later_history_reached_without_expanding_each_window_budget():
    h=[node('old','round0',1,2,-.1),node('new','round1',10,11,.2)]
    r=replay_pool(P,build_windows(h),1)
    assert r['visited_node_ids']==['new','old']
    assert r['executed_count']==2
    assert r['budget_per_window']==1
    assert r['best']['delta_iron']==pytest.approx(.1)  # Equal window mean, not sum.


def test_past_parent_is_initial_context_not_extra_experiment():
    windows=build_windows([node('parent','round0',1,2,-.1),node('child','round1',10,12,.3,'parent')])
    w=next(x for x in windows if x['window_id']=='round1')
    r=replay_window(P,w,1)
    assert r['events'][0]['node_id']=='child'
    assert r['consumed_cost']==1
    assert r['initial_observation_ids']==['parent']


def test_future_parent_not_available_as_initial_observation():
    windows=build_windows([node('future','late',8,20,.8),node('child','now',10,12,.3,'future')])
    w=next(x for x in windows if x['window_id']=='now')
    r=replay_window(P,w,1)
    assert r['events']==[]
    assert 'future' not in r['initial_observation_ids']


def test_confirmation_unknown_and_partial_records_never_enter_windows():
    h=[node('real','one',1,2,.1),node('confirmation','confirm',3,4,99.,role='confirmation'),
       {**node('unknown','one',1,2,99.),'status':'unknown'},
       {**node('partial','one',1,2,99.),'historical_partial':True}]
    w=build_windows(h)
    assert [n['id'] for x in w for n in x['nodes']]==['real']


def test_reveal_time_not_earlier_than_completion_and_unseen_rewards_stay_none():
    r=replay_pool(P,build_windows([node('known','w',1,10,.2)]),1)
    assert r['windows'][0]['events'][0]['revealed_at']>=10
    assert r['proposal_outcome'] is None and r['unknown_proposal_reward'] is None


def test_duplicate_identity_rejected_instead_of_double_counted():
    n=node('same','a',1,2,.1)
    with pytest.raises(ValueError):build_windows([n,{**n,'replay_window':'b'}])
