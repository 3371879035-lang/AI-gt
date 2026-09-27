import copy
import pytest
import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('feedback_controller_test',Path(__file__).with_name('controller.py'))
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)


def node(i, parent=None, family='a', delta=.1):
    return dict(id=str(i), parent_id=parent, family=family, component=family,
        created_at=f'2026-09-27T00:0{i}:00+00:00', completed_at=f'2026-09-27T00:0{i}:30+00:00',
        world='dev0/1', split_role='development', delta=delta, gap=.2, seconds=5.)


def test_private_future_outcome_does_not_change_first_choice():
    nodes=[node(1),node(2,family='b')]
    first=c.replay(nodes,c.DEFAULT,20)['trace'][0]['id']
    nodes[1]['delta']=10000
    nodes[1]['seconds']=.0001
    assert c.replay(nodes,c.DEFAULT,20)['trace'][0]['id']==first


def test_budget_does_not_release_unfinished_reward():
    out=c.replay([node(1)],c.DEFAULT,1)
    assert out['retained_gain']==0 and out['signed_best'] is None
    assert out['trace'][0]['released_delta'] is None


def test_confirmation_and_mixed_world_rejected():
    a=node(1); a['split_role']='confirmation'
    with pytest.raises(ValueError): c.compare_policies([a],c.DEFAULT)
    b=node(2); b['world']='dev1/1'
    with pytest.raises(ValueError): c.replay([node(1),b],c.DEFAULT,10)


def test_parent_must_be_actual_earlier_feedback():
    a=node(1,'2'); b=node(2)
    with pytest.raises(ValueError): c.replay([a,b],c.DEFAULT,20)
    a=node(1); b=node(2,'1')
    assert [x['id'] for x in c.replay([b,a],c.DEFAULT,20)['trace']]==['1','2']


def test_audit_world_not_used_to_select_policy():
    history=[node(1),node(2,family='b')]
    audit=node(3);audit['world']='dev2/1'
    a=c.compare_policies(history+[audit],c.DEFAULT)['chosen']
    audit['delta']=1000000
    assert c.compare_policies(history+[audit],c.DEFAULT)['chosen']==a


def proposal():
    return dict(id='new',parent_id=None,family='new',created_at='2026-09-27T01:00:00+00:00',
        component='new',hypothesis='crossfit learns generalization residuals',falsifier='outer loss worsens',
        operations=['replace anchor'], based_on=['1'], split_role='development',uses_confirmation=False,
        consecutive_mechanism_failures=3,new_component=True)


def test_stall_requires_component_change_but_negative_parent_is_allowed():
    p=proposal(); history=[node(1,delta=-10)]
    assert c.approve_proposal(p,history,c.DEFAULT)['approved']
    p['new_component']=False
    with pytest.raises(ValueError): c.approve_proposal(p,history,c.DEFAULT)


def test_protected_novel_slot_is_executed_and_edit_budget_checked():
    p=proposal();q=copy.deepcopy(p);q.update(id='old',new_component=False,consecutive_mechanism_failures=0)
    assert c.rank_proposals([q,p],[node(1)],c.DEFAULT,1)['selected']==['new']
    p['operations']=['a','b','c']
    with pytest.raises(ValueError): c.approve_proposal(p,[node(1)],c.DEFAULT)
