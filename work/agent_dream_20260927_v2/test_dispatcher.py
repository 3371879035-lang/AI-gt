import importlib.util
from pathlib import Path
import pytest
HERE=Path(__file__).resolve().parent
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('old_contract_tests',HERE.parent/'agent_dream_20260927/test_dispatcher.py')
request_files=old.request_files
d=load('dispatch_v2',HERE/'dispatcher.py')

def test_selected_priority_survives_bundle_expansion(request_files):
    root,path,request,_=request_files
    request['proposal_budget']=2;old.write(path,request)
    rank=lambda *a:dict(selected=['loser','winner'])
    p=d.plan_dispatch(root,path,ranker=rank)
    assert [j['frozen_job_id'] for j in p['job_provenance']]==['baseline','loser','control','winner']
    assert len(p['scheduler_jobs'])==4

def test_subset_still_omits_unselected_arm(request_files):
    root,path,_,_=request_files
    p=d.plan_dispatch(root,path,ranker=lambda *a:dict(selected=['winner']))
    assert [j['frozen_job_id'] for j in p['job_provenance']]==['baseline','control','winner']

def test_shared_frozen_references_are_paid_once_in_global_queue(request_files,monkeypatch):
    root,path,_,_=request_files
    p=d.plan_dispatch(root,path,ranker=lambda *a:dict(selected=['winner']))
    monkeypatch.setattr(d,'plan_dispatch',lambda *a,**k:p)
    group=d.execute_group(root,[path,path],[],root/'group',execute=False)
    assert len(group['plans'])==2 and len(group['scheduler_jobs'])==3
