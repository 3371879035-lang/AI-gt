"""Synthetic completed/failed batches exercise real feedback policy transitions."""
import importlib.util
from pathlib import Path
import sys

import pytest

HERE=Path(__file__).resolve().parent


def load():
    path=HERE/'observe_retry.py'
    assert path.exists(),'Retry observation implementation is missing'
    spec=importlib.util.spec_from_file_location('_tested_retry_observer',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


def case():
    ctx=dict(baseline='fixed',split='dev0',seed=27,metric='joint_wmape_score_v1',evidence_group='fixed_rows')
    old=dict(id='historical_parent',family='relations',context=ctx,status='completed',delta=-.1,seconds=1.,
             created_at='2026-09-26T00:00:00+00:00',completed_at='2026-09-26T00:00:01+00:00',round_number=24,parent_id=None)
    stamp='2026-09-27T00:00:00+00:00'
    common=dict(fold='dev0',seed=27,deployment='both',recipe={'family':'joint'},hypothesis='A paired mechanism')
    jobs=[dict(common,id='control',mechanism_control=None),dict(common,id='candidate',mechanism_control='control'),
          dict(common,id='attention',deployment='time',mechanism_control=None,historical_parent={'id':'historical_parent'})]
    manifest=dict(created_at=stamp,selected_job_ids=[x['id'] for x in jobs],spec={'jobs':jobs})
    proposals=[dict(id='candidate',family='joint',context=ctx,parent_id=None,created_at=stamp,round_number=25),
               dict(id='attention',family='relations',context=ctx,parent_id='historical_parent',created_at=stamp,round_number=25)]
    selected={'groups':[dict(context=ctx,history=[old],policy_before=None,proposals=proposals)]}
    rows=[];results={}
    for i,job in enumerate(jobs):
        rows.append(dict(id=job['id'],fold='dev0',seed=27,status='completed',delta_strong=.01*i,
                         result_sha256='a'*64,seconds=1.,gap=.2))
        results[job['id']]=dict(status='completed',proposal=job,evidence_group='fixed_rows',completed_at=f'2026-09-27T00:00:0{i+1}+00:00',seconds=1.)
    return manifest,{'rows':rows},selected,results


def test_retry_suffix_parses_round_and_retains_historical_plus_new_evidence():
    m=load();manifest,feedback,selected,results=case()
    out=m.build_policy_feedback('r25b',manifest,feedback,selected,results)
    group=out['groups'][0]
    assert [r['id'] for r in group['history']]==['historical_parent','control','candidate','attention']
    assert all(r['round_number']==25 for r in group['new_records'])
    assert group['policy_after']['version']==1
    assert group['replay_new_batch']
    assert not out['engineering_failures']
    assert out['validated_policy_improvement'] is False


def test_all_engineering_failures_do_not_mutate_policy_or_enter_replay():
    m=load();manifest,feedback,selected,results=case()
    for row in feedback['rows']:
        row.update(status='failed');row.pop('delta_strong')
        results[row['id']].update(status='failed',error='runtime guard')
    state=m.policy.update(None,[],selected['groups'][0]['history'])
    selected['groups'][0]['policy_before']=state
    out=m.build_policy_feedback('r25b',manifest,feedback,selected,results)
    group=out['groups'][0]
    assert group['policy_after']==state
    assert group['new_records']==[] and group['replay_new_batch']==[]
    assert len(out['engineering_failures'])==3


def test_completed_candidate_with_failed_control_is_rejected_without_killing_unrelated_branch():
    m=load();manifest,feedback,selected,results=case()
    feedback['rows'][0]['status']='failed';results['control']['status']='failed'
    out=m.build_policy_feedback('r25b',manifest,feedback,selected,results)
    assert [r['id'] for r in out['groups'][0]['new_records']]==['attention']
    rejected=next(r for r in out['engineering_failures'] if r['id']=='candidate')
    assert rejected['reason']=='incomplete_mechanism_control'
    assert rejected['scientific_outcome']=='unknown'


def test_missing_causal_parent_rejects_only_that_branch():
    m=load();manifest,feedback,selected,results=case();selected['groups'][0]['history']=[]
    out=m.build_policy_feedback('r25b',manifest,feedback,selected,results)
    assert [r['id'] for r in out['groups'][0]['new_records']]==['control','candidate']
    assert next(r for r in out['engineering_failures'] if r['id']=='attention')['reason']=='unavailable_causal_parent'


def test_incomplete_batch_and_cross_context_results_are_refused():
    m=load();manifest,feedback,selected,results=case();feedback['rows'][0]['status']='unobserved'
    with pytest.raises(ValueError,match='incomplete'):m.build_policy_feedback('r25b',manifest,feedback,selected,results)
    feedback['rows'][0]['status']='completed';results['candidate']['evidence_group']='different_rows'
    with pytest.raises(ValueError,match='context'):m.build_policy_feedback('r25b',manifest,feedback,selected,results)


def test_completed_zero_gain_is_real_scientific_feedback_not_engineering_failure():
    m=load();manifest,feedback,selected,results=case()
    for row in feedback['rows']:row['delta_strong']=0.
    out=m.build_policy_feedback('r25b',manifest,feedback,selected,results)
    assert len(out['groups'][0]['new_records'])==3
    assert not out['engineering_failures']
    assert all('delta' in r for r in out['groups'][0]['new_records'])


def test_observer_refuses_running_scheduler_without_creating_reports(tmp_path):
    import json
    m=load();state=tmp_path/'runs/r25b/execution/STATE.json';state.parent.mkdir(parents=True)
    state.write_text(json.dumps({'status':'running'}),encoding='utf-8')
    with pytest.raises(ValueError,match='incomplete'):m.observe('r25b',folder=tmp_path)
    assert list(tmp_path.glob('R25B_*'))==[]


@pytest.mark.parametrize('stage',['../r25b','r0','r25/other','r25b1'])
def test_stage_path_cannot_escape_or_invent_round(stage):
    m=load()
    with pytest.raises(ValueError,match='stage'):m.round_number(stage)
