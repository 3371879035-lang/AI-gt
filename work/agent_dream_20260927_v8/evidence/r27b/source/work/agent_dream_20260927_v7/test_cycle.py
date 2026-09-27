import importlib.util
import json
from pathlib import Path
import pytest


def module():
    p=Path(__file__).with_name('cycle.py');s=importlib.util.spec_from_file_location('cycle',p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def decision(run):
    return dict(question='New relation',operations=['mechanism'],run_dirs=[str(run)],
                feedback_paths=[str(run/'FEEDBACK.json')])


def complete(c, run):
    source=run/'source.py';source.parent.mkdir(parents=True,exist_ok=True);source.write_text('frozen')
    job=dict(id='candidate',kind='candidate',evidence_group='group',frozen_at='2026-01-01T00:00:00+00:00')
    ref=dict(id='ref',kind='reference',evidence_group='group',frozen_at=job['frozen_at'])
    batch=dict(jobs=[ref,job],evidence_group='group',source_hashes={str(source):c.sha(source)})
    save(run/'BATCH.json',batch)
    save(run/'PROTOCOL.json',dict(evidence_group='group',inputs={str(source):c.sha(source)},
                                confirmation_used=False,test_labels_used=False))
    plan=run/'PLAN.json'
    save(plan,dict(plans=[dict(job_provenance=[dict(batch_path=str(run/'BATCH.json'),frozen_job_id=j['id']) for j in batch['jobs']])]))
    selected=dict(job_ids=['ref','candidate'],batch_sha256=c.sha(run/'BATCH.json'),plan_sha256=c.sha(plan))
    save(run/'SELECTED_JOBS.json',selected)
    for item in batch['jobs']:
        folder=run/'jobs'/item['id'];folder.mkdir(parents=True)
        prediction=folder/'prediction.npz';prediction.write_bytes(b'prediction')
        save(folder/'result.json',dict(id=item['id'],status='completed',proposal=item,
             evidence_group='group',prediction_sha256=c.sha(prediction),completed_at=c.now()))
    fb=dict(status='completed',created_at=c.now(),evidence_group='group',
            batch_sha256=c.sha(run/'BATCH.json'),protocol_sha256=c.sha(run/'PROTOCOL.json'),
            selection_sha256=c.sha(run/'SELECTED_JOBS.json'),plan_path=str(plan),plan_sha256=c.sha(plan),
            rows=[dict(id='candidate',status='completed')])
    save(run/'FEEDBACK.json',fb)
    return run/'FEEDBACK.json'


def setup(tmp_path):
    c=module();folder=tmp_path/'cycle';run=tmp_path/'run';c.start(folder)
    c.propose(folder,'r23',decision(run),{})
    return c,folder,run


def test_no_second_generation_without_completed_feedback(tmp_path):
    c,folder,run=setup(tmp_path)
    with pytest.raises(ValueError):c.propose(folder,'r24',decision(tmp_path/'r24'),{})
    save(run/'FEEDBACK.json',{'status':'running'})
    with pytest.raises(ValueError):c.observe(folder,'r23',[run/'FEEDBACK.json'],dict(findings='Not done',next_question='Unanswered'))


def test_feedback_gate_and_budget(tmp_path):
    c,folder,run=setup(tmp_path);f=complete(c,run)
    h=c.observe(folder,'r23',[f],dict(findings='Negative',next_question='Repair'))
    run2=tmp_path/'r24';c.propose(folder,'r24',decision(run2),h)
    f2=complete(c,run2);h2=c.observe(folder,'r24',[f2],dict(findings='Negative',next_question='Stop'))
    with pytest.raises(ValueError):c.propose(folder,'r25',decision(tmp_path/'r25'),h2)


def test_unrelated_old_feedback_rejected(tmp_path):
    c,folder,run=setup(tmp_path)
    f=tmp_path/'other'/'FEEDBACK.json';save(f,dict(status='completed',created_at='2000-01-01T00:00:00+00:00'))
    with pytest.raises(ValueError):c.observe(folder,'r23',[f],dict(findings='Old',next_question='Reuse'))


@pytest.mark.parametrize('target',['contract','proposal','prediction','reference_prediction','source','selection','observation'])
def test_bindings_reject_mutation(tmp_path,target):
    c,folder,run=setup(tmp_path);f=complete(c,run)
    h=c.observe(folder,'r23',[f],dict(findings='Negative',next_question='Repair'))
    targets=dict(contract=folder/'CYCLE.json',proposal=folder/'PROPOSAL_01_r23.json',
        prediction=run/'jobs/candidate/prediction.npz',reference_prediction=run/'jobs/ref/prediction.npz',
        source=run/'source.py',selection=run/'SELECTED_JOBS.json',observation=folder/'OBSERVED_r23.json')
    path=targets[target]
    if target=='contract':
        data=c.read(path);data['max_batches']=3;save(path,data)
    elif target=='proposal':
        data=c.read(path);data['decision']['question']='changed';save(path,data)
    elif target=='observation':
        data=c.read(path);data['proposal_sha256']='0'*64;save(path,data)
    else:path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError):c.propose(folder,'r24',decision(tmp_path/'r24'),h)


def test_preexisting_feedback_cannot_be_proposed(tmp_path):
    c=module();c.start(tmp_path/'cycle');run=tmp_path/'run';save(run/'FEEDBACK.json',{'status':'completed'})
    with pytest.raises(ValueError):c.propose(tmp_path/'cycle','r23',decision(run),{})


@pytest.mark.parametrize('field',['confirmation_used','uses_confirmation','test_labels_used'])
def test_prohibited_feedback_rejected(tmp_path,field):
    c,folder,run=setup(tmp_path);f=complete(c,run);data=c.read(f);data[field]=True;save(f,data)
    with pytest.raises(ValueError):c.observe(folder,'r23',[f],dict(findings='Bad',next_question='Stop'))


def test_old_timestamp_rejected(tmp_path):
    c,folder,run=setup(tmp_path);f=complete(c,run);data=c.read(f)
    data['created_at']='2000-01-01T00:00:00+00:00';save(f,data)
    with pytest.raises(ValueError):c.observe(folder,'r23',[f],dict(findings='Old',next_question='Stop'))


def test_changed_plan_membership_rejected_even_when_rehashed(tmp_path):
    c,folder,run=setup(tmp_path);f=complete(c,run)
    plan=run/'PLAN.json';data=c.read(plan);data['plans'][0]['job_provenance']=[];save(plan,data)
    selected=run/'SELECTED_JOBS.json';data=c.read(selected);data['plan_sha256']=c.sha(plan);save(selected,data)
    data=c.read(f);data['plan_sha256']=c.sha(plan);data['selection_sha256']=c.sha(selected);save(f,data)
    with pytest.raises(ValueError):c.observe(folder,'r23',[f],dict(findings='Bad plan',next_question='Stop'))


def test_second_proposal_cannot_predate_previous_observation(tmp_path):
    c,folder,run=setup(tmp_path);f=complete(c,run)
    h=c.observe(folder,'r23',[f],dict(findings='Negative',next_question='Repair'))
    c.propose(folder,'r24',decision(tmp_path/'r24'),h)
    p=folder/'PROPOSAL_02_r24.json';data=c.read(p)
    data['created_at']=c.read(folder/'PROPOSAL_01_r23.json')['created_at'];save(p,data)
    with pytest.raises(ValueError):c.validate(folder)
