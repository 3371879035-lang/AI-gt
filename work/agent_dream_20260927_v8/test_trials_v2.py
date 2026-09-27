"""Behavioral guards for bounded, selected-only structural experiments."""
import importlib.util
import json
from pathlib import Path
import hashlib
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

PATH = Path(__file__).with_name('trials_v2.py')
TEST_DEADLINE = (datetime.now(timezone.utc)+timedelta(days=1)).isoformat()


def api():
    assert PATH.exists(), 'The bounded trial harness has not been implemented'
    spec = importlib.util.spec_from_file_location('_v8_trials_test', PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # The production deadline is a one-off contract; fixtures must stay reusable.
    module.DEADLINE = TEST_DEADLINE
    return module


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path):
    """Real tiny data, real saved references and a six-argument candidate."""
    repo = tmp_path / 'repo'
    base = repo / 'work/v20y_final_20260926'
    base.mkdir(parents=True)
    (base / 'core.py').write_text("import pandas as pd\nALL_FEATURES=['x']\ndef read_train(d):\n return pd.read_csv(d/'train_samples.csv')\n", encoding='utf-8')
    data = base / 'data'
    data.mkdir()
    (data / 'train_samples.csv').write_text('x,tap_iron,tap_time_len\n1,10,20\n2,12,22\n3,999,999\n', encoding='utf-8')
    model = repo / 'model.py'
    model.write_text("import numpy as np\ndef fit_predict(recipe,Xtrain,ytrain,Xeval,seed,feature_names):\n assert ytrain.max()<100, 'evaluation labels leaked'\n assert list(feature_names)==['x']\n p=np.tile(ytrain.mean(0),(len(Xeval),1))\n return p,dict(train_predictions=np.tile(ytrain.mean(0),(len(Xtrain),1)),actual_fit_count=1)\n", encoding='utf-8')
    run = repo / 'work/structural_dream_20260927_r24_relation_control/runs/dev0'
    run.mkdir(parents=True)
    mdv2 = repo / 'mdv2.npz'
    np.savez(mdv2, train=[0, 1], valid=[2], pred=[[90., 80.]])
    protocol = dict(fold=dict(fold='dev0', train=[0,1], valid=[2], path=str(mdv2), sha256=sha(mdv2), source_prediction=str(mdv2),source_sha256=sha(mdv2)), inputs={'work/v20y_final_20260926/data/train_samples.csv':sha(data/'train_samples.csv')}, evidence_group='tiny', baseline_expert_seeds=[260927,260928], test_labels_used=False, confirmation_used=False)
    jobs=[]
    for seed, value in ((260927,40.),(260928,60.)):
        job=dict(id=f'champion_expert_{seed}',seed=seed,kind='reference',recipe={})
        jobs.append(job)
        folder=run/'jobs'/job['id'];folder.mkdir(parents=True)
        np.savez(folder/'prediction.npz',train=[0,1],valid=[2],raw=[[70.,value]])
        write(folder/'result.json',dict(id=job['id'],proposal=job,status='completed',evidence_group='tiny',prediction_sha256=sha(folder/'prediction.npz')))
    write(run/'PROTOCOL.json',protocol);write(run/'BATCH.json',dict(jobs=jobs,source_hashes={}))
    proposal=repo/'PROPOSAL.json';write(proposal,dict(question='Test matched structural changes',official_score=None))
    selection=repo/'SELECTION.json';write(selection,dict(selected_job_ids=['candidate'],policy_output_sha256='a'*64))
    control=dict(id='control',module_path=str(model),source_paths=[str(model)],recipe={},seed=3,fold='dev0',deployment='time',mechanism_control=None,hypothesis='Matched control')
    candidate={**control,'id':'candidate','mechanism_control':'control','hypothesis':'One structural repair'}
    deferred={**control,'id':'deferred'}
    spec=dict(id='tiny',output_dir=str(repo/'trial'),proposal_path=str(proposal),selection_path=str(selection),jobs=[control,candidate,deferred],max_fits=42,prior_fit_jobs=0,deadline=TEST_DEADLINE)
    path=repo/'SPEC.json';write(path,spec)
    return repo,path,spec


def test_fixed_half_deployment_preserves_iron_and_does_not_reblend_product():
    t=api();mdv2=np.array([[10.,20.]]);strong=np.array([[10.,40.]]);raw=np.array([[99.,100.]])
    assert t.deploy(raw,strong,mdv2,'time').tolist()==[[10.,60.]]
    assert t.deploy(raw,strong,mdv2,'full_time').tolist()==[[10.,100.]]
    assert t.deploy(raw,strong,mdv2,'iron').tolist()==[[99.,40.]]
    assert t.deploy(raw,strong,mdv2,'both').tolist()==[[99.,100.]]


def test_selected_dependency_closure_excludes_deferred_jobs():
    t=api();jobs=[dict(id='c',fold='dev0',seed=7,deployment='time',mechanism_control='p'),dict(id='p',fold='dev0',seed=7,deployment='time',mechanism_control=None),dict(id='d')]
    assert [x['id'] for x in t.selected_jobs(jobs,['c'])]==['p','c']
    jobs[1]['seed']=8
    with pytest.raises(ValueError,match='context'):
        t.selected_jobs(jobs,['c'])


def test_reference_authentication_and_exact_product_mean(tmp_path):
    t=api();repo,_,_=fixture(tmp_path)
    bundle=t.load_baseline(repo,'dev0')
    assert bundle['strong'].tolist()==[[90.,65.]]
    assert bundle['train'].tolist()==[0,1]
    path=repo/'work/structural_dream_20260927_r24_relation_control/runs/dev0/jobs/champion_expert_260927/prediction.npz'
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):
        t.load_baseline(repo,'dev0')


def test_freeze_snapshots_selection_without_creating_job_directories(tmp_path):
    t=api();repo,path,spec=fixture(tmp_path);manifest=t.freeze(path,repo=repo)
    run=Path(spec['output_dir'])
    assert manifest['selected_job_ids']==['control','candidate']
    assert not (run/'jobs').exists()
    assert list((run/'snapshots').rglob('*'))
    assert t.verify(run)['spec']['jobs']==spec['jobs']
    (repo/'model.py').write_text('changed',encoding='utf-8')
    with pytest.raises(ValueError,match='changed'):
        t.verify(run)


@pytest.mark.parametrize('change', ['unselected','budget','duplicate','unknown_adapter'])
def test_invalid_freeze_leaves_no_output(tmp_path,change):
    t=api();repo,path,spec=fixture(tmp_path)
    if change=='unselected':write(repo/'SELECTION.json',dict(selected_job_ids=['absent']))
    if change=='budget':spec['prior_fit_jobs']=41
    if change=='duplicate':spec['jobs'].append(spec['jobs'][0])
    if change=='unknown_adapter':spec['jobs'][1]['transport_adapter']='undeclared'
    write(path,spec)
    with pytest.raises(ValueError):t.freeze(path,repo=repo)
    assert not Path(spec['output_dir']).exists()


def test_worker_does_not_receive_evaluation_labels_and_refuses_reexecution(tmp_path):
    t=api();repo,path,spec=fixture(tmp_path);t.freeze(path,repo=repo);run=Path(spec['output_dir'])
    result=t.worker(run,'control')
    assert result['status']=='completed'
    assert result['actual_fit_count']==1
    with np.load(run/'jobs/control/prediction.npz') as saved:
        assert saved['raw'].tolist()==[[11.,21.]]
        assert saved['deployed'].tolist()==[[90.,50.5]]
    with pytest.raises(FileExistsError):t.worker(run,'control')
    with pytest.raises(ValueError,match='selected'):t.worker(run,'deferred')
    assert not (run/'jobs/deferred').exists()


def test_analysis_uses_matched_control_and_authenticates_saved_prediction(tmp_path):
    t=api();repo,path,spec=fixture(tmp_path);t.freeze(path,repo=repo);run=Path(spec['output_dir'])
    t.worker(run,'control');t.worker(run,'candidate')
    result=t.analyze(run)
    candidate=next(x for x in result['rows'] if x['id']=='candidate')
    assert candidate['delta_parent']==0.
    assert candidate['gap_basis']=='raw active target fitted versus evaluation WMAPE'
    pred=run/'jobs/candidate/prediction.npz';pred.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):t.analyze(run)


def test_model_failure_is_recorded_and_not_scored(tmp_path):
    t=api();repo,path,spec=fixture(tmp_path)
    (repo/'model.py').write_text("def fit_predict(*args,**kwargs):\n raise RuntimeError('deliberate model failure')\n",encoding='utf-8')
    t.freeze(path,repo=repo);run=Path(spec['output_dir']);result=t.worker(run,'control')
    assert result['status']=='failed'
    assert 'deliberate model failure' in result['error']
    report=t.analyze(run)
    assert next(x for x in report['rows'] if x['id']=='control')['status']=='failed'
    assert all('delta_strong' not in x for x in report['rows'])


def test_expired_deadline_and_changed_selection_block_before_job_directories(tmp_path):
    t=api();repo,path,spec=fixture(tmp_path)
    spec['deadline']='2000-01-01T00:00:00+00:00';write(path,spec)
    with pytest.raises(ValueError,match='deadline'):t.freeze(path,repo=repo)
    assert not Path(spec['output_dir']).exists()
    spec['deadline']=t.DEADLINE;write(path,spec);t.freeze(path,repo=repo)
    write(repo/'SELECTION.json',dict(selected_job_ids=['deferred']))
    with pytest.raises(ValueError,match='changed'):t.worker(spec['output_dir'],'candidate')
    assert not (Path(spec['output_dir'])/'jobs').exists()


def test_analysis_does_not_trust_tampered_raw_score(tmp_path):
    t=api();repo,path,spec=fixture(tmp_path);t.freeze(path,repo=repo);run=Path(spec['output_dir'])
    t.worker(run,'control');result=read_json(run/'jobs/control/result.json')
    result['raw_metrics']['score']+=1
    write(run/'jobs/control/result.json',result)
    with pytest.raises(ValueError,match='raw metric'):t.analyze(run)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def test_unselected_model_source_is_also_frozen(tmp_path):
    t=api();repo,path,spec=fixture(tmp_path)
    alternate=repo/'unused.py';alternate.write_text('value=1',encoding='utf-8')
    spec['jobs'][2]['module_path']=str(alternate);spec['jobs'][2]['source_paths']=[str(alternate)];write(path,spec)
    t.freeze(path,repo=repo);alternate.write_text('value=2',encoding='utf-8')
    with pytest.raises(ValueError,match='changed'):t.verify(spec['output_dir'])


def test_scheduler_failure_is_exposed_without_fabricating_model_score(tmp_path):
    t=api();repo,path,spec=fixture(tmp_path);t.freeze(path,repo=repo);run=Path(spec['output_dir'])
    write(run/'execution/jobs/control/RESULT.json',dict(id='control',status='timed_out',started_at=1,elapsed_seconds=3,error='scheduler timeout'))
    report=t.analyze(run)
    row=next(x for x in report['rows'] if x['id']=='control')
    assert row['status']=='timed_out'
    assert 'delta_strong' not in row
    assert report['fit_jobs_started']==1


def test_worker_preserves_metadata_arrays_and_records_exact_base_match(tmp_path):
    t=api();repo,path,spec=fixture(tmp_path)
    (repo/'model.py').write_text("import numpy as np\ndef fit_predict(recipe,Xtrain,ytrain,Xeval,seed,feature_names):\n return np.array([[11.,21.]]),dict(train_predictions=np.tile([11.,21.],(len(Xtrain),1)),base_eval_predictions=np.array([[90.,65.]]),base_train_predictions=np.tile([91.,66.],(len(Xtrain),1)),correction_basis=np.array([[1.,2.]]))\n",encoding='utf-8')
    t.freeze(path,repo=repo);run=Path(spec['output_dir']);result=t.worker(run,'control')
    assert result['status']=='completed'
    assert result['baseline_match_max_abs']==0.
    with np.load(run/'jobs/control/prediction.npz') as arrays:
        assert arrays['base_eval_predictions'].tolist()==[[90.,65.]]
        assert arrays['base_train_predictions'].tolist()==[[91.,66.],[91.,66.]]
        assert arrays['correction_basis'].tolist()==[[1.,2.]]


@pytest.mark.parametrize('meta', ["base_eval_predictions=np.array([[90.,65.00001]])", "base_eval_predictions=np.array([[90.,65.],[90.,65.]])", "raw=np.array([[1.,2.]])"])
def test_worker_rejects_baseline_drift_shape_or_reserved_array_collision(tmp_path,meta):
    t=api();repo,path,spec=fixture(tmp_path)
    (repo/'model.py').write_text("import numpy as np\ndef fit_predict(recipe,Xtrain,ytrain,Xeval,seed,feature_names):\n return np.array([[11.,21.]]),dict(train_predictions=np.tile([11.,21.],(len(Xtrain),1)),"+meta+")\n",encoding='utf-8')
    t.freeze(path,repo=repo);run=Path(spec['output_dir']);result=t.worker(run,'control')
    assert result['status']=='failed'
    assert 'deployed_metrics' not in result
    assert not (run/'jobs/control/prediction.npz').exists()
    assert 'baseline' in result['error'].lower() or 'reserved' in result['error'].lower()


def test_real_torch_virtual_modules_are_not_local_sources(tmp_path):
    import torch
    t=api()
    assert t.runtime_sources({'torch.ops':torch.ops,'torch.classes':torch.classes},tmp_path,{})==[]


def test_real_unfrozen_local_module_is_rejected_even_with_virtual_name(tmp_path):
    from types import SimpleNamespace
    t=api();path=tmp_path/'_ops.py';path.write_text('value=1',encoding='utf-8')
    with pytest.raises(ValueError,match='Unfrozen'):
        t.runtime_sources({'torch.ops':SimpleNamespace(__file__=str(path),__spec__=None)},tmp_path,{})
    with pytest.raises(ValueError,match='Unfrozen'):
        t.runtime_sources({'unknown':SimpleNamespace(__file__=str(path),__spec__=None)},tmp_path,{})


def test_proposal_feedback_is_verified_and_snapshotted(tmp_path):
    t=api();repo,path,spec=fixture(tmp_path);evidence=repo/'diagnosis.json';write(evidence,dict(value=3))
    write(repo/'PROPOSAL.json',dict(question='Bound diagnosis',feedback_inputs={'diagnosis.json':sha(evidence)}))
    manifest=t.freeze(path,repo=repo)
    assert str(evidence) in manifest['input_sha256']
    write(evidence,dict(value=4))
    with pytest.raises(ValueError,match='changed'):t.verify(spec['output_dir'])


def test_mismatched_proposal_feedback_is_refused_before_freeze(tmp_path):
    t=api();repo,path,spec=fixture(tmp_path);evidence=repo/'diagnosis.json';write(evidence,dict(value=3))
    write(repo/'PROPOSAL.json',dict(question='Bound diagnosis',feedback_inputs={'diagnosis.json':'0'*64}))
    with pytest.raises(ValueError,match='changed'):t.freeze(path,repo=repo)
    assert not Path(spec['output_dir']).exists()


def test_inner_fit_aggregation_retains_lower_bound_and_unknown_semantics(tmp_path):
    t=api();repo,path,spec=fixture(tmp_path)
    (repo/'model.py').write_text("import numpy as np\ndef fit_predict(recipe,Xtrain,ytrain,Xeval,seed,feature_names):\n return np.array([[11.,21.]]),dict(train_predictions=np.tile([11.,21.],(len(Xtrain),1)),actual_fit_count=5,actual_fit_count_is_lower_bound=True)\n",encoding='utf-8')
    t.freeze(path,repo=repo);run=Path(spec['output_dir']);t.worker(run,'control')
    report=t.analyze(run)
    assert report['actual_inner_fits']==5
    assert report['actual_inner_fit_count_is_exact'] is False
    assert report['actual_inner_fit_count_lower_bound_jobs']==['control']
