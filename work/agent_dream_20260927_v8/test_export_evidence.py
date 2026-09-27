"""Portable evidence contains predictions and aggregate arithmetic, no raw data."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

HERE=Path(__file__).resolve().parent

@pytest.fixture
def e():
    path=HERE/'export_evidence.py'
    assert path.exists(), 'portable evidence exporter missing'
    spec=importlib.util.spec_from_file_location('evidence_tested',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def fixture(e,tmp_path,status='completed'):
    repo=tmp_path/'repo';run=repo/'work'/'runs'/'trial';run.mkdir(parents=True)
    model=repo/'model.py';model.write_text('def predict(x):\n    return x\n')
    proposal=repo/'PROPOSAL.json';proposal.write_text(json.dumps({'hypothesis':'test shared errors','truth':[999], 'api_key':'SECRET'}))
    selection=repo/'SELECTION.json';selection.write_text(json.dumps({'selected_job_ids':['a']}))
    jobs=[dict(id='a',fold='dev0',seed=1,deployment='both',mechanism_control=None,recipe={'rank':1},hypothesis='test')]
    manifest=dict(repo=str(repo),selected_job_ids=['a'],input_sha256={str(model):e.sha(model)},
        selected_fit_job_count=1,prior_fit_jobs=0,max_fit_jobs=42,deadline='2026-09-28T01:00:00+08:00',
        spec={'jobs':jobs,'proposal_path':str(proposal),'selection_path':str(selection)})
    (run/'MANIFEST.json').write_text(json.dumps(manifest))
    y=np.array([[10.,20.],[11.,21.],[12.,22.],[13.,23.]])
    base=y+1.;pred=y+.5
    folder=run/'jobs'/'a';folder.mkdir(parents=True)
    result=dict(id='a',status=status,proposal=jobs[0],seconds=2.,manifest_sha256=e.sha(run/'MANIFEST.json'))
    if status=='completed':
        np.savez_compressed(folder/'prediction.npz',deployed=pred,raw=pred,train_predictions=y,valid=np.arange(4),train=np.arange(4,8))
        result['prediction_sha256']=e.sha(folder/'prediction.npz')
    (folder/'result.json').write_text(json.dumps(result))
    rows=[dict(id='a',fold='dev0',seed=1,status=status,deployment='both',mechanism_control=None,seconds=2.,
        result_sha256=e.sha(folder/'result.json'))]
    if status=='completed':
        rows[0].update(metrics=e.metric_from_stats(e.statistics(y,pred)),strong_metrics=e.metric_from_stats(e.statistics(y,base)),
            delta_strong=0.,delta_parent=None)
        rows[0]['delta_strong']=rows[0]['metrics']['score']-rows[0]['strong_metrics']['score']
    feedback=dict(rows=rows,fit_jobs_started=1,actual_inner_fits=0,actual_inner_fit_count_is_exact=False)
    (run/'FEEDBACK.json').write_text(json.dumps(feedback))
    bundle=dict(y=y,valid=np.arange(4),strong=base,protocol={'evidence_group':'group'})
    harness=SimpleNamespace(verify=lambda _:manifest,analyze=lambda _:feedback,load_baseline=lambda *args:bundle)
    return repo,run,harness


def test_export_and_portable_verify_without_validation_labels(e,tmp_path):
    repo,run,h=fixture(e,tmp_path);dest=tmp_path/'public'
    report=e.export_run(run,dest,harness=h)
    verified=e.verify_archive(dest)
    assert verified['completed_jobs']==1
    with np.load(dest/'predictions'/'a.npz',allow_pickle=False) as z:
        assert set(z.files)=={'deployed','raw','baseline'}
    documents=(dest/'documents'/'proposal.json').read_text()
    assert 'SECRET' not in documents and '999' not in documents
    assert not any(p.suffix in ('.csv','.pt','.pth','.ckpt') for p in dest.rglob('*'))
    assert (dest/'source'/'model.py').read_bytes()==(repo/'model.py').read_bytes()
    assert report['verification_scope']=='hashes_and_aggregate_score_arithmetic'
    output=subprocess.check_output([sys.executable,'-B',str(dest/'verify_evidence.py'),'verify','--output',str(dest)],cwd=tmp_path,text=True)
    assert json.loads(output)['completed_jobs']==1


def test_unfinished_run_rejected_before_destination_creation(e,tmp_path):
    _,run,h=fixture(e,tmp_path,status='running');dest=tmp_path/'public'
    with pytest.raises(ValueError,match='terminal'):
        e.export_run(run,dest,harness=h)
    assert not dest.exists()


def test_failed_job_never_gets_model_score(e,tmp_path):
    _,run,h=fixture(e,tmp_path,status='failed');dest=tmp_path/'public'
    e.export_run(run,dest,harness=h)
    data=json.loads((dest/'EVIDENCE.json').read_text())
    assert data['jobs'][0]['status']=='failed'
    assert 'statistics' not in data['jobs'][0]
    assert not (dest/'predictions'/'a.npz').exists()
    assert e.verify_archive(dest)['completed_jobs']==0


def test_prediction_tampering_rejected(e,tmp_path):
    _,run,h=fixture(e,tmp_path);dest=tmp_path/'public';e.export_run(run,dest,harness=h)
    path=dest/'predictions'/'a.npz';path.write_bytes(path.read_bytes()+b'tamper')
    with pytest.raises(ValueError,match='hash'):
        e.verify_archive(dest)


def test_hidden_labels_not_needed_for_score_arithmetic(e):
    result=e.metric_from_stats({'n':10,'absolute_error_sum':[2.,4.],'absolute_target_sum':[100.,200.]})
    assert result['score']==98.
    assert result['wmape_iron']==.02 and result['wmape_time']==.02


def test_unknown_extra_file_and_path_traversal_refused(e,tmp_path):
    _,run,h=fixture(e,tmp_path);dest=tmp_path/'public';e.export_run(run,dest,harness=h)
    (dest/'train.csv').write_text('private')
    with pytest.raises(ValueError,match='files'):
        e.verify_archive(dest)


def test_optional_policy_update_and_honest_absent_curve(e,tmp_path):
    _,run,h=fixture(e,tmp_path);dest=tmp_path/'public'
    update=tmp_path/'UPDATE.json';update.write_text(json.dumps({'version':2,'processed_ids':['a'],'secret':'hidden'}))
    report=e.export_run(run,dest,harness=h,policy_update=update)
    assert report['jobs'][0]['curves'] is None
    assert report['documents']['policy_update']['original_sha256']==e.sha(update)
    assert 'hidden' not in (dest/'documents'/'policy_update.json').read_text()


def test_source_receipt_consistency_checked_even_with_rehashed_index(e,tmp_path):
    _,run,h=fixture(e,tmp_path);dest=tmp_path/'public';e.export_run(run,dest,harness=h)
    path=dest/'EVIDENCE.json';report=json.loads(path.read_text());report['source_files']['model.py']='0'*64
    path.write_text(json.dumps(report))
    index=dest/'HASH_MANIFEST.json';manifest=json.loads(index.read_text());manifest['files']['EVIDENCE.json']=e.sha(path)
    index.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='source'):
        e.verify_archive(dest)
