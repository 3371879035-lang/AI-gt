import importlib.util
import json
from pathlib import Path
import sys
import types
import zipfile
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('night_export_under_test',Path(__file__).with_name('export_finalists.py'))
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)

def test_process_lock_excludes_duplicate_and_releases(tmp_path):
    path=tmp_path/'lock'
    with e.process_lock(path):
        with pytest.raises(RuntimeError):
            with e.process_lock(path):pass
    with e.process_lock(path):pass

def test_metadata_arrays_separated_and_nested_rejected():
    j,a=e.split_metadata(dict(a=np.ones((3,2)),inner={'curve':[1.,2.]},n=np.int64(3)))
    assert 'a' not in j and 'learner_a' in a and j['n']==3
    json.dumps(j,allow_nan=False)
    with pytest.raises(ValueError):e.split_metadata(dict(inner={'bad':np.ones(2)}))
    with pytest.raises(ValueError):e.split_metadata(dict(bad=float('nan')))

def test_eligibility_uses_frozen_mean_prediction_delta_not_average_scores():
    members=[dict(id='a',seed=260929),dict(id='b',seed=260930)]
    summary=dict(finalists_sha256=e.FINALISTS_SHA,aggregation_frozen_before_confirmation=True,
                 results=[dict(finalist='candidate',members=members,mean_delta=.02,export_eligible=True)])
    matching=[dict(**m,outcome={'delta_score':-.01}) for m in members]
    assert e.validate_aggregate(summary,'candidate',matching)['mean_delta']==.02
    summary['results'][0]['mean_delta']=-.01
    with pytest.raises(ValueError):e.validate_aggregate(summary,'candidate',matching)

def test_csv_zip_exact_members_order_decimals_and_positive(tmp_path):
    ids=[f'T{i}' for i in range(322)];pred=np.column_stack([np.ones(322)*12.12345678901,np.ones(322)*.12345678901])
    payload=e.csv_bytes(ids,pred);path=tmp_path/'submission.zip'
    with zipfile.ZipFile(path,'w') as z:z.writestr('result.csv',payload)
    result=e.verify_zip(path,ids,payload);assert result['rows']==322
    assert payload.decode().splitlines()[1]=='T0,12.1234567890,0.1234567890'
    with pytest.raises(ValueError):e.verify_zip(path,ids[::-1],payload)
    with zipfile.ZipFile(path,'a') as z:z.writestr('model.txt','bad')
    with pytest.raises(ValueError):e.verify_zip(path,ids,payload)
    pred[0,0]=np.nan
    with pytest.raises(ValueError):e.csv_bytes(ids,pred)
    with pytest.raises(ValueError):e.csv_bytes(['same']*322,np.ones((322,2)))

@pytest.fixture
def fake_export(tmp_path,monkeypatch):
    here=tmp_path/'delivery';data=tmp_path/'data';data.mkdir()
    (data/'test_samples.csv').write_text('sample_id,spout_no\nT0,1\nT1,2\nT2,1\n',encoding='utf8')
    watched=tmp_path/'frozen.txt';watched.write_text('frozen',encoding='utf8')
    locked=dict(finalist=dict(id='candidate',recipe={'family':'test'}),seeds=[260929,260930],watched_hashes={str(watched):e.sha(watched)},official_score=None)
    monkeypatch.setattr(e,'HERE',here);monkeypatch.setattr(e,'DATA',data);monkeypatch.setattr(e,'N_TEST',3)
    monkeypatch.setattr(e,'contract',lambda name: locked if name=='candidate' else (_ for _ in ()).throw(ValueError('unknown')))
    calls=[]
    def load():return np.ones((48,2)),np.ones((48,2))*100,np.ones((3,2)),np.array(['T0','T1','T2']),['a','b']
    def fit(recipe,x,y,xe,seed,feature_names):
        calls.append(seed)
        assert len(x)==48 and len(y)==48 and len(xe)==3
        pred=np.ones((3,2))*(10 if seed==260929 else 20)
        return pred,dict(train_predictions=np.ones_like(y),inner={'best_epochs':3},evaluation_labels_used=False)
    monkeypatch.setattr(e,'load_data',load);monkeypatch.setitem(sys.modules,'complementarity',types.SimpleNamespace(fit_predict=fit))
    return here,watched,locked,calls

def test_workers_idempotent_assemble_exact_frozen_seed_mean(fake_export):
    here,_,_,calls=fake_export
    e.worker('candidate',260929);e.worker('candidate',260930)
    e.write(here/'runs/candidate/260929/status.json',dict(status='running',pid=123))
    assert e.worker('candidate',260929)['reused'] and calls==[260929,260930]
    status=e.read(here/'runs/candidate/260929/status.json');assert status['status']=='completed' and status['peak_rss_bytes']>0
    with np.load(here/'runs/candidate/260929/prediction.npz',allow_pickle=False) as data:assert 'learner_train_predictions' in data
    result=e.assemble('candidate');assert result['rows']==3
    rows=(here/'submissions/candidate/result.csv').read_text().splitlines()
    assert rows[1]=='T0,15.0000000000,15.0000000000'
    report=e.read(here/'submissions/candidate/EXPORT.json')
    assert report['official_score'] is None and not report['model_weights_saved']
    assert e.assemble('candidate')['reused']

def test_unregistered_seed_and_missing_member_block(fake_export):
    with pytest.raises(ValueError):e.worker('candidate',1)
    e.worker('candidate',260929)
    with pytest.raises(FileNotFoundError):e.assemble('candidate')

def test_artifact_tamper_prevents_assembly(fake_export):
    here,_,_,_=fake_export
    e.worker('candidate',260929);e.worker('candidate',260930)
    path=here/'runs/candidate/260929/prediction.npz';path.write_bytes(path.read_bytes()+b'altered')
    with pytest.raises(ValueError,match='changed'):e.assemble('candidate')

def test_copied_seed_artifacts_cannot_impersonate_other_seed(fake_export):
    here,_,_,_=fake_export
    e.worker('candidate',260929);e.worker('candidate',260930)
    one=here/'runs/candidate/260929';two=here/'runs/candidate/260930'
    for name in ('prediction.npz','metadata.json','DONE.json'):(two/name).write_bytes((one/name).read_bytes())
    with pytest.raises(ValueError,match='identity'):e.assemble('candidate')

def test_input_mutation_during_training_writes_failure(fake_export,monkeypatch):
    here,watched,_,_=fake_export
    def fit(*args,**kwargs):
        watched.write_text('changed',encoding='utf8')
        return np.ones((3,2)),{}
    monkeypatch.setitem(sys.modules,'complementarity',types.SimpleNamespace(fit_predict=fit))
    with pytest.raises(ValueError,match='changed'):e.worker('candidate',260929)
    path=here/'runs/candidate/260929'
    assert e.read(path/'status.json')['status']=='failed' and (path/'ERROR.json').exists() and not (path/'DONE.json').exists()

def test_duplicate_worker_lock_preserves_running_status(fake_export):
    here,_,_,calls=fake_export
    directory=here/'runs/candidate/260929'
    with e.process_lock(directory/'process.lock'):
        e.write(directory/'status.json',dict(status='running',pid=123))
        with pytest.raises(RuntimeError):e.worker('candidate',260929)
        assert e.read(directory/'status.json')==dict(status='running',pid=123)
    assert calls==[]
