import sys, pathlib, zipfile, io, json
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))

def mod():
    import importlib
    assert importlib.util.find_spec('v2io') is not None, 'v2io implementation absent'
    return importlib.import_module('v2io')

def test_metric_arithmetic():
    m=mod(); y=np.array([[100.,10.],[200.,20.]]);p=np.array([[90.,11.],[180.,22.]])
    assert m.metrics(y,p)['score']==pytest.approx(90.)

def test_new_version_selection():
    m=mod();p=pathlib.Path(__file__).resolve().parents[1]
    sources=json.loads((p/'docs/input_paths.json').read_text())
    tr,te,manifest=m.load_v2(sources['train'],sources['test'])
    assert len(tr)==2754 and len(te)==322
    assert tr.sample_id.str.startswith('R2S2_TRAIN_').all()
    assert te.sample_id.str.startswith('R2S2_TEST_').all()
    assert any('test_samples(1).csv' in v['member'] for v in manifest['chosen'].values())

def test_output_contract(tmp_path):
    m=mod();ids=['R2S2_TEST_A','R2S2_TEST_B'];p=np.array([[10.,2.],[11.,3.]])
    out=tmp_path/'x.zip';m.export(ids,p,out)
    with zipfile.ZipFile(out) as z:
        assert z.namelist()==['result.csv'];d=pd.read_csv(io.BytesIO(z.read('result.csv')))
    assert d.sample_id.tolist()==ids
    with pytest.raises(ValueError):m.export(['R2S_TEST_A'],p[:1],tmp_path/'bad.zip')
    with pytest.raises(ValueError):m.export([ids[0]]*2,p,tmp_path/'dup.zip')
    with pytest.raises(FileExistsError):m.export(ids,p,out)

def test_reject_nonfinite():
    m=mod()
    with pytest.raises(ValueError):m.metrics(np.ones((2,2)),np.full((2,2),np.nan))
