from pathlib import Path
import importlib.util
import numpy as np
import pytest
HERE=Path(__file__).resolve().parent

def load(name):
    s=importlib.util.spec_from_file_location('_test_'+name,HERE/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def test_declared_target_deployment():
    r=load('research');raw=np.array([[30.,40.]]);champ=np.array([[10.,20.]]);md=np.array([[12.,22.]])
    np.testing.assert_array_equal(r.deploy(raw,champ,md,'time'),[[10.,31.]])
    np.testing.assert_array_equal(r.deploy(raw,champ,md,'both'),raw)

def test_router_scope_rejection():
    with pytest.raises(ValueError):load('neural').validate_recipe(dict(family='max_affine',target_scope='time'))

def test_selection_requires_exact_plan_closure():
    r=load('research');batch={'jobs':[dict(id='base',kind='reference'),dict(id='chosen'),dict(id='deferred')]}
    plan={'plans':[{'job_provenance':[{'batch_path':'batch','frozen_job_id':x} for x in ['base','chosen']]}]}
    assert len(r.selected_jobs(batch,{'job_ids':['base','chosen']},plan,'batch'))==2
    with pytest.raises(ValueError):r.selected_jobs(batch,{'job_ids':['base','chosen','deferred']},plan,'batch')

def test_worker_refuses_deferred_before_creating_output(tmp_path,monkeypatch):
    r=load('research');monkeypatch.setattr(r,'RUN',tmp_path/'runs/dev0')
    batch={'jobs':[dict(id='base',kind='reference'),dict(id='deferred')]}
    plan={'plans':[{'job_provenance':[{'batch_path':r.RUN.joinpath('BATCH.json').as_posix(),'frozen_job_id':'base'}]}]}
    monkeypatch.setattr(r,'REPO',Path(tmp_path.anchor))
    # Use the real closure matcher with batch keys relative to the same repository.
    plan['plans'][0]['job_provenance'][0]['batch_path']=r.RUN.joinpath('BATCH.json').relative_to(r.REPO).as_posix()
    monkeypatch.setattr(r,'sha',lambda p:'digest')
    def read(p):
        n=Path(p).name
        return {'id':'deferred'} if n=='job.json' else batch if n=='BATCH.json' else {'job_ids':['base'],'batch_sha256':'digest','plan_sha256':'digest'} if n=='SELECTED_JOBS.json' else plan
    monkeypatch.setattr(r,'read',read)
    with pytest.raises(ValueError,match='not admitted'):r.worker(tmp_path/'job.json')
    assert not (r.RUN/'jobs').exists()
