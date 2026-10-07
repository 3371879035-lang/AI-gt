"""The blind worker, own-process/resource gates and export provenance."""
import ast,hashlib,json,subprocess,tempfile
from pathlib import Path
import numpy as np
from controller import start_allowed,grammar
ROOT=Path(__file__).resolve().parent
PYTHON='D:/python/python.exe'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    checks={};settings=dict(CPU_percent_start_limit=92.,free_RAM_start_min_GiB=3.)
    checks['resource_boundary']=start_allowed(92.,3.,settings)
    checks['busy_resource_rejected']=not start_allowed(92.01,4.,settings) and not start_allowed(50.,2.99,settings)
    checks['STOP_before_launch']=not start_allowed(10.,10.,settings,stopped=True)
    checks['finite_two_mechanisms_same_allocation']=len(grammar())==2 and all(c['max_layers']==64 and c['risk']=='smooth_absolute' for c in grammar())
    source=(ROOT/'controller.py').read_text(encoding='utf-8')
    checks['single_worker_private_identity_stop']=('len(active)<1' in source and 'if alive(ident)' in source and 'process_iter' not in source)
    rng=np.random.default_rng(913);x=rng.normal(size=(90,22));y=np.column_stack((400+4*x[:,0],120+5*x[:,1]))
    with tempfile.TemporaryDirectory(prefix='protocol_',dir=ROOT) as dirname:
        t=Path(dirname);data=t/'outer.npz';np.savez_compressed(data,fit_x=x[:70],fit_y=y[:70],fit_ids=np.arange(70),query_x=x[70:],query_ids=np.arange(70,90))
        out=t/'valid';cfg=grammar()[1];job=dict(id='tiny_outer',fold='tiny',stage='outer',config=cfg,seed=4,fixed_steps=2,sources={n:sha(ROOT/n) for n in ('rfr_model.py','legacy_rfr.py','worker.py')},data=str(data),data_sha256=sha(data),out=str(out))
        (t/'job.json').write_text(json.dumps(job),encoding='utf-8')
        p=subprocess.run([PYTHON,'-X','utf8','-B',str(ROOT/'worker.py'),'--job',str(t/'job.json')],capture_output=True,text=True)
        if p.returncode:raise AssertionError(p.stdout+p.stderr)
        r=json.loads((out/'RESULT.json').read_text(encoding='utf-8'))
        checks['blind_worker_save_load']=r['save_load_exact'] and r['query_labels_physically_absent']
        checks['actually_completed_depths']=r['completed_checkpoints']==[0,1,2]
        invalid=t/'invalid.npz';np.savez_compressed(invalid,fit_x=x[:70],fit_y=y[:70],fit_ids=np.arange(70),query_x=x[70:],query_ids=np.arange(70,90),query_y=y[70:])
        bad=dict(job,id='illegal',data=str(invalid),data_sha256=sha(invalid),out=str(t/'bad'));(t/'badjob.json').write_text(json.dumps(bad),encoding='utf-8')
        p=subprocess.run([PYTHON,'-X','utf8','-B',str(ROOT/'worker.py'),'--job',str(t/'badjob.json')],capture_output=True,text=True)
        checks['physical_query_truth_rejected']=p.returncode!=0 and 'Forbidden worker schema' in (t/'bad'/'FAILED.json').read_text(encoding='utf-8')
        from full_export import prepare
        inner=dict(r,stage='inner');(out/'RESULT.json').write_text(json.dumps(inner),encoding='utf-8')
        recipe=dict(config=cfg,fixed_layers=3,seed=4,model_source_sha256=sha(ROOT/'rfr_model.py'),source_inner_results=[dict(path=str(out/'RESULT.json'),sha256=sha(out/'RESULT.json'))])
        (t/'recipe.json').write_text(json.dumps(recipe),encoding='utf-8')
        class Args:pass
        args=Args();args.out=str(ROOT/'builds'/'invalid_protocol_must_not_create');args.recipe=str(t/'recipe.json');args.fit_data=str(data);args.query_data=str(data)
        try:prepare(args);checks['uncompleted_export_depth_rejected']=False
        except ValueError as e:checks['uncompleted_export_depth_rejected']='not actually completed' in str(e)
    for p in ROOT.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    checks['sources_parse']=True
    if not all(checks.values()):raise ValueError(checks)
    (ROOT/'PROTOCOL_TESTS.json').write_text(json.dumps(dict(passed=len(checks),checks=checks),indent=2)+'\n',encoding='utf-8');print(json.dumps(checks))
if __name__=='__main__':main()
