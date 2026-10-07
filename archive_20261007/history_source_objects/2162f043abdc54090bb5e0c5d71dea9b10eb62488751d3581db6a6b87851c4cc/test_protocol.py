"""Worker isolation, deeper-prefix and export-depth evidence checks."""
import ast,hashlib,json,pickle,subprocess,tempfile
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from controller import deepen_rule,start_allowed
from rfr_model import RFRModel
ROOT=Path(__file__).resolve().parent
PYTHON='D:/python/python.exe'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    checks={}
    settings=dict(CPU_percent_start_limit=92.,free_RAM_start_min_GiB=3.)
    checks['resource_start_boundary']=start_allowed(92.,3.,settings)
    checks['resource_reject_busy_CPU']=not start_allowed(92.01,4.,settings)
    checks['resource_reject_low_RAM']=not start_allowed(50.,2.99,settings)
    checks['resource_STOP_before_start']=not start_allowed(10.,10.,settings,stopped=True)
    row=dict(config=dict(mechanism='representation'),steps=64)
    good=[dict(step=i,selection=dict(score=i),training=dict(score=2*i)) for i in range(65)]
    checks['deepen_active_late_curve']=deepen_rule(row,good)
    plateau=[dict(step=i,selection=dict(score=min(i,50)),training=dict(score=2*i)) for i in range(65)]
    checks['reject_plateau_depth']=not deepen_rule(row,plateau)
    checks['reject_early_best_depth']=not deepen_rule(dict(row,steps=20),good)
    checks['reject_fixed_representation_depth']=not deepen_rule(dict(config=dict(mechanism='fixed'),steps=64),good)
    rng=np.random.default_rng(912);x=rng.normal(size=(90,22));y=np.column_stack((400+4*x[:,0],120+5*x[:,1]))
    a=RFRModel(dict(width=32,random_features=40,max_layers=4));h=a.fit(x[:70],y[:70],selection=(x[70:],y[70:]),seed=4)
    b=RFRModel(dict(width=32,random_features=40,max_layers=8));hh=b.fit(x[:70],y[:70],selection=(x[70:],y[70:]),seed=4)
    checks['same_start_deep_prefix_exact']=hh['curves'][:len(h['curves'])]==h['curves']
    with tempfile.TemporaryDirectory(prefix='protocol_',dir=ROOT) as dirname:
        t=Path(dirname);data=t/'outer.npz'
        np.savez_compressed(data,fit_x=x[:70],fit_y=y[:70],fit_ids=np.arange(70),query_x=x[70:],query_ids=np.arange(70,90))
        out=t/'valid';job=dict(id='tiny_outer',fold='tiny',stage='outer',config=dict(width=32,random_features=40,max_layers=4),
            seed=4,fixed_steps=2,sources={n:sha(ROOT/n) for n in ('rfr_model.py','worker.py')},data=str(data),data_sha256=sha(data),out=str(out))
        (t/'job.json').write_text(json.dumps(job),encoding='utf-8')
        p=subprocess.run([PYTHON,'-X','utf8','-B',str(ROOT/'worker.py'),'--job',str(t/'job.json')],capture_output=True,text=True)
        if p.returncode:raise AssertionError(p.stdout+p.stderr)
        result=json.loads((out/'RESULT.json').read_text(encoding='utf-8'))
        checks['blind_worker_save_load']=result['save_load_exact'] and result['query_labels_physically_absent']
        checks['actual_completed_depth_record']=result['completed_checkpoints']==[0,1,2]
        invalid=t/'invalid.npz';np.savez_compressed(invalid,fit_x=x[:70],fit_y=y[:70],fit_ids=np.arange(70),query_x=x[70:],query_ids=np.arange(70,90),query_y=y[70:])
        bad=dict(job,id='illegal_outer',data=str(invalid),data_sha256=sha(invalid),out=str(t/'bad'))
        (t/'badjob.json').write_text(json.dumps(bad),encoding='utf-8')
        p=subprocess.run([PYTHON,'-X','utf8','-B',str(ROOT/'worker.py'),'--job',str(t/'badjob.json')],capture_output=True,text=True)
        failure=json.loads((t/'bad'/'FAILED.json').read_text(encoding='utf-8'))
        checks['reject_outer_query_truth_physical_field']=p.returncode!=0 and 'Forbidden worker schema' in failure['traceback']
        # Source-bound full export must reject an uncompleted requested depth.
        from full_export import prepare
        recipe=dict(config=job['config'],fixed_layers=5,seed=4,model_source_sha256=sha(ROOT/'rfr_model.py'),source_inner_results=[])
        inner=dict(result,stage='inner');(out/'RESULT.json').write_text(json.dumps(inner),encoding='utf-8')
        recipe['source_inner_results']=[dict(path=str(out/'RESULT.json'),sha256=sha(out/'RESULT.json'))]
        (t/'recipe.json').write_text(json.dumps(recipe),encoding='utf-8')
        class Args:pass
        aa=Args();aa.out=str(ROOT/'builds'/'invalid_test_must_not_create');aa.recipe=str(t/'recipe.json');aa.fit_data=str(data);aa.query_data=str(data)
        try:prepare(aa);raise AssertionError('Uncompleted export depth was accepted')
        except ValueError as e:checks['export_rejects_uncompleted_depth']='not actually completed' in str(e)
    for p in ROOT.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    checks['all_new_sources_parse']=True
    assert all(checks.values()),checks
    (ROOT/'PROTOCOL_TESTS.json').write_text(json.dumps(dict(status='necessary_protocol_checks_passed',checks={k:bool(v) for k,v in checks.items()},passed=len(checks)),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=len(checks),checks=checks)))
if __name__=='__main__':
    with threadpool_limits(1):main()
