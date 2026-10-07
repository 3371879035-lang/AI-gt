import ast,hashlib,json,subprocess,tempfile
from pathlib import Path
import numpy as np
from controller import SOURCES,start_allowed
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'history_crossfit';PYTHON='D:/python/python.exe'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def main():
    checks={};settings=dict(CPU_percent_start_limit=92.,free_RAM_start_min_GiB=3.)
    checks['resource_gate_and_STOP']=start_allowed(92,3,settings) and not start_allowed(93,3,settings) and not start_allowed(10,3,settings,True)
    proof=read(ROOT/'PRIOR_IDENTITY_AND_FAILURE.json')
    checks['five_completed_original_results_byte_unchanged']=len(proof['completed_to_preserve'])==5 and all(sha(p['path'])==p['sha256'] for p in proof['completed_to_preserve'])
    checks['original_session_unchanged']=sha(OLD/'SESSION.json')==proof['prior_SESSION_sha256']
    old=read(OLD/'SESSION.json')
    checks['original_all_snapshot_sources_unchanged']=all(sha(Path(old['snapshot'])/n)==h for n,h in old['sources'].items())
    checks['main_model_same_only_solver_dependency_changed']=sha(ROOT/'rfr_model.py')==old['sources']['rfr_model.py'] and sha(ROOT/'legacy_rfr.py')!=old['sources']['legacy_rfr.py']
    rng=np.random.default_rng(14);x=rng.normal(size=(90,22));y=np.column_stack((400+4*x[:,0],120+5*x[:,1]));cfg=next(c for c in old['grammar'] if c['id']=='RFR_crossfit')
    with tempfile.TemporaryDirectory(prefix='protocol_',dir=ROOT) as directory:
        t=Path(directory);data=t/'outer.npz';np.savez_compressed(data,fit_x=x[:70],fit_y=y[:70],fit_ids=np.arange(70),query_x=x[70:],query_ids=np.arange(70,90))
        j=dict(id='tiny_repair_blind',fold='tiny',stage='outer',config=cfg,seed=20261003,fixed_steps=2,sources={n:sha(ROOT/n) for n in SOURCES},data=str(data),data_sha256=sha(data),out=str(t/'result'))
        (t/'job.json').write_text(json.dumps(j),encoding='utf-8')
        p=subprocess.run([PYTHON,'-X','utf8','-B',str(ROOT/'worker.py'),'--job',str(t/'job.json')],capture_output=True,text=True)
        if p.returncode:raise ValueError(p.stdout+p.stderr)
        r=read(t/'result'/'RESULT.json');checks['blind_worker_new_actual_source_and_strict_threshold']=r['sources']==j['sources'] and r['query_labels_physically_absent'] and r['save_load_exact'] and r['original_head_stationarity_threshold']==1e-8
        good=subprocess.run([PYTHON,'-X','utf8','-B',str(ROOT/'verify_saved.py'),'--out',j['out'],'--source',str(ROOT),'--data',str(data)],capture_output=True,text=True)
        checks['fresh_process_actual_source_saved_inference']=good.returncode==0
        wrong=subprocess.run([PYTHON,'-X','utf8','-B',str(ROOT/'verify_saved.py'),'--out',j['out'],'--source',old['snapshot'],'--data',str(data)],capture_output=True,text=True)
        checks['reject_fake_unified_original_source_map']=wrong.returncode!=0
    for p in ROOT.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    checks['all_sources_parse']=True
    if not all(checks.values()):raise ValueError(checks)
    (ROOT/'PROTOCOL_TESTS.json').write_text(json.dumps(dict(passed=True,checks=checks,count=len(checks)),indent=2)+'\n',encoding='utf-8');print(json.dumps(checks))
if __name__=='__main__':main()
