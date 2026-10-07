import concurrent.futures, datetime, hashlib, json, os, subprocess, sys, time
from pathlib import Path
A = Path(__file__).resolve().parent
P = json.loads((A/'paths.json').read_text('utf-8'))
C = Path(P['package'])/'AIC-2026-53177580-代码工程'
D = Path(P['data'])
PY = str(A/'venv/Scripts/python.exe')
ENV = os.environ.copy()
ENV.update(PYTHONIOENCODING='utf-8', PYTHONUTF8='1', PYTHONNOUSERSITE='1', PYTHONPATH=str(A/'guard'), COLD_AUDIT_ROOT=str(A), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
def phase(name, cmds, cwd):
    start = time.time(); results=[]
    for idx, cmd in enumerate(cmds):
        argv=[PY,'-X','utf8','-B',*map(str,cmd)]
        log=A/'logs'/f'{name}_prepared_{idx+1}.log'
        print(json.dumps({'stage':'start','name':name,'argv':argv},ensure_ascii=False),flush=True)
        with log.open('w',encoding='utf-8') as f:
            child=subprocess.Popen(argv,cwd=cwd,env=ENV,stdout=f,stderr=subprocess.STDOUT)
            (A/'evidence'/f'{name}_prepared_running.json').write_text(json.dumps({'pid':child.pid,'argv':argv,'started':datetime.datetime.now().isoformat()},ensure_ascii=False,indent=2),'utf-8')
            rc=child.wait()
        results.append({'argv':argv,'cwd':str(cwd),'returncode':rc,'log':str(log)})
        if rc:break
    report={'name':name,'ok':all(x['returncode']==0 for x in results),'seconds':round(time.time()-start,2),'commands':results}
    (A/'evidence'/f'{name}_prepared_execution.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
    print(json.dumps({'stage':'finished',**report},ensure_ascii=False),flush=True)
    return report
jobs=[
 ('iron_cold', [[C/'iron_pipeline/run.py','train','--data-dir',D,'--model-dir',A/'iron_cold_model'], [C/'iron_pipeline/run.py','predict','--data-dir',D,'--model-dir',A/'iron_cold_model','--out-dir',A/'iron_cold_output']], C/'iron_pipeline'),
 ('experts_cold', [[C/'time_pipeline/重训专家/retrain_all_experts.py','--data-dir',D,'--work',A/'experts_cold','--workers','8']], C/'time_pipeline/重训专家'),
 ('e235_cold', [[C/'e235_warm_expert_train/research/export_requested_e235.py','train','--data-dir',D]], C/'e235_warm_expert_train/research'),
 ('frozen_inference', [[C/'reproduce_end_to_end.py','--data-dir',D,'--mode','frozen','--work',A/'frozen_inference']], C),
]
for name,_,_ in jobs:
    assert not (A/'evidence'/f'{name}_prepared_execution.json').exists()
for folder in ['iron_cold_model','iron_cold_output','experts_cold','frozen_inference']:
    assert not (A/folder).exists(),folder
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    reports=list(ex.map(lambda job:phase(*job),jobs))
(A/'evidence/prepared_executions.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),'utf-8')
print('ALL_PHASES_FINISHED',flush=True)
