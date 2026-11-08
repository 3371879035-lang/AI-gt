"""Execute the original CLI commands for an explicitly named retained package."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys,subprocess,json,time,hashlib,shutil
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent
os.environ['PYTHONPATH']=str(ROOT/'io_compat')
DATA=ROOT/'official_data';tag=sys.argv[1];base=ROOT/tag
steps=[];expected={};outputs={};model=None;captures={}
if tag=='R09A':
    pkg=base/'round9_research_checkpoint';code=pkg/'round9/run9.py';model=pkg/'round9/models/round9_model.joblib'
    for mode in ('inductive','transductive'):
        expected[mode]=pkg/f'round9/outputs/result_{mode}.csv'
        steps.append((f'replay_{mode}',[str(code),'predict','--data-dir',str(DATA),'--output-dir',str(base/'replay'),'--model',str(model),'--mode',mode]))
    steps.append(('train',[str(code),'train','--data-dir',str(DATA),'--output-dir',str(base/'retrained'),'--model',str(base/'retrained_model.joblib')]))
    for mode in ('inductive','transductive'):
        outputs[mode]={'replay':base/f'replay/result_{mode}.csv','retrained':base/f'retrained/result_{mode}.csv'}
elif tag=='R09B':
    pkg=base/'round9_milp_research_checkpoint';code=pkg/'round9/train_export.py';model=pkg/'round9/models/round9_model.joblib'
    expected['main']=pkg/'round9/results/round9_research_predictions.csv'
    steps=[('replay',[str(code),'--predict-only','--output',str(base/'replay.csv')]),('train',[str(code),'--output',str(base/'retrained.csv')]),('retrained_replay',[str(code),'--predict-only','--output',str(base/'retrained_replay.csv')])]
    outputs['main']={k:base/(k+'.csv') for k in ['replay','retrained','retrained_replay']}
elif tag=='R10A':
    pkg=base/'round10_diagnostic_checkpoint';code=pkg/'round10/run10.py';model=pkg/'round10/models/round10_candidate.joblib'
    options=list((pkg/'round10/results').glob('*.csv'))
    print('R10A expected CSV candidates:',[str(p) for p in options],flush=True)
    expected['main']=pkg/'round10/results/research_prediction_not_promoted.csv'
    steps=[(phase,[str(code),mode,'--output',str(base/(phase+'.csv'))]) for phase,mode in [('replay','predict'),('retrained','train'),('retrained_replay','predict')]]
    outputs['main']={k:base/(k+'.csv') for k in ['replay','retrained','retrained_replay']}
elif tag=='R10B':
    pkg=base/'round10_sat_research_checkpoint';code=pkg/'round10/candidate10.py';model=pkg/'round10/models/round10_latent_model.joblib'
    expected['main']=pkg/'round10/results/round10_latent_research_predictions.csv'
    steps=[('replay',[str(code),'--predict-only','--output',str(base/'replay.csv')]),('refit_correction',[str(code),'--output',str(base/'refit_correction.csv')]),('refit_replay',[str(code),'--predict-only','--output',str(base/'refit_replay.csv')])]
    outputs['main']={k:base/(k+'.csv') for k in ['replay','refit_correction','refit_replay']}
elif tag in ('R12A','R13'):
    folder='round12_structured_search_checkpoint' if tag=='R12A' else 'round13_structured_search_checkpoint'
    number='12' if tag=='R12A' else '13'
    pkg=base/folder;code=pkg/f'round{number}/train_export.py';model=pkg/f'round{number}/models/round{number}_correction.joblib'
    expected['main']=pkg/f'round{number}/results/round{number}_research_predictions.csv'
    steps=[('rebuild_prior_replay_correction',[str(code),'--predict-only','--output',str(base/'replay.csv')]),('rebuild_prior_and_correction',[str(code),'--rebuild-base','--output',str(base/'retrained.csv')])]
    outputs['main']={'replay':base/'replay.csv','retrained':base/'retrained.csv'}
elif tag=='R12B':
    pkg=base/'round12_research_package';code=pkg/'round12/run12.py'
    expected['main']=pkg/'round12/outputs/research_predictions.csv'
    steps=[('train',[str(code),'train','--output',str(base/'retrained')]),('retrained_replay',[str(code),'predict','--output',str(base/'retrained')])]
    outputs['main']={'retrained_replay':base/'retrained/research_predictions.csv'}
elif tag=='R14A':
    pkg=base/'round14_research_checkpoint';code=pkg/'run_round14.py'
    expected['main']=pkg/'round14/final/round14_research_predictions.csv'
    steps=[('train',[str(code),'train']),('retrained_replay',[str(code),'predict'])]
    captures={name:expected['main'] for name,_ in steps}
    outputs['main']={name:base/(name+'.csv') for name,_ in steps}
elif tag=='R14B':
    pkg=base/'round14_research';code=pkg/'experiment14/run14.py'
    expected['main']=pkg/'experiment14/outputs/round14_research_predictions.csv'
    steps=[('train',[str(code),'train','--output',str(base/'retrained')]),('retrained_replay',[str(code),'predict','--output',str(base/'retrained')])]
    outputs['main']={'train':base/'retrained/round14_research_predictions.csv','retrained_replay':base/'retrained/round14_reload.csv'}
elif tag in ('R15A','R16A','R17A'):
    number=tag[1:3];folder=f'round{int(number)}_research_checkpoint'
    pkg=base/folder;code=pkg/f'run_round{int(number)}.py';model=pkg/f'outputs/model{int(number)}.joblib'
    expected['main']=pkg/f'outputs/round{int(number)}_research_predictions.csv'
    train_args=[str(code),'train']+(['--rebuild-inner'] if tag=='R15A' else [])
    steps=[('replay',[str(code),'predict']),('train',train_args),('retrained_replay',[str(code),'predict'])]
    captures={'replay':pkg/'outputs/reload.csv','train':expected['main'],'retrained_replay':pkg/'outputs/reload.csv'}
    outputs['main']={name:base/(name+'.csv') for name,_ in steps}
elif tag in ('R15B','R16B'):
    number=int(tag[1:3]);pkg=base/f'round{number}_research';code=pkg/f'experiment{number}/run{number}.py';model=pkg/f'experiment{number}/outputs/model{number}.joblib'
    expected['main']=pkg/f'experiment{number}/outputs'/('round15_research_predictions.csv' if tag=='R15B' else 'result.csv')
    steps=[('train',[str(code),'train']+(['--mode','time_only'] if tag=='R16B' else [])),('retrained_replay',[str(code),'predict'])]
    captures={'train':expected['main'],'retrained_replay':pkg/f'experiment{number}/outputs'/('reload15.csv' if tag=='R15B' else 'reload_result.csv')}
    outputs['main']={name:base/(name+'.csv') for name,_ in steps}
elif tag=='R17B':
    pkg=base/'round17_research_checkpoint';code=pkg/'run_round17.py';model=pkg/'round17_outputs/model17.joblib'
    expected['main']=pkg/'round17_outputs/result.csv'
    steps=[('replay',[str(code),'predict']),('train',[str(code),'train']),('retrained_replay',[str(code),'predict'])]
    captures={'replay':pkg/'round17_outputs/reload.csv','train':expected['main'],'retrained_replay':pkg/'round17_outputs/reload.csv'}
    outputs['main']={name:base/(name+'.csv') for name,_ in steps}
elif tag=='R18':
    pkg=base/'round18_verified_research';code=pkg/'run_round18.py';model=pkg/'outputs/model18.joblib'
    expected['main']=pkg/'outputs/result.csv'
    steps=[('replay',[str(code),'predict']),('train',[str(code),'train','--output-dir',str(base/'retrained')]),('retrained_replay',[str(code),'predict','--output-dir',str(base/'retrained')])]
    captures={'replay':pkg/'outputs/reloaded.csv'}
    outputs['main']={'replay':base/'replay.csv','train':base/'retrained/result.csv','retrained_replay':base/'retrained/reloaded.csv'}
else:
    raise ValueError(tag)

result=dict(round=tag,commands=[],comparisons={})
for candidate,path in expected.items():
    dest=base/('supplied_'+candidate+'.csv')
    if not dest.exists():shutil.copy2(path,dest)
    expected[candidate]=dest
if model is not None and model.exists() and not (base/'supplied_model.joblib').exists():shutil.copy2(model,base/'supplied_model.joblib')
started=time.time()
for name,args in steps:
    command=[sys.executable,'-X','utf8']+args
    logfile=base/(name+'.log');record=dict(phase=name,command=command,log=str(logfile))
    print(tag,name,'started',flush=True)
    with logfile.open('w',encoding='utf-8') as log:
        process=subprocess.run(command,cwd=pkg,stdout=log,stderr=subprocess.STDOUT)
    record['exit_code']=process.returncode;result['commands'].append(record)
    (base/'reproduction.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(tag,name,'exit',process.returncode,flush=True)
    if process.returncode:
        error_text=logfile.read_text(encoding='utf-8')
        print(error_text[-6000:],flush=True)
        strict_csv_mismatch=(name in captures and captures[name].exists() and 'assert same' in error_text and error_text.rstrip().endswith('AssertionError'))
        if not strict_csv_mismatch:
            raise subprocess.CalledProcessError(process.returncode,command)
        result.setdefault('strict_byte_assertion_failures',[]).append(name)
        print('Original byte-equality assertion FAILED; retaining failure and continuing the independent numeric/refit checks.',flush=True)
    if name in captures:shutil.copy2(captures[name],base/(name+'.csv'))
    if name=='train' and model is not None and model.exists():shutil.copy2(model,base/'retrained_model.joblib')
for candidate,phases in outputs.items():
    a=pd.read_csv(expected[candidate]);result['comparisons'][candidate]={}
    for phase,path in phases.items():
        b=pd.read_csv(path);assert len(b)==548 and a.sample_id.tolist()==b.sample_id.tolist()
        raw=path.read_bytes();path.write_bytes(raw.replace(b'\r\n',b'\n'))
        difference=np.abs(a.iloc[:,1:].to_numpy()-b.iloc[:,1:].to_numpy())
        result['comparisons'][candidate][phase]=dict(path=str(path),max_abs_difference=difference.max(0).tolist(),mean_abs_difference=difference.mean(0).tolist(),bytes_equal=expected[candidate].read_bytes()==path.read_bytes(),csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
result['seconds']=time.time()-started
(base/'reproduction.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
if result.get('strict_byte_assertion_failures'):sys.exit(1)
