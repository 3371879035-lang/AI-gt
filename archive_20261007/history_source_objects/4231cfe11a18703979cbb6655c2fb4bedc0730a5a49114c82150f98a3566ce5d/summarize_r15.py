"""Verify exact parent replay and quantify the feedback-derived topology child."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def score(y,base,raw):
    p=base.copy();p[:,1]=.5*base[:,1]+.5*raw[:,1];w=np.abs(y-p).sum(0)/y.sum(0)
    return dict(score=float(100-50*w.sum()),wmape_iron=float(w[0]),wmape_time=float(w[1]))
def main():
    exe=read(HERE/'runs/r15/EXECUTION.json')
    if exe['status']!='completed':raise ValueError('Execution incomplete')
    for path,h in exe['input_sha256'].items():
        if sha(REPO/path)!=h:raise ValueError('Frozen input changed')
    run=WORK/'structural_dream_20260927_r15_topology_transfer/runs/dev0';parent=WORK/'structural_dream_20260927_r14_graph/runs/dev0'
    p=read(run/'PROTOCOL.json');b=read(run/'BATCH.json')
    sys.path.insert(0,str(WORK/'v20y_final_20260926'));import core
    data=core.read_train(WORK/'v20y_final_20260926/data');y=data[['tap_iron','tap_time_len']].to_numpy(float)[p['fold']['valid']]
    base=np.load(p['fold']['path'])['pred'];raw={};details={};hashes={}
    for job in b['jobs']:
        out=run/'jobs'/job['id'];r=read(out/'result.json');a=np.load(out/'prediction.npz')
        if r['status']!='completed' or r['proposal']!=job or sha(out/'prediction.npz')!=r['prediction_sha256']:
            raise ValueError('Result identity differs')
        if a['train'].tolist()!=p['fold']['train'] or a['valid'].tolist()!=p['fold']['valid']:raise ValueError('Prediction indices differ')
        raw[job['id']]=a['raw'];hashes[str((out/'result.json').relative_to(REPO))]=sha(out/'result.json')
        if job['kind']=='reference':continue
        m=r['learner'];seed=job['seed']
        details[job['id']]=dict(seconds=r['seconds'],selected_epochs=m['residual_selected_epochs'],
            selected_edges=m['selected_edge_names'],inner_edges=m['inner']['selected_edge_names'],
            main_state_sha256=m['main_state_after'],initial_parameter_sha256=m['residual_initial_parameter_sha256'],
            residual_state_sha256=m['residual_state_sha256'],inner_curve=m['inner']['curve'],final_curve=m['curve'],
            effective_graph_source=m.get('effective_graph_source'),
            correction_mean_abs=float(np.abs(a['raw'][:,1]-a['main_eval_predictions'][:,1]).mean()),
            active_target_diagnostics=r['active_target_diagnostics'])
        if job['recipe']['topology_transfer']=='refit':
            original=np.load(parent/'jobs'/f'learned_{seed}'/'prediction.npz')['raw']
            if not np.array_equal(a['raw'],original):raise ValueError('Parent replay is not exact')
    rows=[]
    for seed in (260927,260928,'mean'):
        fetch=lambda key:np.mean([raw[f'{key}_{s}'] for s in (260927,260928)],0) if seed=='mean' else raw[f'{key}_{seed}']
        ms={k:score(y,base,fetch(k)) for k in ('champion_expert','refit','freeze_inner')}
        rows.append(dict(seed=seed,metrics=ms,child_minus_parent=ms['freeze_inner']['score']-ms['refit']['score'],
                         child_minus_product=ms['freeze_inner']['score']-ms['champion_expert']['score']))
    for seed in (260927,260928):
        child,control=details[f'freeze_inner_{seed}'],details[f'refit_{seed}']
        for key in ('main_state_sha256','initial_parameter_sha256','inner_curve','selected_epochs'):
            if child[key]!=control[key]:raise ValueError('Non-topology mechanism changed: '+key)
        if child['selected_edges']!=child['inner_edges']:raise ValueError('Child did not preserve inner edges')
    samples=sum([read(f) for f in (HERE/'runs/r15/scheduler/resource_samples').glob('*.json')],[])
    resources=dict(max_active=max(len(s['active']) for s in samples),
        min_available_gib=min(s['resources']['available_gib'] for s in samples),
        max_own_rss_gib=max(s['resources']['own_rss_gib'] for s in samples))
    result=dict(rows=rows,details=details,resources=resources,parent_replay_exact=True,
        paired_main_initialization_epochs_equal=True,input_result_sha256=hashes,
        interpretation='One feedback-derived child on reused dev0, two fixed seeds. Not fresh confirmation or official performance.')
    write(HERE/'R15_RESULTS.json',result)
    evidence=HERE/'evidence/r15'
    for path in (HERE/'runs/r15/PLAN.json',HERE/'runs/r15/EXECUTION.json',run/'PROTOCOL.json',run/'BATCH.json'):
        write(evidence/path.name,read(path))
    print(json.dumps(dict(rows=rows,resources=resources),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
