"""Read-only completed evidence export; never regenerates ancestor feedback."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
GRAPH=WORK/'structural_dream_20260927_r14_graph';SCALE=WORK/'structural_dream_20260927_r14_scale'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def metric(y,p):
    w=np.abs(y-p).sum(0)/y.sum(0);return dict(score=float(100-50*w.sum()),wmape_iron=float(w[0]),wmape_time=float(w[1]))
def deploy(base,raw):
    out=base.copy();out[:,1]=.5*base[:,1]+.5*raw[:,1];return out
def main():
    exe=read(HERE/'runs/r14/EXECUTION.json')
    if exe['status']!='completed':raise ValueError('Execution incomplete')
    for path,h in exe['input_sha256'].items():
        if sha(REPO/path)!=h:raise ValueError('Executed input changed: '+path)
    inputs={};g=GRAPH/'runs/dev0';p=read(g/'PROTOCOL.json');b=read(g/'BATCH.json')
    sys.path.insert(0,str(WORK/'v20y_final_20260926'));import core
    data=core.read_train(WORK/'v20y_final_20260926/data');y=data[['tap_iron','tap_time_len']].to_numpy(float)[p['fold']['valid']]
    base=np.load(p['fold']['path'])['pred'];raw={};details={}
    for job in b['jobs']:
        out=g/'jobs'/job['id'];r=read(out/'result.json')
        if r['status']!='completed' or sha(out/'prediction.npz')!=r['prediction_sha256']:raise ValueError('Invalid graph result')
        inputs[str((out/'result.json').relative_to(REPO))]=sha(out/'result.json')
        a=np.load(out/'prediction.npz')
        if r['proposal']!=job or a['train'].tolist()!=p['fold']['train'] or a['valid'].tolist()!=p['fold']['valid']:
            raise ValueError('Graph result protocol mismatch')
        raw[job['id']]=a['raw'];m=r['learner']
        if job['kind']=='reference':continue
        main=a['main_eval_predictions'];inner=m['inner']
        details[job['id']]=dict(seconds=r['seconds'],peak_rss_bytes=r['peak_rss_bytes'],
            selected_epochs=m['residual_selected_epochs'],correction_mean_abs=float(np.abs(a['raw'][:,1]-main[:,1]).mean()),
            selected_edges=m['selected_edge_names'],inner_selected_edges=inner['selected_edge_names'],
            residual_parameters=m['residual_parameters'],initial_parameter_sha256=m['residual_initial_parameter_sha256'],
            selected_state_sha256=m['residual_state_sha256'],main_state_sha256=m['main_state_after'],
            main_frozen=m['main_state_after']==m['main_state_before'],
            inner_curve=inner['curve'],final_curve=m['curve'],
            selector_curve=m['graph_selection']['curve'],inner_selector_curve=inner['graph_selection']['curve'],
            graph_selection_seconds=m['graph_selection']['runtime_seconds']+inner['graph_selection']['runtime_seconds'],
            active_target_diagnostics=r['active_target_diagnostics'],result_sha256=sha(out/'result.json'))
    rows=[]
    for seed in (260927,260928,'mean'):
        fetch=lambda prefix:np.mean([raw[f'{prefix}_{s}'] for s in (260927,260928)],0) if seed=='mean' else raw[f'{prefix}_{seed}']
        ms={k:metric(y,deploy(base,fetch(k))) for k in ('champion_expert','declared','random','learned')}
        rows.append(dict(seed=seed,metrics=ms,learned_minus_declared=ms['learned']['score']-ms['declared']['score'],
            learned_minus_random=ms['learned']['score']-ms['random']['score'],
            learned_minus_product=ms['learned']['score']-ms['champion_expert']['score']))
    size={}
    for name in ('small','full'):
        out=SCALE/'runs/sensitivity0/jobs'/('r14_scale_'+name);r=read(out/'result.json')
        if r['status']!='completed' or sha(out/'prediction.npz')!=r['prediction_sha256']:raise ValueError('Invalid scale result')
        sp=read(SCALE/'runs/sensitivity0/PROTOCOL.json');a=np.load(out/'prediction.npz')
        q=read(SCALE/'runs/sensitivity0/queue'/('r14_scale_'+name+'.json'))
        expected=sp['fold']['nested_small_train'] if name=='small' else sp['fold']['train']
        if r['proposal']!=q or a['train'].tolist()!=expected or a['valid'].tolist()!=sp['fold']['valid']:
            raise ValueError('Scale arrays mismatch')
        sy=data[['tap_iron','tap_time_len']].to_numpy(float)[a['valid']]
        recomputed=[]
        for seed in (260927,260928,'mean'):
            ps={k:np.mean([a[f'{k}_{s}'] for s in (260927,260928)],0) if seed=='mean' else a[f'{k}_{seed}'] for k in ('product','r09')}
            ms={k:metric(sy,deploy(a['mdv2'],v)) for k,v in ps.items()}
            recomputed.append(dict(seed=seed,**ms,paired_delta=ms['r09']['score']-ms['product']['score']))
        if recomputed!=r['rows']:raise ValueError('Scale metrics disagree with persisted predictions')
        for field,ix in [('train_ids_sha256',a['train']),('valid_ids_sha256',a['valid'])]:
            if hashlib.sha256(data.iloc[ix].sample_id.to_json().encode()).hexdigest()!=r[field]:raise ValueError('Sample IDs differ')
        inputs[str((out/'result.json').relative_to(REPO))]=sha(out/'result.json')
        size[name]={k:r[k] for k in ('train_rows','valid_rows','rows','mdv2_metrics','seconds','peak_rss_bytes','train_ids_sha256','valid_ids_sha256','prediction_sha256')}
    if size['small']['valid_ids_sha256']!=size['full']['valid_ids_sha256']:raise ValueError('Scale validation mismatch')
    result=dict(graph_rows=rows,graph_details=details,size=size,input_result_sha256=inputs,
        global_worker_limit=None,scheduler=exe['execution'],
        official_best_preserved=read(REPO/'CURRENT_BEST.json')['current_best'],
        limitations=['dev0 mechanism screen; seeds do not create independent validation data',
                     'size contract reuses historically researched training rows, not unseen confirmation',
                     'graph selection adds compute; final branch capacity and initialization are matched',
                     'all official scores excluded from training, ranking and same-local paired deltas'])
    # Keep scheduler process detail local; publish the substantive resource summary.
    result['scheduler']={k:v for k,v in exe['execution'].items() if k not in ('results','resources')}
    write(HERE/'R14_RESULTS.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for i,seed in enumerate((260927,260928)):
        for mode in ('declared','random','learned'):
            detail=details[f'{mode}_{seed}'];curve=detail['inner_curve']
            axes[0,i].plot([v['epoch'] for v in curve],[v.get('inner_stop_normalized_mae',np.nan) for v in curve],label=mode)
        axes[0,i].set(title=f'Inner stopping: seed {seed}',xlabel='epoch',ylabel='Time normalized MAE');axes[0,i].legend()
        detail=details[f'learned_{seed}']
        for name in ('inner_selector_curve','selector_curve'):
            curve=detail[name]
            key=next((k for k in curve[0] if 'loss' in k or 'mae' in k),None) if curve else None
            if key:axes[1,i].plot([v['epoch'] for v in curve],[v[key] for v in curve],label=name)
        axes[1,i].set(title='Train-only topology selection',xlabel='epoch',ylabel='training loss');axes[1,i].legend()
    fig.tight_layout();fig.savefig(HERE/'R14_CURVES.png',dpi=140);plt.close(fig)
    evidence=HERE/'evidence/r14'
    for path in (HERE/'runs/r14/PLAN.json',HERE/'runs/r14/EXECUTION.json'):
        write(evidence/path.name,read(path))
    for label,stage,fold in [('graph',GRAPH,'dev0'),('size',SCALE,'sensitivity0')]:
        for name in ('PROTOCOL.json','BATCH.json'):
            write(evidence/label/name,read(stage/'runs'/fold/name))
    print(json.dumps(dict(graph_rows=rows,size=size),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
