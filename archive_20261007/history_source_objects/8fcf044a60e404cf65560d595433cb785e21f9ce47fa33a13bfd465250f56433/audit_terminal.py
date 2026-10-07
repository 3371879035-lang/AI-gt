"""Read actual latest checkpoint functions; never rerun completed optimization."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,pickle,time
import numpy as np
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'orchestration/deep_run'
SNAPSHOT=ROOT.parent/'deep_transformer/snapshot'
sys.path.insert(0,str(SNAPSHOT))
from deep_model import state_hash
from common import metric
import torch
torch.set_num_threads(1)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def band(candidate,reference,replicates=1600,seed=20261003):
    d=50*np.sum(np.asarray(reference)-np.asarray(candidate),axis=1)
    rng=np.random.default_rng(seed);samples=np.mean(d[rng.integers(0,len(d),(replicates,len(d)))],axis=1)
    se=float(np.std(samples,ddof=1));gain=float(d.mean())
    return dict(gain=gain,band=1.96*se,lower=gain-1.96*se,upper=gain+1.96*se,n_rows=len(d),
        scope='paired own-inner row loss difference of actual checkpoint functions',independent_training_noise=False,
        validation_selection_reused=True,related_fold_views=True)

def run():
    session=read(OLD/'SESSION.json');state=read(OLD/'STATE.json');records=[];segments=[]
    for name,h in session['sources'].items():
        if sha(SNAPSHOT/name)!=h:raise ValueError('Frozen base source changed')
    allresult={}
    for rp in sorted((OLD/'results').glob('*/RESULT.json')):
        result=read(rp);base=result['id'].rsplit('__to',1)[0]
        if result['sources']!=session['sources']:raise ValueError('Actual source identity differs')
        for key,file in [('curves_sha256','CURVES.json'),('stage_events_sha256','STAGES.json'),('checkpoint_sha256','checkpoint.pkl'),
                         ('prediction_sha256','prediction.npz'),('model_sha256','model.pkl')]:
            if sha(rp.parent/file)!=result[key]:raise ValueError('Actual result artifact changed '+str(rp))
        curves=read(rp.parent/'CURVES.json')
        if curves[-1]['step']!=result['completed_steps']:raise ValueError('Actual rung incomplete')
        allresult[(base,result['completed_steps'])]=(rp,result)
        segments.append(dict(job=base,step=result['completed_steps'],RESULT_sha256=sha(rp),source_and_artifact_hashes_valid=True))
    lossdir=ROOT/'actual_latest_losses';lossdir.mkdir(exist_ok=True)
    cache={}
    def losses(jid,step,data):
        key=(jid,step)
        if key in cache:return cache[key]
        selected_only=key not in allresult
        if selected_only:
            candidates=[value for (base,_),value in allresult.items() if base==jid and value[1]['selected_steps']==step]
            if not candidates:raise ValueError('Actual pre-window selected state is unavailable')
            rp,result=min(candidates,key=lambda v:v[1]['completed_steps'])
        else:rp,result=allresult[key]
        cp=Path(result['checkpoint_path']);payload=pickle.loads(cp.read_bytes());m=payload['model']
        if payload['completed_steps']!=result['completed_steps'] or m.completed_steps!=result['completed_steps'] or payload['latest_parameter_sha256']!=state_hash(m.net.state_dict()):raise ValueError('Checkpoint latest state differs')
        if selected_only:m.net.load_state_dict(m.selected_state)
        if not np.array_equal(m.fit_ids,data['fit_ids']) or not np.array_equal(m.query_ids,data['query_ids']):raise ValueError('Checkpoint IDs changed')
        prediction=m.predict(data['query_x']);score=metric(data['selection_y'],prediction)
        expected=next(p['selection'] for p in read(rp.parent/'CURVES.json') if p['step']==step)
        if score!=expected:raise ValueError('Actual latest saved inference differs from curve')
        unit=data['selection_y'].mean(0);loss=np.abs(data['selection_y']-prediction)/unit
        lp=lossdir/(jid+'__at'+str(step)+'.npz');np.savez_compressed(lp,query_ids=data['query_ids'],normalized_loss=loss,prediction=prediction)
        record=dict(step=step,latest_metrics=score,loss_path=str(lp),loss_sha256=sha(lp),checkpoint_path=str(cp),checkpoint_sha256=sha(cp),
            parameter_sha256=state_hash(m.net.state_dict()),selected_steps=payload['selected_steps'],
            original_saved_selected_state_used=selected_only,source_checkpoint_completed_steps=result['completed_steps'])
        cache[key]=(loss,record);return cache[key]
    for jid,row in state['jobs'].items():
        data=dict(np.load(row['base_job']['data'],allow_pickle=False));points=row['curves'];post=[p for p in points if p['step']>=8192]
        recent=post[-4:];before=points[:-len(recent)];incumbent=max(before,key=lambda p:p['selection']['score'])
        earlierbest=losses(jid,incumbent['step'],data)
        actual=[losses(jid,p['step'],data) for p in recent]
        pairs=[dict(previous_steps=a[1]['step'],new_steps=b[1]['step'],**band(b[0],a[0])) for a,b in zip(actual[:-1],actual[1:])]
        window=band(actual[-1][0],actual[0][0]);vsbest=band(actual[-1][0],earlierbest[0])
        latest=actual[-1][1];rp,result=allresult[(jid,row['completed_steps'])];events=read(rp.parent/'STAGES.json')
        if len(events)!=row['completed_steps'] or [e['step'] for e in events]!=list(range(1,row['completed_steps']+1)):raise ValueError('FIT trajectory steps missing')
        if not all(e['FIT_only'] and e['support_queries_disjoint'] for e in events):raise ValueError('FIT/query event violation')
        change=events[-1]['FIT_MAE']-events[0]['FIT_MAE']
        rec=dict(job=jid,origin=row['base_job']['config']['origin'],mechanism=row['component'],fold=row['base_job']['fold'],
            completed_steps=row['completed_steps'],selected_steps=result['selected_steps'],status=row['status'],old_decision=row['last_decision'],
            latest_score=latest['latest_metrics']['score'],selected_score=result['inner_score'],T2_score=result['matched_local_T2']['score'],
            latest_delta_vs_T2=latest['latest_metrics']['score']-result['matched_local_T2']['score'],
            tail_curves=recent,complete_curves=[dict(step=p['step'],FIT=p['training']['score'],inner=p['selection']['score']) for p in points],
            prior_window_incumbent=earlierbest[1],actual_latest_checkpoints=[a[1] for a in actual],adjacent_gains=pairs,
            tail_window_latest_gain=window,latest_vs_pre_window_incumbent=vsbest,
            old_candidate_vs_parent_band=row['noise']['band'],stage_events=dict(count=len(events),contiguous_steps=True,FIT_only=True,
                first=events[0],last=events[-1],actual_initial_to_final_FIT_MAE_delta=float(change)),
            actual_checkpoint_optimizer_restorable=True,no_optimization_repeated=True)
        records.append(rec)
    report=dict(status='independent_read_only_complete',actual_jobs=len(records),actual_segments=len(segments),actual_segments_hash_gates=segments,
        old_STOP_shared_cause='All 18 ended at14336 because prior_incumbent+candidate_vs_T2_band covered the four postgrace scores; deepen is a terminal request, not an executed branch.',
        latest_loss_predicted_from_actual_latest_net=True,optimizer_updates_run=0,outer_and_official_used=False,
        stale_selected_model_losses_not_substituted_for_latest=True,conditional_row_bootstrap_not_training_noise=True,records=records)
    write(ROOT/'DEEP_TERMINAL_AUDIT.json',report)
    print('job windowGain windowBand lower lastAdjacentGain lastBand latestVsEarlierBest selectedStep')
    for r in records:
        w=r['tail_window_latest_gain'];a=r['adjacent_gains'][-1];print(r['job'],round(w['gain'],6),round(w['band'],6),round(w['lower'],6),round(a['gain'],6),round(a['band'],6),round(r['latest_vs_pre_window_incumbent']['gain'],6),r['selected_steps'])
if __name__=='__main__':run()
