"""Verify and export the realized two-generation research evidence."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import numpy as np

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
def read(p):return json.loads(Path(p).read_text('utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def main():
    rows=[];sources={};nodes=[];execution=[]
    for number,folder in [(12,'structural_dream_20260927_r12_roots'),(13,'structural_dream_20260927_r13_children')]:
        root=HERE.parent/folder;run=root/'runs/dev0';out=root/'evidence/dev0'
        sys.path.insert(0,str(root));r=load('evidence_r'+str(number),root/'research.py')
        p=read(run/'PROTOCOL.json');batch=read(run/'BATCH.json');fb=read(run/'FEEDBACK.json')
        if fb['status']!='completed' or any(v['status']!='completed' for v in fb['rows']):raise ValueError('Incomplete research batch')
        r.verify_hashes(p['inputs']);r.verify_hashes(batch['source_hashes'])
        for file in ('PROTOCOL.json','BATCH.json','FEEDBACK.json','champion_development_reference.npz'):
            out.mkdir(parents=True,exist_ok=True);shutil.copyfile(run/file,out/file)
        for job in batch['jobs']:
            src=run/'jobs'/job['id'];dst=out/'jobs'/job['id'];dst.mkdir(parents=True,exist_ok=True)
            result=read(src/'result.json');r.verify_result(job,result,p,src/'prediction.npz')
            for file in ('result.json','prediction.npz'):shutil.copyfile(src/file,dst/file)
        for row in fb['rows']:
            result=read(run/'jobs'/row['id']/'result.json');job=result['proposal'];l=result['learner']
            parent=next((a for a in rows if a['id']==job.get('parent_id')),None)
            rows.append(dict(round=number,**row,selected_epochs=l['selected_epochs'],inner_curve=l['inner']['curve'],
                main_parameter_count=l.get('parameter_count'),gate=l.get('gate'),
                signed_parent_delta=None if parent is None else row['metrics']['score']-parent['metrics']['score']))
            diag=result['active_target_diagnostics']
            nodes.append(dict(id=job['id'],family=job['module'],component=job['id'],parent_id=job.get('parent_id'),
                world='dev0/'+p['evidence_group'],split_role='development',created_at=job['frozen_at'],completed_at=result['completed_at'],
                delta=row['signed_delta_score'],gap=50*(diag['evaluation_wmape']-diag['training_wmape']),seconds=result['seconds']))
        ex=HERE/f'runs/r{number}_dev0';state=read(ex/'scheduler/STATE.json');receipt=read(ex/'EXECUTION.json')
        if state['status']!='completed' or state['counts'].get('completed')!=len(batch['jobs']):raise ValueError('Scheduler not fully completed')
        if len(receipt['actual_started_job_ids'])!=len(batch['jobs']):raise ValueError('Dispatch/start mismatch')
        eout=HERE/f'evidence/r{number}_dev0';eout.mkdir(parents=True,exist_ok=True)
        for file in ('PLAN.json','EXECUTION.json'):shutil.copyfile(ex/file,eout/file)
        for file in ('STATE.json','EVENTS.json'):shutil.copyfile(ex/'scheduler'/file,eout/file)
        events=read(ex/'scheduler/EVENTS.json')
        # Keep original event schema rather than assuming wall-time equals summed CPU cost.
        execution.append(dict(round=number,counts=state['counts'],scheduler_status=state['status'],
            selected=receipt['selected_proposal_ids'],jobs=len(receipt['actual_started_job_ids'])))
        sources[str((run/'FEEDBACK.json').relative_to(REPO))]=sha(run/'FEEDBACK.json')
    controller=load('evidence_controller',HERE.parent/'feedback_dream_20260927/controller.py')
    replay=controller.compare_policies(nodes,read(HERE/'R12_REQUEST.json')['policy'])
    replay['use']='Retrospective diagnostic on this realized menu; dev0 only, no independent policy validation or deployment improvement claimed'
    write(HERE/'REALIZED_HISTORY.json',nodes);write(HERE/'REALIZED_REPLAY.json',replay)
    # Matched historical R09 transfer: compare seed260927 on the SAME dev0 rows.
    r12=HERE.parent/'structural_dream_20260927_r12_roots/runs/dev0'
    p=read(r12/'PROTOCOL.json')
    def prediction(path):
        result=read(path.parent/'result.json')
        if sha(path)!=result['prediction_sha256']:raise ValueError('Historical prediction digest changed')
        with np.load(path) as a:
            if a['train'].tolist()!=p['fold']['train'] or a['valid'].tolist()!=p['fold']['valid']:raise ValueError('Historical rows differ')
            return a['raw'].copy()
    current=prediction(r12/'jobs/champion_expert_260927/prediction.npz')
    old=HERE.parent/'structural_dream_20260927_r08_honest/runs/dev0/jobs'
    paired=prediction(old/'R08_paired_attention_s260927/prediction.npz')
    pairedmain=prediction(old/'R08_main_only_s260927/prediction.npz')
    transfer=load('evidence_composition',HERE.parent/'feedback_dream_20260927/composition.py').transfer(current,paired,pairedmain)
    sys.path.insert(0,str(HERE.parent/'v20y_final_20260926'));import core
    data=core.read_train(HERE.parent/'v20y_final_20260926/data')
    y=data[['tap_iron','tap_time_len']].to_numpy(float)[p['fold']['valid']]
    with np.load(p['fold']['path']) as a:mdv2=a['pred'].copy()
    reference=mdv2.copy();reference[:,1]=.5*mdv2[:,1]+.5*current[:,1]
    strong=reference.copy();strong[:,1]=.5*mdv2[:,1]+.5*transfer[:,1]
    historical=dict(seed=260927,split='dev0',single_seed_product=r.metric(y,reference),r09_fixed_transfer=r.metric(y,strong),
        caveat='Historical strong family representative; single fold/seed, not its reported three-fold two-seed aggregate',
        hashes={str(f.relative_to(REPO)):sha(f) for f in [old/'R08_paired_attention_s260927/prediction.npz',old/'R08_main_only_s260927/prediction.npz']})
    for row in rows:
        row['delta_vs_single_seed_product']=row['metrics']['score']-historical['single_seed_product']['score']
        row['delta_vs_single_seed_r09']=row['metrics']['score']-historical['r09_fixed_transfer']['score']
    counterparts=dict(memory_six_distance='memory_distance',memory_six_attention='memory_attention',
        skip_random_iron='masked_random_iron',skip_pretrain_iron='masked_pretrain_iron',skip_shuffled_iron='masked_pretrain_iron')
    for row in rows:
        other=counterparts.get(row['id'])
        row['matched_architecture_predecessor']=other
        row['delta_vs_architecture_predecessor']=None if other is None else row['metrics']['score']-next(x['metrics']['score'] for x in rows if x['id']==other)
    summary=dict(execution=execution,rows=rows,historical=historical,input_sha256=sources,
        total_jobs=15,mechanism_arms=11,official_best_unchanged=96.5067,
        evidence='Adaptive historical dev0 mechanism screen, one candidate seed; not independent confirmation',
        policy_changed=False,new_submission_exported=False)
    write(HERE/'RESULTS.json',summary)
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for name,label in [('memory_attention','three roles'),('memory_six_attention','six roles')]:
        row=next(x for x in rows if x['id']==name);curve=row['inner_curve']
        axes[0].plot([v['epoch'] for v in curve],[v['inner_stop_wmape'] for v in curve],label=label)
    axes[0].set(title='Memory: internal stopping loss',xlabel='Epoch',ylabel='MAE / inner-train mean')
    for name in ('skip_random_iron','skip_pretrain_iron','skip_shuffled_iron'):
        curve=next(x for x in rows if x['id']==name)['inner_curve']
        axes[1].plot([v['epoch'] for v in curve],[v['inner_stop_wmape'] for v in curve],label=name.replace('skip_','').replace('_iron',''))
    axes[1].set(title='Independent Iron encoder: internal stopping',xlabel='Epoch',ylabel='MAE / inner-train mean')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(HERE/'CURVES.png',dpi=150);plt.close(fig)
    print(json.dumps(dict(total_jobs=15,historical=historical,rows=[{k:x[k] for k in ('id','signed_delta_score','signed_control_improvement','signed_parent_delta','delta_vs_single_seed_r09')} for x in rows]),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
