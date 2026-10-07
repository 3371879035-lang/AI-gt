"""Exploratory repeated-development follow-up, not a new holdout claim.

The Product sign/magnitude PC hypothesis was selected after observing outer
feedback. Steps/mix still come exclusively from previously saved inner traces.
The PC-off ablation holds those settings fixed; no outer retuning is possible.
"""
from pathlib import Path
import os,time
import numpy as np
from common import ROOT,read,write,sha
from run import batch

def run():
    fd=os.open(ROOT/'DRIVER.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        s=read(ROOT/'SESSION.json');oldjobs=read(ROOT/'FROZEN_REFIT_JOBS.json');source=ROOT.parent/'self_dream_t2_20261001'
        graph={'family':'product','input':'expert_contrast','head':'sign_magnitude','pc':True};jobs=[];entries=[]
        for f,original in zip(s['folds'],oldjobs):
            tree=read(source/'controllers'/f"{f['fold']}_TREE.json");node=next(n for n in tree if n['graph']==graph)
            for role in ('pc_on','pc_off'):
                cfg=dict(graph,pc=role=='pc_on')
                if cfg==original['graph'] and original['steps']==node['selected_steps'] and original['mix']==node['mix']:
                    j=original;reused=True
                else:
                    jid=f"{f['fold']}_coherent_{role}";j=dict(original,id=jid,graph=cfg,steps=node['selected_steps'],mix=node['mix'],out=str(ROOT/'results'/jid));jobs.append(j);reused=False
                entries.append({'fold':f['fold'],'role':role,'job':j,'existing_result_reused':reused})
        freeze={'entries':entries,'hypothesis_selected_after_outer_feedback':True,'settings_from_inner_only':True,
            'paired_ablation_same_steps_and_mix':True,'reused_development_outer':True,'fresh_confirmation':False,
            'new_jobs':len(jobs),'controller_sha256':sha(__file__)}
        write(ROOT/'COHERENCE_FROZEN.json',freeze);stats=batch(jobs);rows=[];paired=[]
        for f in s['folds']:
            with np.load(f['original_final'],allow_pickle=False) as z:y,va,parent=z['y'].copy(),z['valid_idx'].copy(),z['parent'].copy()
            predictions={}
            for e in [e for e in entries if e['fold']==f['fold']]:
                j=e['job'];r=read(Path(j['out'])/'RESULT.json')
                with np.load(Path(j['out'])/'prediction.npz',allow_pickle=False) as z:prediction=z['prediction'].copy()
                predictions[e['role']]=prediction;diff=np.abs(y[va,1]-parent[:,1])-np.abs(y[va,1]-prediction)
                delta=float(50*diff.sum()/y[va,1].sum())
                rows.append({'fold':f['fold'],'role':e['role'],'steps':j['steps'],'mix':j['mix'],'delta_total_vs_matched_T2':delta,
                    'exact_model_replay':r['exact_model_replay'],'existing_result_reused':e['existing_result_reused']})
            difference=np.abs(y[va,1]-predictions['pc_off'])-np.abs(y[va,1]-predictions['pc_on'])
            paired.append({'fold':f['fold'],'pc_on_minus_pc_off':float(50*difference.sum()/y[va,1].sum())})
        report={'status':'EXPLORATORY_COHERENCE_ABLATION_COMPLETED','rows':rows,'paired':paired,'batch':stats,
            'pc_on_mean_delta':float(np.mean([r['delta_total_vs_matched_T2'] for r in rows if r['role']=='pc_on'])),
            'pc_off_mean_delta':float(np.mean([r['delta_total_vs_matched_T2'] for r in rows if r['role']=='pc_off'])),
            'pc_effect_mean':float(np.mean([r['pc_on_minus_pc_off'] for r in paired])),
            'outer_feedback_used_to_choose_this_followup_hypothesis':True,'no_outer_hyperparameter_selection':True,
            'new_online_fits':len(jobs),'reused_result_count':len(entries)-len(jobs),'confirmation_not_opened':True,
            'deployment_parent_changed':False,'submission_created':False,'local_only':True}
        write(ROOT/'COHERENCE_REPORT.json',report);print(report,flush=True)
    finally:(ROOT/'DRIVER.lock').unlink(missing_ok=True)
if __name__=='__main__':run()
