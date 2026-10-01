"""Frozen-recipe stochastic check, explicitly not structural exploration."""
from pathlib import Path
import os
import numpy as np
from common import ROOT,read,write,sha
from run import batch
def run():
    fd=os.open(ROOT/'DRIVER.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        s=read(ROOT/'SESSION.json');coherent=read(ROOT/'COHERENCE_FROZEN.json');entries=[e for e in coherent['entries'] if e['role']=='pc_on'];jobs=[]
        for e in entries:
            for offset in (1,2):
                old=e['job'];jid=f"{e['fold']}_coherent_seed{offset}";jobs.append(dict(old,id=jid,out=str(ROOT/'results'/jid),seed=old['seed']+offset))
        write(ROOT/'SEED_CHECK_FROZEN.json',{'jobs':jobs,'source_sha256':sha(__file__),'purpose':'uncertainty check only; no recipe adaptation or structural claim',
             'no_new_teacher_fits':True,'no_seed_selected_for_deployment':True,'all_seeds_must_be_reported':True})
        stats=batch(jobs);rows=[]
        for f in s['folds']:
            with np.load(f['original_final'],allow_pickle=False) as z:y,va,parent=z['y'].copy(),z['valid_idx'].copy(),z['parent'].copy()
            matching=[e['job'] for e in entries if e['fold']==f['fold']]+[j for j in jobs if j['fold']==f['fold']]
            for j in matching:
                r=read(Path(j['out'])/'RESULT.json')
                with np.load(Path(j['out'])/'prediction.npz',allow_pickle=False) as z:pred=z['prediction'].copy()
                delta=50*(np.abs(y[va,1]-parent[:,1])-np.abs(y[va,1]-pred)).sum()/y[va,1].sum()
                rows.append({'fold':f['fold'],'seed':j['seed'],'delta_total_vs_matched_T2':float(delta),'exact_model_replay':r['exact_model_replay']})
        foldstats=[]
        for f in s['folds']:
            vals=[r['delta_total_vs_matched_T2'] for r in rows if r['fold']==f['fold']]
            foldstats.append({'fold':f['fold'],'mean':float(np.mean(vals)),'std':float(np.std(vals,ddof=1)),'min':float(min(vals)),'max':float(max(vals))})
        report={'status':'FROZEN_SEED_CHECK_COMPLETED','rows':rows,'fold_stats':foldstats,'batch':stats,
            'all_seed_mean':float(np.mean([r['delta_total_vs_matched_T2'] for r in rows])),
            'positive_fits':sum(r['delta_total_vs_matched_T2']>0 for r in rows),'new_fits':len(jobs),
            'historical_outer_reused':True,'followup_recipe_chosen_after_outer_feedback':True,
            'seed_sweep_is_not_structural_research':True,'no_seed_cherry_pick':True,'confirmation_not_opened':True,
            'official_scores_used':False,'submission_created':False,'deployment_parent_changed':False,'local_only':True}
        write(ROOT/'SEED_CHECK_REPORT.json',report);print(report,flush=True)
    finally:(ROOT/'DRIVER.lock').unlink(missing_ok=True)
if __name__=='__main__':run()
