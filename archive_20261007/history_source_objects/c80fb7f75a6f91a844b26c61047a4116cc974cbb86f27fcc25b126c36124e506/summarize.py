"""Recompute comparisons from frozen local predictions; never official scores."""
from pathlib import Path
from collections import defaultdict
import numpy as np
from runner import ROOT,read,save,sha,now
from worker import metric
def summarize():
    groups=defaultdict(list);w07={}
    for fold in ('dev0','dev1','dev2'):
        done=read(ROOT/'artifacts'/f'W07b_baseline_{fold}'/'DONE.json')
        if done:
            if sha(done['prediction_path'])!=done['prediction_sha256']:raise ValueError('W07 baseline digest changed')
            with np.load(done['prediction_path'],allow_pickle=False) as a:
                w07[fold]={k:a[k].copy() for k in a.files}
    for p in sorted((ROOT/'results').glob('*.json')):
        r=read(p)
        if not r.get('protocol_valid'):continue
        with np.load(r['predictions_path'],allow_pickle=False) as a:
            truth,pred,parent,idx=[a[k].copy() for k in ('truth','pred','parent','valid_idx')]
        cm,pm=metric(truth,pred),metric(truth,parent)
        with np.load(ROOT/'data/parents'/r['split']/'predictions.npz',allow_pickle=False) as a:
            if not np.array_equal(idx,a['valid_idx']):raise ValueError('T2 baseline rows differ')
            t2m=metric(truth,a['valid_pred'])
        if abs(cm['score']-r['metrics']['test_full']['score'])>1e-10:raise ValueError('Raw prediction/metric mismatch')
        result={'fold':r['split'],'seed':r['seed'],'metrics':cm,'T2_metrics':t2m,'score_delta_T2':cm['score']-t2m['score'],
            'actual_parent_metrics':pm,'actual_parent_recipe_hash':r['parent_recipe_hash'],
            'score_delta_same_parent':cm['score']-pm['score'],
            'selected_epochs':r['selected_epochs'],'selected_iterations':r.get('selected_iterations',r['selected_epochs']),
            'selected_settings':r.get('selected_settings',{}),'source_hash':r['source_hash'],'record_hash':sha(p),'local_only':True}
        if r['split'] in w07:
            b=w07[r['split']]
            if not np.array_equal(idx,b['valid_idx']):raise ValueError('W07 baseline rows differ')
            wp=b['valid_pred'];wm=metric(truth,wp);result.update(W07b_metrics=wm,score_delta_W07b=cm['score']-wm['score'])
        groups[r['experiment_id']].append(result)
    summaries=[]
    for eid,rows in groups.items():
        complete=len({r['fold'] for r in rows})==3
        summary={'experiment_id':eid,'completed':complete,'rows':rows,'mean_delta_T2':float(np.mean([r['score_delta_T2'] for r in rows])),
            'same_fold_W07b_available':all('score_delta_W07b' in r for r in rows),
            'zero_epoch_folds':sum(r['selected_iterations']==0 for r in rows),'seed_count':len({r['seed'] for r in rows})}
        if summary['same_fold_W07b_available']:summary['mean_delta_W07b']=float(np.mean([r['score_delta_W07b'] for r in rows]))
        summaries.append(summary)
    result={'created_at':now().isoformat(),'status':'LOCAL ONLY','scientific_learning_mechanisms':len(summaries),
        'canonical_T2_exact_recipe':True,'W07b_folds_rebuilt':sorted(w07),'numerical_score_differences_below_1e_minus_5_are_not_learning':True,
        'official_receipts_not_inputs':True,'historical_dev_partitions_reused':True,'no_promotion_from_single_seed_local_mean':True,
        'comparison_scope':'Both references scored on exactly the same held-out rows; actual parent recipe recorded per result. W07-origin children use newly reconstructed nested W07 train/selection teachers, never the outer-only benchmark for fitting.',
        'summaries':summaries}
    save(ROOT/'LOCAL_SUMMARY.json',result)
    print(__import__('json').dumps({'W07b_folds':sorted(w07),'models':[{'id':s['experiment_id'],'complete':s['completed'],'dT2':s['mean_delta_T2'],'dW07b':s.get('mean_delta_W07b')} for s in summaries]},ensure_ascii=False))
if __name__=='__main__':summarize()
