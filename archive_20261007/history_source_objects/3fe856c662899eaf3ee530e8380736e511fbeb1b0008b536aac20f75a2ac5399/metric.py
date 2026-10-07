"""Read outer truth only after every blind result and frozen-selection gate."""
from pathlib import Path
import numpy as np
from common import read,save,sha,verify_sources
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent if HERE.name=='snapshot' else HERE
def metric(y,p):
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()))
def run():
    session=read(ROOT/'SESSION.json');state=read(ROOT/'STATE.json');verify_sources(session)
    if state['stage']!='outer' or len(state['outer_jobs'])!=3:raise ValueError('All three frozen outer jobs required')
    records=[]
    for jp in state['outer_jobs']:
        job=read(jp);out=Path(job['out']);r=read(out/'RESULT.json');frozen=read(job['frozen_selection_path'])
        if sha(job['frozen_selection_path'])!=job['frozen_selection_sha256'] or frozen['selected_settings']!=job['selected_settings'] or r['selected_settings']!=job['selected_settings']:raise ValueError('Selection altered after freeze')
        for stem in ('model','prediction','curves'):
            if sha(r[stem+'_path'])!=r[stem+'_sha256']:raise ValueError('Blind artifact changed')
        if r['job_sha256']!=sha(jp) or r['source_hashes']!=session['sources']:raise ValueError('Blind source mismatch')
        z=np.load(job['context'],allow_pickle=False);p=np.load(r['prediction_path'],allow_pickle=False)
        if sha(job['context'])!=job['context_sha256'] or 'selection_y' in z.files or 'query_y' in z.files or not np.array_equal(p['query_ids'],z['query_ids']):raise ValueError('Blind worker roles invalid')
        if not np.array_equal(p['prediction'][:,0],z['query_parent'][:,0]):raise ValueError('Iron altered')
        plan=session['plans'][job['fold']]
        if sha(plan['outer_T2_prediction_path'])!=plan['outer_T2_prediction_sha256']:raise ValueError('Actual T2 control changed')
        records.append((job,plan,p))
    save(ROOT/'PRE_METRIC_GATE.json',dict(passed=True,all_three_blind_artifacts_hash_checked=True,
        own_inner_settings_frozen=True,query_labels_physically_absent_from_all_outer_worker_inputs=True,
        Iron_exact=True,source_hashes=session['sources'],outer_truth_read=False,
        scope='Minimal equation-equivalent C063 seed261001 control; unused training-parent OOF diagnostics omitted, not full858 protocol'))
    scores=[]
    for job,plan,p in records:
        if sha(plan['metric_truth_path'])!=plan['metric_truth_sha256']:raise ValueError('Metric truth binding changed')
        truth=np.load(plan['metric_truth_path'],allow_pickle=False)
        if not np.array_equal(truth['query_ids'],p['query_ids']):raise ValueError('Metric query IDs differ')
        y=truth['query_y'];candidate=metric(y,p['prediction']);parent=metric(y,p['parent']);t2=metric(y,np.load(plan['outer_T2_prediction_path'],allow_pickle=False))
        scores.append(dict(fold=job['fold'],selected_settings=job['selected_settings'],candidate=candidate,actual_W07_parent=parent,
            actual_T2=t2,delta_vs_W07=candidate['score']-parent['score'],delta_vs_T2=candidate['score']-t2['score']))
    save(ROOT/'REPORT.json',dict(status='complete_LOCAL_ONLY',records=scores,mean_delta_vs_W07=float(np.mean([r['delta_vs_W07'] for r in scores])),
        mean_delta_vs_T2=float(np.mean([r['delta_vs_T2'] for r in scores])),own_same_FIT_same_recipe_warm_member=True,
        new_seed_sweep=False,original_archived_single_seed=261001,historical_development_folds_reused=True,
        candidate_not_official_C063_export_reproduced=True,official_receipts_not_used=True,full_nested_858_protocol=False))
    print({'complete':True,'mean_delta_vs_W07':float(np.mean([r['delta_vs_W07'] for r in scores]))})
if __name__=='__main__':run()
