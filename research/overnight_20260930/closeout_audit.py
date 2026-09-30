"""Bounded closeout: recompute local evidence and archive only source/aggregates."""
from pathlib import Path
from datetime import datetime, timezone
import json, hashlib, zipfile, sys, os, subprocess
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
def read(p): return json.loads(Path(p).read_text('utf-8'))
def save(p, obj): Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    rows = [read(p) for p in sorted((ROOT/'results').glob('B017*.json'))]
    assert len(rows)==24 and all(r['protocol_valid'] for r in rows)
    summary=[]; max_error=0.; groups={}; curves=[]
    for r in rows:
        with np.load(r['predictions_path'], allow_pickle=False) as z:
            assert sha(r['predictions_path'])==r['prediction_hash']
            wp=abs(z['truth']-z['parent']).sum(0)/abs(z['truth']).sum(0)
            wc=abs(z['truth']-z['pred']).sum(0)/abs(z['truth']).sum(0)
            error=max(abs(wp[1]-r['metrics']['parent_test']),abs(wc[1]-r['metrics']['test']))
            max_error=max(max_error,float(error))
        c=read(r['curves_path'])
        assert c['outer_labels_used_for_selection'] is False
        item={k:r[k] for k in ('experiment_id','seed','split','parent_id','parent_recipe_hash','source_hash','selected_epochs')}
        item.update(parent_wmape_time=float(wp[1]),child_wmape_time=float(wc[1]),score_gain=float(50*(wp.sum()-wc.sum())))
        summary.append(item); groups.setdefault(r['experiment_id'],[]).append(item)
        if r['selected_epochs']>0:
            curves.append({'experiment_id':r['experiment_id'],'seed':r['seed'],'split':r['split'],'selection':c['selection'],'refit':c['refit'],'same_weights_step_ablation':r.get('same_weights_step_ablation')})
    aggregate={k:{'records':len(v),'mean_score_gain':float(np.mean([i['score_gain'] for i in v])),
                   'positive_cases':sum(i['score_gain']>1e-12 for i in v),'selected_epochs':[i['selected_epochs'] for i in v],
                   'seed_mean_gains':{str(s):float(np.mean([i['score_gain'] for i in v if i['seed']==s])) for s in (26093001,26093002)}} for k,v in groups.items()}
    review={'reviewed_at':datetime.now(timezone.utc).isoformat(),'valid_fold_records':24,'invalid_prefit_jobs_excluded':6,
        'max_recomputed_metric_error':max_error,'aggregate':aggregate,'fold_metrics':summary,'representative_curves':curves,
        'conclusion':'Signal confined to one seed/fold. Predictive-coding inference steps do not improve the selected Attention case. Historical confirmation did not preserve the tiny mean development gain.',
        'next_hypothesis_not_queued':'Replace extrapolated point-parent error correction with independently supervised specialist distribution inference; do not deepen this failed residual branch or select seeds using confirmation.',
        'scope':'Matched canonical seven-network local parent only. Historical reused splits, not official or new independent evaluation.'}
    assert max_error<1e-12
    save(ROOT/'REVIEW_B017.json',review)
    st=read(ROOT/'SUPERVISOR_STATE.json')
    jobs={r['job_id'] for r in rows}
    jobs.update(p.stem for p in (ROOT/'status').glob('B017*.json'))
    jobs.add(read(ROOT/'CONFIRMATION_FEATURE_JOB.json')['job_id'])
    st['reviewed_jobs']=sorted(set(st['reviewed_jobs'])|jobs)
    st.update(last_action='B017 final review, actual candidate inference and negative historical confirmation recorded; no further exploration tonight.',last_review_at=review['reviewed_at'])
    save(ROOT/'SUPERVISOR_STATE.json',st)
    out=ROOT/'final_candidates/B017_ExpertBank_Attention'; report=read(out/'CANDIDATE_REPORT.json')
    with zipfile.ZipFile(report['local_zip']) as z:
        assert z.namelist()==['result.csv'] and z.read('result.csv')==(out/'result.csv').read_bytes()
    frame=pd.read_csv(out/'result.csv')
    assert frame.shape==(322,3) and frame.iloc[:,0].is_unique
    assert np.isfinite(frame.iloc[:,1:].to_numpy()).all() and (frame.iloc[:,1:].to_numpy()>0).all()
    assert sha(out/'result.csv')==report['csv_sha256'] and sha(report['local_zip'])==report['zip_sha256']
    # New-process offline inference from model parameters, no cached predictions.
    job=read(ROOT/'jobs/B017_canonical_bank_att3_protocol_fixed__26093001.json')
    sys.path.insert(0,job['source_dir'])
    import joblib, socket, canonical_parent as cp
    from alternative_worker import augment_bank
    socket.socket=lambda *a,**kw: (_ for _ in ()).throw(RuntimeError('network blocked'))
    runtime=cp.load_file('_closeout_t2_runtime', ROOT/'canonical_source/runtime.py')
    base=Path(report['full_parent_models']).parent
    query=runtime.read_frame(base/'data','test')
    p,parts=runtime.predict_frame(query,models=base/'models',return_parts=True)
    _,_,dist=runtime.load_sources()
    upstream=runtime.expert_predict(base/'models/upstream_expert_260927.pt',query,dist)
    bank=np.column_stack([parts['v20y'][:,1],parts['mdv2_time'],parts['expert_times'].T,upstream])
    qx=augment_bank(query[runtime.FEATURES].to_numpy(float),bank,p)
    pred=np.mean([joblib.load(out/f'final_model_{s}.joblib').predict(qx,p) for s in (26093001,26093002)],axis=0)
    repro=out/'independent_reproduction.csv'; runtime.write_result(repro,query.sample_id,pred)
    assert sha(repro)==report['csv_sha256']
    verification={'schema':list(frame.columns),'rows':322,'unique_ids':322,'id_order_matches_query':frame.iloc[:,0].astype(str).tolist()==query.sample_id.astype(str).tolist(),
        'new_process_model_inference_csv_exact':True,'network_blocked':True,'test_labels_used':False,'csv_sha256':sha(repro),'zip_sha256':report['zip_sha256']}
    assert verification['id_order_matches_query']
    save(out/'PACKAGE_VERIFICATION.json',verification)
    gate=read(ROOT/'compliance/COMPLIANCE_GATES.json')
    gate['canonical_parent_addendum']={'actual_T2_parent_established_for_B017':True,'source':'REVIEW_B016_CANONICAL_PARENT.json','old_B001_B015_claims_still_limited':True}
    gate['unresolved_release_items']=[x for x in gate['unresolved_release_items'] if not x.startswith('For new research candidates, actual T2-equivalent parent comparison')]
    gate['updated_at']=datetime.now(timezone.utc).isoformat();save(ROOT/'compliance/COMPLIANCE_GATES.json',gate)
    counts={}
    for f in (ROOT/'status').glob('*.json'):
        key=read(f)['status'];counts[key]=counts.get(key,0)+1
    final={'recorded_at':datetime.now(timezone.utc).isoformat(),'authorized_stop':'2026-09-30T22:00:00+08:00','job_counts':counts,
        'last_batch':aggregate,'candidate':report,'package_verification':verification,
        'recommendation':'Do not promote as improved or verified submission-ready; confirmation slightly negative and required official origin evidence pending.',
        'official_best_receipt_unchanged':96.5116,'old_parent_scope_corrected':True,'true_canonical_cold_fits':24,
        'research_loop':'Codex authored feedback-driven structural changes; CPU daemon executed them. Not a claim of full Dream-RSI/RRSI paper reproduction.',
        'publication':'Source and aggregate evidence only. Raw data, row-level arrays, models and result packages retained locally.',
        'closed':False}
    save(ROOT/'FINAL_REPORT_20260930.json',final)
    print(json.dumps({'aggregate':aggregate,'verification':verification,'counts':counts},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
