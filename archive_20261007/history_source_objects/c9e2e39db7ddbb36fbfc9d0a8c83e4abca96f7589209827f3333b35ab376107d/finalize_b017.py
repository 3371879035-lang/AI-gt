"""Finalize a declared risky family; epochs come only from inner selection."""
from pathlib import Path
from datetime import datetime,timezone
import sys,json,hashlib,zipfile
import numpy as np
import pandas as pd
import joblib

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text('utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def check_time():
    if datetime.now(timezone.utc)>=datetime.fromisoformat(read(ROOT/'SETTINGS.json')['stop_at']):
        raise InterruptedError('Authorized stop22:00')
def metric(y,p):
    w=abs(y-p).sum(0)/abs(y).sum(0)
    return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'score':float(100-50*w.sum())}

def main():
    import canonical_parent as cp
    family='B017_canonical_bank_att3_protocol_fixed'
    rows=[read(p) for p in (ROOT/'results').glob(family+'__*.json')]
    assert len(rows)==6 and all(r['protocol_valid'] for r in rows)
    jobs=[read(ROOT/'jobs'/f'{family}__{s}.json') for s in (26093001,26093002)]
    assert all(j['source_hash']==jobs[0]['source_hash'] for j in jobs)
    epochs={s:int(np.floor(np.mean([r['selected_epochs'] for r in rows if r['seed']==s])+.5)) for s in (26093001,26093002)}
    out=ROOT/'final_candidates/B017_ExpertBank_Attention';out.mkdir(parents=True,exist_ok=True)
    freeze={'frozen_at':datetime.now(timezone.utc).isoformat(),'family':family,
        'epochs_from_mean_inner_selection_only':epochs,'seeds_equal_weight':[26093001,26093002],
        'source_hash':jobs[0]['source_hash'],'confirmation_labels_seen_for_selection':False,
        'risk':'Positive mean dev result is confined to one seed-fold; other cases select the exact parent. Not a reliable improvement claim.',
        'provenance_gate_status':'pending official data version documentation; not released for submission'}
    save(out/'FINALIST.json',freeze)
    source=Path(jobs[0]['source_dir']);sys.path.insert(0,str(source))
    import ordinal_models
    from alternative_worker import augment_bank
    runtime=cp.load_file('_canonical_t2_runtime',ROOT/'canonical_source/runtime.py')
    x,y,ids,names,protocol=cp.base.load_dataset(ROOT/'data')
    parent=np.full((len(x),2),np.nan);bank=np.full((len(x),9),np.nan);coverage=np.zeros(len(x),int)
    for fold in jobs[0]['folds']:
        with np.load(fold['parent_path'],allow_pickle=False) as z:ix=z['valid_idx'];parent[ix]=z['valid_pred']
        with np.load(fold['bank_path'],allow_pickle=False) as z:bank[ix]=z['valid_bank']
        coverage[ix]+=1
    fcjob=read(ROOT/'CONFIRMATION_FEATURE_JOB.json')
    done=read(ROOT/'artifacts'/fcjob['job_id']/'DONE.json')
    assert not done['confirmation_metric_computed'] and not done['query_labels_used']
    assert sha(done['features_path'])==done['features_sha256']
    with np.load(done['features_path'],allow_pickle=False) as z:
        tr,va=z['train_idx'],z['valid_idx'];parent[va]=z['parent'];bank[va]=z['bank'];coverage[va]+=1
    assert (coverage==1).all() and np.isfinite(parent).all() and np.isfinite(bank).all()
    augmented=augment_bank(x,bank,parent)
    banknames=['V20Y_time','MDV2_time']+['expert_'+str(s) for s in runtime.SEEDS]+['upstream_260927']
    feature_names=names.tolist()+['expert_delta_'+n for n in banknames]
    config=jobs[0]['config'];conf=[];full=[];training_reports=[]
    for seed in (26093001,26093002):
        check_time();settings={'enabled':epochs[seed]>0,'epochs':epochs[seed]}
        fit=ordinal_models.fit_predict(config,augmented[tr],y[tr],parent[tr],augmented[va],parent[va],feature_names,seed,selected_settings=settings,callback=check_time)
        conf.append(fit['prediction'])
        joblib.dump(fit['model'],out/f'confirmation_model_{seed}.joblib',compress=3)
        training_reports.append({'seed':seed,'epochs':epochs[seed],'confirmation_fit_rows':len(tr),'confirmation_query_rows':len(va),'refit_curves':fit['curves']})
    confirmation_prediction=np.mean(conf,axis=0)
    report={'confirmation_role':'historically reused confirmation; first scoring this run after family and epochs were frozen',
        'parent':metric(y[va],parent[va]),'candidate':metric(y[va],confirmation_prediction),
        'gain_vs_same_local_parent':metric(y[va],confirmation_prediction)['score']-metric(y[va],parent[va])['score'],
        'official_score_used_for_comparison':False,'training':training_reports}
    save(out/'CONFIRMATION.json',report)
    # Final deployment uses the real full-training T2 parameters; never use these
    # full-data parameters to compute purported holdout evidence above.
    full_parent=Path(r'D:\AI+钢铁\research\t2_full_reproduction_20260930\clean_room_final\T2_model_reproduction')
    frame=runtime.read_frame(full_parent/'data','test')
    p,parts=runtime.predict_frame(frame,models=full_parent/'models',return_parts=True)
    _,_,dist=runtime.load_sources()
    upstream=runtime.expert_predict(full_parent/'models/upstream_expert_260927.pt',frame,dist)
    testbank=np.column_stack([parts['v20y'][:,1],parts['mdv2_time'],parts['expert_times'].T,upstream])
    qx=augment_bank(frame[runtime.FEATURES].to_numpy(float),testbank,p)
    for seed in (26093001,26093002):
        check_time();settings={'enabled':epochs[seed]>0,'epochs':epochs[seed]}
        fit=ordinal_models.fit_predict(config,augmented,y,parent,qx,p,feature_names,seed,selected_settings=settings,callback=check_time)
        modelpath=out/f'final_model_{seed}.joblib';joblib.dump(fit['model'],modelpath,compress=3)
        loaded=joblib.load(modelpath).predict(qx,p)
        assert np.array_equal(loaded,fit['prediction'])
        full.append(loaded)
        save(out/f'final_model_{seed}_transform.json',fit['model'].transform_manifest())
    result=np.mean(full,axis=0);check_time()
    assert np.isfinite(result).all() and (result>0).all()
    delta=abs(result-p)
    report.update(final_train_rows=len(y),test_rows=len(frame),test_query_targets_used=False,
        target_units=['tons','minutes'],maximum_change_from_full_parent=delta.max(0).tolist(),
        mean_change_from_full_parent=delta.mean(0).tolist(),model_reload_predictions_exact=True,
        source_hash=jobs[0]['source_hash'],new_official_score=None,
        release_status='local_research_candidate_only_pending_compliance_evidence',
        full_parent_models=str(full_parent/'models'),full_parent_manifest_sha256=sha(full_parent/'models/ARTIFACT_MANIFEST.json'))
    if delta.max()>1e-12:
        csv=out/'result.csv';report['csv_sha256']=runtime.write_result(csv,frame.sample_id,result)
        zpath=out/'求放过_bf_tap_predict_round2.zip'
        with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED) as z:z.write(csv,'result.csv')
        with zipfile.ZipFile(zpath) as z:assert z.namelist()==['result.csv'] and z.read('result.csv')==csv.read_bytes()
        report['local_zip']=str(zpath);report['zip_sha256']=sha(zpath)
    else:report['local_zip']=None;report['reason']='All final predictions identical to parent; no renamed old result.'
    save(out/'CANDIDATE_REPORT.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='training'},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
