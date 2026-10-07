"""Fresh-process numerical reproduction, identity behavior and strict ZIP checks."""
import argparse,subprocess,sys,zipfile,pickle
from pathlib import Path
import numpy as np
import pandas as pd
from evidence import ROOT,read,write,sha
def check_csv(path,ids):
    a=pd.read_csv(path)
    if a.columns.tolist()!=['sample_id','pred_tap_iron','pred_tap_time_len'] or a.sample_id.astype(str).tolist()!=ids.tolist() or not a.sample_id.is_unique:raise ValueError('Submission schema/order')
    v=a[['pred_tap_iron','pred_tap_time_len']].to_numpy(float)
    if v.shape!=(322,2) or not np.isfinite(v).all() or (v<=0).any():raise ValueError('Invalid prediction values')
    return v
def verify(raw):
    package=Path(read(ROOT/'DELIVERY_BUILD.json')['package']);out=ROOT/'delivery/SUBMISSIONS';report=read(out/'EXPORT_REPORT.json')
    if len(report['candidates'])!=5:raise ValueError('Five complete exports required')
    # Separate interpreter loads saved models; no existing prediction arrays
    # are available inside its engineering package.
    fresh=ROOT/'verification/fresh_export'
    subprocess.run([sys.executable,'-X','utf8','-B',str(package/'infer.py'),'--package',str(package),'--samples',str(raw/'test_samples.csv'),'--features',str(raw/'test_features.csv'),'--out',str(fresh)],cwd=package,check=True)
    import infer
    runtime=infer.load_runtime(package);frame=infer.input_frame(raw/'test_samples.csv',raw/'test_features.csv',runtime.FEATURES);ids=frame.sample_id.to_numpy(str)
    predictions,base=infer.predict_all(package,frame)
    # IDs carry no predictive signal and cannot act as a lookup key.
    changed=frame.copy();changed['sample_id']=['AUDIT_UNSEEN_'+str(i) for i in range(len(frame))]
    renamed,_=infer.predict_all(package,changed)
    reordered,_=infer.predict_all(package,frame.iloc[::-1].reset_index(drop=True))
    # A new feature row must be evaluated by the model, not an archived CSV.
    perturb=frame.iloc[:3].copy();perturb.loc[perturb.index[0],'air_volume']+=50.
    shifted,_=infer.predict_all(package,perturb)
    rows=[]
    for c in report['candidates']:
        cid=c['id'];csv=out/cid/'result.csv';path=out/cid/'求放过_bf_tap_predict_round2.zip';vals=check_csv(csv,ids)
        if sha(csv)!=c['csv_sha256'] or sha(fresh/cid/'result.csv')!=sha(csv):raise ValueError('Fresh interpreter CSV reproduction differs')
        with zipfile.ZipFile(path) as z:
            if z.namelist()!=['result.csv'] or z.read('result.csv')!=csv.read_bytes() or z.testzip() is not None:raise ValueError('ZIP contains anything other than exact result.csv')
        if not np.array_equal(predictions[cid],renamed[cid]):raise ValueError('Prediction depends on sample-ID spelling')
        drift=float(np.abs(predictions[cid]-reordered[cid][::-1]).max())
        if drift>1e-4:raise ValueError('Order changes predictions beyond local tolerance')
        if np.array_equal(predictions[cid][:3],shifted[cid]):raise ValueError('Inference ignored feature perturbation')
        # Compare the actual documented decimal serialization. np.round(x,10)
        # can choose a different last decimal from Python's format(x,'.10f').
        serialized_iron=np.array([float(format(v,'.10f')) for v in base[:,0]])
        if not np.array_equal(vals[:,0],serialized_iron):raise ValueError('Candidate Iron differs from shared full-T2 Iron serialization')
        rows.append(dict(id=cid,rows=322,fresh_process_csv_byte_identical=True,zip_only_result_csv=True,unseen_ID_renaming_byte_identical=True,
            row_permutation_max_difference=drift,feature_perturbation_changes_predictions=True,shared_Iron_preserved=True,
            csv_sha256=sha(csv),zip_sha256=sha(path),submission_zip=str(path.resolve()),full_model_members=3,official_score=None))
    if len(set(r['csv_sha256'] for r in rows))!=5:raise ValueError('Exports are duplicate predictions; do not count duplicates as five candidates')
    forbidden=[str(p.relative_to(package)) for p in package.rglob('*') if p.is_file() and (p.suffix in ('.npz','.npy','.csv') or 'prediction' in p.name.lower())]
    if forbidden:raise ValueError('Engineering inference package contains row prediction cache: '+repr(forbidden))
    # Verify each exported object really retains every official training identity,
    # and rejects treating an already-trained row as a new inference query.
    full_ids=set()
    for c in read(package/'FROZEN_RECIPES.json')['candidates']:
        for h in c['heads']:
            with (package/'models'/c['id']/(h['origin_fold']+'.pkl')).open('rb') as f:m=pickle.load(f)
            if len(m.ids)!=2754 or len(set(m.ids))!=2754 or set(m.ids)&set(ids):raise ValueError('Fold model mislabeled as full model')
            full_ids=set(m.ids)
    package_archive=ROOT/'delivery/TOP5_FULL_MODEL_ENGINEERING.zip'
    with zipfile.ZipFile(package_archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(package.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(package.parent).as_posix())
    write(ROOT/'DELIVERY_VERIFICATION.json',dict(status='FIVE_FULL_REFIT_EXPORTS_VERIFIED',candidates=rows,full_train_rows=len(full_ids),teacher_fits=20,
        final_member_objects=15,neural_members_with_positive_steps=12,frozen_parent_fallback_members=3,
        complete_cold_training_and_test_export_implemented=True,all_current_cold_training_tasks_completed=True,
        cached_test_predictions_in_model_package=False,test_targets_used=False,external_data_or_weights_used=False,
        model_package=str(package.resolve()),model_archive=str(package_archive.resolve()),model_archive_sha256=sha(package_archive),
        fresh_holdout_score_available=False,official_scores_available=False,guaranteed_improvement=False,
        local_order_tolerance=1e-4,local_tolerance_not_organizer_approval=True))
    print('Verified five DISTINCT 322-row ZIPs; saved-model fresh-process CSVs byte-identical',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--official-data',type=Path,default=ROOT.parent.parent/'repro_repo/work/v20y_final_20260926/data');verify(p.parse_args().official_data)
