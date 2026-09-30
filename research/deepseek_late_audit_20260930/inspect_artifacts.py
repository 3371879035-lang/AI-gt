"""Read-only checks of DeepSeek's late ZIPs, source lineage and claimed experiments."""
from pathlib import Path
import sys,json,hashlib,zipfile,io,importlib.util,socket,subprocess
import numpy as np,pandas as pd,joblib

ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1];DS=Path(r'D:\AI+钢铁1')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def csv(p):return pd.read_csv(p,dtype={'sample_id':str})
def main():
    full=REPO/'research/t2_full_reproduction_20260930/clean_room_final/T2_model_reproduction'
    spec=importlib.util.spec_from_file_location('late_audit_t2',REPO/'research/overnight_20260930/canonical_source/runtime.py')
    rt=importlib.util.module_from_spec(spec);spec.loader.exec_module(rt)
    rt.load_sources()
    import ssl
    socket.socket=lambda *a,**kw: (_ for _ in ()).throw(RuntimeError('Network disabled'))
    query=rt.read_frame(full/'data','test')
    pipeline=joblib.load(full/'models/v20y.joblib');e,a=pipeline.parents(query)
    e=np.array([[float(f'{v:.10f}') for v in row] for row in e]);a=np.array([[float(f'{v:.10f}') for v in row] for row in a])
    actual_ch=csv(REPO/'T2_repro_kit/result.csv')
    historical_a=csv(REPO/'work/v19a_iron_v18e_time_20260926/result.csv')
    assert actual_ch.sample_id.tolist()==historical_a.sample_id.tolist()==query.sample_id.astype(str).tolist()
    old_ch=actual_ch.pred_tap_iron.to_numpy(float);old_a=historical_a.pred_tap_iron.to_numpy(float)
    recovered=(2.5*old_a-old_ch)/1.5;step=old_a-recovered
    original_e_path=REPO/'work/v18e_iron_v16_time_20260926/result.csv'
    comparisons={'parameter_v19a_vs_archived_v19a_max_tons':float(np.max(abs(a[:,0]-old_a))),
        'parameter_v18e_vs_algebra_recovery_max_tons':float(np.max(abs(e[:,0]-recovered))),
        'mean_absolute_historical_step_tons':float(np.mean(abs(step))),
        'mean_absolute_historical_step_kg':float(np.mean(abs(step)))*1000,
        'algebra_self_check_is_tautology':True}
    if original_e_path.exists():comparisons['archived_v18e_vs_recovered_max_tons']=float(np.max(abs(csv(original_e_path).pred_tap_iron.to_numpy(float)-recovered)))
    files=[(f'求放过_ironk{k:.1f}_bf_tap_predict_round2.zip',k,'T2') for k in (3,3.5,4)]
    files.extend([('求放过_ironk3.5_x_T2W07b_bf_tap_predict_round2.zip',3.5,'W07b'),('求放过_T2W07b_bf_tap_predict_round2.zip',2.5,'W07b')])
    records=[]
    w07=csv(DS/'research/t2_w07b/va.csv')
    for name,k,time_source in files:
        p=DS/name
        with zipfile.ZipFile(p) as z:
            assert z.namelist()==['result.csv'];payload=z.read('result.csv')
        d=pd.read_csv(io.BytesIO(payload),dtype={'sample_id':str})
        assert list(d.columns)==['sample_id','pred_tap_iron','pred_tap_time_len'] and d.shape==(322,3)
        assert d.sample_id.tolist()==actual_ch.sample_id.tolist() and d.sample_id.is_unique
        assert np.isfinite(d.iloc[:,1:].to_numpy()).all() and (d.iloc[:,1:].to_numpy()>0).all()
        expected_i=recovered+k*step;expected_t=(actual_ch if time_source=='T2' else w07).pred_tap_time_len.to_numpy(float)
        assert np.max(abs(d.pred_tap_iron.to_numpy(float)-expected_i))<1e-8
        assert np.max(abs(d.pred_tap_time_len.to_numpy(float)-expected_t))<1e-8
        true_i=e[:,0]+k*(a[:,0]-e[:,0])
        rec={'file':str(p),'bytes':p.stat().st_size,'zip_sha256':sha(p),'csv_sha256':hashlib.sha256(payload).hexdigest(),
            'rows':322,'column_and_id_order_correct':True,'formula_matches_stored_csv_inputs':True,
            'parameter_based_iron_max_difference_tons':float(np.max(abs(true_i-d.pred_tap_iron.to_numpy(float)))),
            'iron_k':k,'time_source':time_source,'iron_mean_absolute_change_tons':float(np.mean(abs(d.pred_tap_iron.to_numpy(float)-old_ch))),
            'time_mean_absolute_change_minutes':float(np.mean(abs(d.pred_tap_time_len.to_numpy(float)-actual_ch.pred_tap_time_len.to_numpy(float)))),
            'w07b_test_batch_mean_and_cached_prediction_dependency':time_source=='W07b','official_score':None}
        records.append(rec)
    v17path=DS/'research/v17_models/pipeline.joblib';v17meta=read(DS/'research/v17_models/manifest.json')
    v17_csv=csv(DS/'research/v17_result.csv');assert v17_csv.sample_id.tolist()==actual_ch.sample_id.tolist()
    assert sha(v17path)==v17meta['pipeline_sha256']
    v17i=v17_csv.pred_tap_iron.to_numpy(float)
    # V17 has historical pickle names. Use its published source in a separate
    # interpreter instead of replacing the currently pinned T2 imports.
    regen=ROOT/'V17_REGENERATED_PRIVATE.csv'
    v17_script=REPO/'work/v17_bagged_latent_20260925/final_repro/predict.py'
    subprocess.run([r'D:\python\python.exe','-X','utf8','-B',str(v17_script),'--data-dir',str(full/'data'),
        '--model-dir',str(v17path.parent),'--output',str(regen)],capture_output=True,text=True,encoding='utf-8',check=True)
    v17_model_predictions=csv(regen).iloc[:,1:].to_numpy(float)
    v17={'model_sha256':sha(v17path),'csv_sha256':sha(DS/'research/v17_result.csv'),'model_bytes':v17path.stat().st_size,
        'parameter_predictions_max_difference_tons_minutes':np.max(abs(v17_model_predictions-v17_csv.iloc[:,1:].to_numpy(float)),axis=0).tolist(),
        'iron_correlation_with_t2':float(np.corrcoef(v17i,old_ch)[0,1]),'iron_mean_absolute_change_tons':float(np.mean(abs(v17i-old_ch))),
        'correlation_alone_does_not_determine_residual_complementarity':True}
    meta=read(DS/'repro_repo/work/v20y_final_20260926/models/TRAIN.json')
    protocol=read(REPO/'research/overnight_20260930/data/protocol.json')
    validation_counts={f:len(protocol['splits'][f]['valid']) for f in ('dev0','dev1','dev2')}
    assert meta['rows']==2754
    data_matches={n:meta['input_hashes'][n]==sha(full/'data'/n) for n in ('train_samples.csv','train_features.csv')}
    assert all(data_matches.values())
    report={'packages':records,'iron_direction_independent_parameter_checks':comparisons,'v17_reproduction_check':v17,
        'validation_problem':{'strong_parent_training_rows':meta['rows'],'input_data_hashes_match_current_training_data':data_matches,
            'validation_counts':validation_counts,'overshoot_strong_parent_loaded_full_data_model':True,
            'iron_nn_strong_parent_loaded_full_data_model':True,'lineB_strong_parent_loaded_full_data_model':True,
            'all_validation_rows_already_used_by_that_parent_fit':True,
            'local_validation_label_leakage_is_not_proof_of_official_test_label_usage':True},
        'original_experiment_cannot_validate_exact_iron_direction':True,'overshoot_per_fold_scaling_uses_validation_feature_predictions':True,
        'unit_corrections':{'iron':'tons, not kg','time':'minutes, not seconds'},
        'official_data_update_origin_documentation_pending':True,'deepseek_workspace_read_only':True}
    save(ROOT/'ARTIFACT_AUDIT.json',report)
    print(json.dumps({'packages':records,'parameter_checks':comparisons,'v17':v17,'parent_validation_leakage_confirmed':True},ensure_ascii=False))

if __name__=='__main__':main()
