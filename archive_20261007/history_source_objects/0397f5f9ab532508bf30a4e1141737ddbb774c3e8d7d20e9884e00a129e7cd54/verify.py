"""Compare model inference to archived T2 outputs; references used only here."""
import argparse,json,hashlib,time
from pathlib import Path
import pandas as pd,numpy as np
from runtime import ROOT,SEEDS,read_frame,predict_frame,write_result

def stats(a,b):
    delta=np.asarray(a,float)-np.asarray(b,float)
    return {'array_equal':bool(np.array_equal(a,b)),'mean_absolute_difference':float(abs(delta).mean()),'maximum_absolute_difference':float(abs(delta).max()),'signed_mean_difference':float(delta.mean())}

def main():
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--reference-kit',type=Path,required=True);args=a.parse_args()
    frame=read_frame(args.data,'test');reference=pd.read_csv(args.reference_kit/'result.csv')
    if frame.sample_id.tolist()!=reference.sample_id.tolist():raise ValueError('Wrong test version / output alignment')
    started=time.perf_counter();pred,parts=predict_frame(frame,return_parts=True)
    actual_hash=write_result(ROOT/'model_result.csv',frame.sample_id,pred);reference_hash=hashlib.sha256((args.reference_kit/'result.csv').read_bytes()).hexdigest()
    report={'kind':'Real model inference using test features; no test labels','rows':len(pred),'inference_seconds':time.perf_counter()-started,'result_sha256':actual_hash,'reference_sha256':reference_hash,'byte_identical':actual_hash==reference_hash,'target_units':['tons','minutes'],'final_iron':stats(pred[:,0],reference.pred_tap_iron.to_numpy(float)),'final_time':stats(pred[:,1],reference.pred_tap_time_len.to_numpy(float)),'experts':{},'official_reevaluation':False}
    for i,s in enumerate(SEEDS):report['experts'][str(s)]=stats(parts['expert_times'][i],np.load(args.reference_kit/'experts'/f'pred_{s}.npz')['pred'][:,1])
    report['historical_baseline_time']=stats(parts['actual_baseline_time'],np.load(args.reference_kit/'baseline/mdv2_time.npz')['base_time'])
    report['original_product_time']=stats(parts['original_product_time'],pd.read_csv(args.reference_kit/'champion/ProductAugmented_322_result.csv').pred_tap_time_len.to_numpy(float))
    w=.034711+.0000005
    report['conservative_score_change_bound_given_fixed_iron']=float(50*np.abs(pred[:,1]-reference.pred_tap_time_len.to_numpy(float)).sum()*(1+w)/reference.pred_tap_time_len.sum())
    target_ref=reference[['pred_tap_iron','pred_tap_time_len']].to_numpy(float)
    report['conservative_score_change_bound_both_targets']=float(50*np.sum(np.abs(pred-target_ref).sum(0)*(1+np.array([.035057,.034711])+.0000005)/target_ref.sum(0)))
    report['fixed_test_numerical_tolerance']=1e-6
    report['fixed_test_numerical_match']=bool(np.allclose(pred,target_ref,rtol=0,atol=1e-6))
    report['tolerance_is_local_check_not_organizer_approval']=True
    # Behavioral checks use the model interface, without test result caches.
    renamed=frame.copy();renamed['sample_id']=['AUDIT_'+str(i) for i in range(len(frame))]
    p2=predict_frame(renamed);report['id_rename_numerical_invariance']=bool(np.array_equal(pred,p2))
    shuffled=frame.sample(frac=1,random_state=921).reset_index(drop=True);ps=predict_frame(shuffled)
    ix={sid:i for i,sid in enumerate(shuffled.sample_id)};aligned=ps[[ix[sid] for sid in frame.sample_id]]
    report['row_reorder_max_difference']=float(np.abs(pred-aligned).max());report['row_reorder_within_1e_4']=bool(np.allclose(pred,aligned,rtol=0,atol=1e-4))
    altered=frame.iloc[:2].copy();altered['coal_rate']=altered['coal_rate']+1.
    pb=predict_frame(frame.iloc[:2].copy());pa=predict_frame(altered)
    report['changed_feature_changes_output']=bool(np.max(abs(pa-pb))>1e-8)
    report['single_row_max_difference']=float(np.max(abs(predict_frame(frame.iloc[:1].copy())[0]-pred[0])))
    (ROOT/'VERIFICATION.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
