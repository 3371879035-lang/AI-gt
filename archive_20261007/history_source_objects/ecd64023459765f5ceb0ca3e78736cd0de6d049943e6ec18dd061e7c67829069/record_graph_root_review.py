"""Compact root interpretation of the actual fixed graph pair; zero new fits."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
R=Path(__file__).resolve().parents[1];H=R/'model_dream/graph_diffusion'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    r=read(H/'REPORT.json');pair=read(H/'PAIR_COMPLETE.json')
    assert r['actual_fit_calls']==4 and pair['fresh_states']==4 and r['sparse_solves']==2
    assert r['result_class']=='VALID_LOCAL_NEGATIVE' and r['va_truth_decoded']==0
    assert not r['proposed_dev1_eligible'] and not r['automatic_dev1_or_fullfit']
    source=[];curves={};cold={}
    for p in [H/x for x in ('science.py','common.py','packet_prepare.py','fit_worker.py','cold_worker.py','run.py','scorer.py','READY.json','ROOT_GATE.json','PREPARED.json','PAIR_COMPLETE.json','REPORT.json','RESULT_SIGNAL.json')]:
        source.append({'path':str(p.relative_to(R)),'sha256':sha(p)})
    for key,digest in pair['persisted'].items():
        d=H/'PRIVATE'/key;p=d/'PERSISTED.json'
        assert sha(p)==digest
        record=read(p)
        for filename,expected in record['files'].items():assert sha(d/filename)==expected
        cert=read(d/'CURVES.json')
        assert cert['query_metrics_absent']
        curves[key]=cert['certificate']
        entry=pair['cold'][key];p=Path(entry['receipt']);assert sha(p)==entry['sha256']
        c=read(p)
        assert c['persisted_sha256']==digest and c['science_sha256']==r['science_sha256']
        assert c['model_restores']==1 and all(c[x] for x in ('fresh_exact','order_exact','batch_exact'))
        cold[key]={'receipt_sha256':entry['sha256'],'fresh_exact':c['fresh_exact'],
                   'order_exact':c['order_exact'],'batch_exact':c['batch_exact'],'model_restores':1}
    out={'status':'ROOT_REVIEWED_VALID_LOCAL_NEGATIVE_STOP_FIXED_RECIPE',
         'time_utc':datetime.now(timezone.utc).isoformat(),'scope':r['scope'],
         'data_hash':r['matched']['data_hash'],'fit_hash':r['matched']['fit_hash'],
         'query_hash':r['matched']['query_hash'],'science_sha256':r['science_sha256'],
         'fold':'dev0_reused','units':{'Iron':'ton','Time':'minute'},'metrics':r['metrics'],
         'actual_fit_calls':4,'sparse_solves':2,'true_saved_models':4,'fresh_cold_states':4,
         'epochs':0,'new_official_gain':False,'new_candidate':False,'outer_truth_decoded':False,
         'same_stage_control_treatment_and_strong_parent':r['comparison_proof'],
         'root_read_source_and_actual_all_curves':True,'curves':curves,'cold':cold,
         'causal_findings':[
           'Fixed multihop propagation increases internal Time MAE by 1.411396614 minutes versus the exact onehop control.',
           'The numerical system residual is about 1e-15 and graph energy falls; this is an achieved surrogate objective with worse prediction, not an unexecuted mechanism.',
           'The same raw22 onehop representation is already much weaker than the strong parent; this result does not identify geometry, response link or estimator capacity as a unique cause.',
           'A four-fit/four-real-state isolated execution finished in about 16 seconds; delivery engineering improved for this small algorithm but this does not prove general research throughput or score improvement.'
         ],
         'actual_decisions':{'fixed_dev1':'STOP','fullfit_and_zip':'STOP','parameter_or_seed_rescue':'STOP',
             'family_ban':False,'next_mechanism':'Independent proposer absorbs this full feedback; no predetermined geometry menu',
             'astra_reflection':'Assigned immediately after this result, gpt-6-astra ultra'},
         'source_bindings':source,'no_row_labels_predictions_or_coefficients_in_this_report':True}
    p=R/'reviews/GRAPH_ROOT_RESULT_REVIEW.json'
    with p.open('x',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({'status':out['status'],'report_sha256':sha(p),'actual_decisions':out['actual_decisions']}))
if __name__=='__main__':main()
