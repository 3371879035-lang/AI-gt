"""Run only locally after all saved GPU audits and reference scope/hash gates."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def metric(y,p):
    assert p.shape==y.shape and np.isfinite(p).all() and (p>0).all()
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'local_score':float(100-50*w.sum())}
def main():
    c=json.loads((ROOT/'CONTRACT.json').read_text());r=ROOT/'remote_results/runs'
    f=torch.load(ROOT/'private_packets/FIT.pt',map_location='cpu',weights_only=False)
    q=torch.load(ROOT/'private_packets/QUERY_FEATURES.pt',map_location='cpu',weights_only=False)
    reports={};audits={};predictions={};row_sequences=[]
    for arm in 'PCJ':
        audits[arm]=json.loads((r/arm/'AUDIT_COMPLETED.json').read_text());assert audits[arm]['pass']
        report=json.loads((r/arm/'COMPLETED.json').read_text());reports[arm]=report
        assert report['source_contract_sha256']==sha(ROOT/'CONTRACT.json') and report['science_updates']==500
        events=[json.loads(v) for v in (r/arm/'EVENTS.jsonl').read_text().splitlines()]
        assert len(events)==500 and sha(r/arm/'EVENTS.jsonl')==report['events_sha256']
        row_sequences.append([v['batch_indices_sha256'] for v in events])
        for point in report['points']:
            s=point['step'];assert sha(r/arm/f'pred{s:05d}.pt')==point['prediction_sha256']
            assert sha(r/arm/f'step{s:05d}.pt')==point['state_sha256']
            p=torch.load(r/arm/f'pred{s:05d}.pt',map_location='cpu',weights_only=False)
            assert p['query_ids']==q['ids'];predictions[arm,s]=p
    assert row_sequences[0]==row_sequences[1]==row_sequences[2]
    assert torch.equal(predictions['P',0]['query_prediction'],predictions['C',0]['query_prediction'])
    assert torch.equal(predictions['P',0]['query_prediction'],predictions['J',0]['query_prediction'])
    ref=json.loads((ROOT.parent/'steel2/SAME_FIT_FULL_V16_RECEIPT.json').read_text(encoding='utf-8-sig'))
    assert ref['ordered_FIT_equal'] and ref['ordered_query_equal'] and not ref['failed']
    assert sha(ref['prediction']['path'])==ref['prediction']['sha256']
    scope=json.loads((Path(ref['checkpoint_directory'])/'SCOPE.json').read_text())
    assert scope['fit_ids']==f['ids']
    parent=pd.read_csv(ref['prediction']['path']);assert parent.sample_id.tolist()==q['ids']
    gate={'all3_saved_audits_pass':True,'all6_checkpoint_and_prediction_hashes_match':True,'same_init_and500row_sequences':True,
          'fullV16_exact_ordered_FIT_query':True,'source_contract_sha256':sha(ROOT/'CONTRACT.json')}
    (ROOT/'PRE_METRIC_GATE.json').write_text(json.dumps(gate,indent=2))
    # The only query-target open occurs after every above gate; this script is never staged remotely.
    tp=ROOT.parents[1]/'gpu_breakthrough_20261003/metric_only/repeat_f0_inner.npz'
    t=np.load(tp,allow_pickle=False);assert set(t.files)=={'query_ids','query_y'} and t['query_ids'].tolist()==q['ids']
    y=t['query_y'];pm=metric(y,parent[['source_iron','source_time']].to_numpy())
    rows=[];activity={}
    for arm in 'PCJ':
        ev=[json.loads(v) for v in (r/arm/'EVENTS.jsonl').read_text().splitlines()]
        activity[arm]={'first':ev[0],'last':ev[-1],'last100_mean_MAE':float(np.mean([x['MAE_FIT_units'] for x in ev[-100:]])),
            'first100_mean_MAE':float(np.mean([x['MAE_FIT_units'] for x in ev[:100]])),
            'max_clip_fraction':max(x['clip_fraction'] for x in ev),'seconds':reports[arm]['seconds']}
        for s in [0,500]:
            p=predictions[arm,s];m=metric(y,p['query_prediction'].numpy())
            rows.append({'arm':arm,'step':s,'inner':m,'FIT':metric(f['targets'].numpy(),p['FIT_prediction'].numpy()),
                'inner_minus_fullV16':m['local_score']-pm['local_score']})
    result={'scope':'repeat_f0_inner','LOCAL_ONLY':True,'development_inner_reused':True,'rows':rows,'fullV16':pm,
        'activity':activity,'science_updates':1500,'query_truth_kept_local':True,'metric_truth_sha256':sha(tp),
        'gate_sha256':sha(ROOT/'PRE_METRIC_GATE.json'),'all_audits':{a:{'path':str(r/a/'AUDIT_COMPLETED.json'),'sha256':sha(r/a/'AUDIT_COMPLETED.json')} for a in 'PCJ'},
        'contract_sha256':sha(ROOT/'CONTRACT.json'),'observed500_is_not_convergence_or_noise_floor':True,
        'official_score_prediction':None,'qualified_new_ZIP':False}
    (ROOT/'LOCAL_SCORE.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'fullV16':pm,'rows':rows},indent=2))
if __name__=='__main__':main()
