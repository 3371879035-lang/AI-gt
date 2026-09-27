"""Frozen R06 confirmation recomputation; no fitting or candidate tuning."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'structural_dream_20260927_r06_confirm'
sys.path.insert(0,str(BASE))
import research as r

def main():
    p=BASE/'runs/confirmation';protocol=r.read(p/'PROTOCOL.json');batch=r.read(p/'BATCH.json')
    r.verify_hashes(protocol['inputs']);r.verify_hashes(batch['source_hashes'])
    sys.path.insert(0,str(r.DATA.parent));import core
    y=core.read_train(r.DATA)[['tap_iron','tap_time_len']].to_numpy(float)[protocol['fold']['valid']]
    assert len(y)==689
    with np.load(protocol['fold']['path']) as a:mdv2=a['pred'].copy()
    raw={};curves={};boundaries=[]
    for j in batch['jobs']:
        q=p/'jobs'/j['id'];result=r.read(q/'result.json')
        raw[j['id']]=r.verify_result(j,result,protocol,q/'prediction.npz')
        if j['kind']=='reference':
            old=ROOT/'structural_dream_20260927_r04_confirm/runs/confirmation/jobs'/j['id']/'prediction.npz'
            with np.load(old) as a:np.testing.assert_array_equal(raw[j['id']],a['raw'])
        elif 'sparse_residual' in j['id']:
            m=result['learner'];inner=m['inner'];stop=set(m['inner_stop_indices'])
            assert set(inner['main']['main_training_indices']).isdisjoint(stop)
            assert set(inner['main']['main_selection_train_indices']).isdisjoint(stop)
            assert set(inner['main']['main_selection_stop_indices']).isdisjoint(stop)
            assert m['main_state_before']==m['main_state_after']
            assert inner['main_state_before']==inner['main_state_after']
            curves[j['id']]=m
            boundaries.append(dict(id=j['id'],main_frozen=True,nested_stop_isolated=True,selected_epoch=m['residual_selected_epochs']))
    reference=mdv2.copy();reference[:,1]=.5*mdv2[:,1]+.5*np.mean([raw[f'champion_expert_{s}'] for s in [260927,260928]],axis=0)[:,1]
    bm=r.metric(y,reference);pred={};rows=[]
    for seed in [260927,260928]:
        c=f'E_exact_control_s{seed}';ident=f'E_exact_sparse_residual_s{seed}'
        np.testing.assert_array_equal(raw[c],raw[f'champion_expert_{seed}'])
        with np.load(p/'jobs'/ident/'prediction.npz') as a,np.load(p/'jobs'/c/'prediction.npz') as b:
            np.testing.assert_array_equal(a['main_eval_predictions'],b['raw'])
            np.testing.assert_array_equal(a['main_train_predictions'],b['train_predictions'])
        pred[ident]=r.deploy(raw[ident],reference,mdv2,'time')
        cm=r.metric(y,pred[ident]);control=r.metric(y,r.deploy(raw[c],reference,mdv2,'time'))
        rows.append(dict(id=ident,metrics=cm,delta_vs_two_seed_reference=cm['score']-bm['score'],delta_vs_same_seed_main=cm['score']-control['score']))
    pooled=r.metric(y,np.mean(list(pred.values()),axis=0))
    result=dict(reference=bm,rows=rows,candidate=pooled,delta=pooled['score']-bm['score'],
        boundaries=boundaries,exact_current_main_preserved=True,historical_confirmation_reused=True,
        official_best=96.5067,official_candidate_score=None,
        warning='Exploratory reused-data comparison, not an untouched holdout or official-score forecast.')
    r.write(BASE/'POOLED_REVIEW.json',result);r.write(BASE/'CURVES.json',curves)
    for name in ['BATCH.json','PROTOCOL.json','FEEDBACK.json']:
        dst=BASE/'evidence/confirmation'/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((p/name).read_bytes())
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
