"""Actual FIT controls/identity/isolation gates; no outer target read."""
import sys,pickle,time,importlib.util
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'retrieval_origin_v29';sys.path.insert(0,str(phase))
from retrieval_model import Model,recommended_configs,state_hash
from embedding_model import create as current_old
spec=importlib.util.spec_from_file_location('actual_v28_retrieval_gate',ROOT/'embedding_origin_v28/snapshot/embedding_model.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)


def main():
    started=time.monotonic();rows=[]
    if not read(ROOT/'T2_BASE_AUDIT.json')['valid']:raise ValueError('Actual legal teacher provenance')
    for fold,plan in read(phase/'DATA_MANIFEST.json')['plans'].items():
        for role in ('inner','outer'):
            if sha(plan[role])!=plan[role+'_sha256']:raise ValueError('Data identity')
            d=dict(np.load(plan[role],allow_pickle=False));fields={'fit_x','fit_y','fit_ids','query_x','query_ids'}
            if role=='inner':fields|={'selection_y','parent_prediction'}
            if set(d)!=fields or set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Physical label boundary')
        d=dict(np.load(plan['inner'],allow_pickle=False));x,y,q=d['fit_x'],d['fit_y'],d['query_x']
        for name in ('E_direct_learned_periodic_attention','E_direct_learned_periodic_attention_pc'):
            c=next(c for c in read(ROOT/'embedding_origin_v28/GRAMMAR.json') if c['id']==name)
            c=dict(c,max_steps=4,checkpoints=[0,4]);a=legacy.create(c);b=current_old(c)
            if a.fit(x,y,fixed=4)!=b.fit(x,y,fixed=4) or not np.array_equal(a.predict(q),b.predict(q)):raise ValueError('Actual V28 short trajectory')
        for origin in ('time','direct'):
            pairs=[]
            for mechanism in ('fixed_label','dynamic_label','dynamic_difference','dynamic_difference_pc'):
                c=next(c for c in recommended_configs() if c['origin']==origin and c['mechanism']==mechanism)
                m=Model(c);m.bind_ids(d['fit_ids'],d['query_ids']);h=m.fit(x,y,fixed=4,selection=object())
                p=m.predict(q)
                if not np.array_equal(p,pickle.loads(pickle.dumps(m,protocol=5)).predict(q)):raise ValueError('Actual saved inference')
                if origin=='time' and not np.array_equal(p[:,0],q[:,22]):raise ValueError('Old Iron')
                if origin=='direct':
                    blind=q.copy();blind[:,22:]=np.nan
                    if not np.array_equal(p,m.predict(blind)):raise ValueError('Direct parent leakage')
                if not np.array_equal(m.pre.center,x[:,:21].mean(0)):raise ValueError('Non-FIT normalization')
                if any(not r['FIT_self_label_excluded'] for r in h['curves']):raise ValueError('FIT self label')
                pairs.append(dict(mechanism=mechanism,initial_hash=h['curves'][0]['actual_parameter_sha256'],
                    preprocessing_hash=m.preprocessing_sha256,initial_aux=h['curves'][0]['auxiliary'],
                    initial_indices=h['curves'][0]['memory_index_sha256'],updates=len(h['stage_events']),
                    turnover=h['curves'][-1]['neighbor_set_turnover'],key_gradient=sum(e['key_gradient_norm'] for e in h['stage_events']),
                    difference_gradient=sum(e['difference_gradient_norm'] for e in h['stage_events']),
                    state_RMS=h['curves'][-1]['query_state_RMS'],energy_before=h['curves'][-1]['energy_before'],energy_after=h['curves'][-1]['energy_after']))
            if len({a['initial_hash'] for a in pairs})!=1 or len({a['preprocessing_hash'] for a in pairs})!=1 or len({a['updates'] for a in pairs})!=1:raise ValueError('Paired init/stat/exposure')
            if pairs[0]['initial_indices']!=pairs[1]['initial_indices'] or pairs[0]['turnover']!=0 or pairs[1]['turnover']<=0:raise ValueError('Actual support mechanism inactive')
            if pairs[1]['difference_gradient']!=0 or pairs[2]['difference_gradient']<=0:raise ValueError('Difference values inactive')
            if pairs[2]['initial_aux']!=pairs[3]['initial_aux'] or pairs[3]['state_RMS']<=0 or pairs[3]['energy_after']>pairs[3]['energy_before']:raise ValueError('Matched PC state/energy')
            rows.append(dict(fold=fold,origin=origin,paired=pairs,query_targets_not_accessed=True,saved_inference_exact=True,actual_V28_short_controls_exact=True))
    write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,records=rows,seconds=time.monotonic()-started,
        official_scores_used=False,outer_query_targets_opened=False,original689_used=False))
    print(dict(actual_FIT_gates=True,paired_origins=len(rows),seconds=time.monotonic()-started))


if __name__=='__main__':main()
