"""Actual FIT-only engineering gates before immutable V28 source freeze."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys
import pickle
import importlib.util
import time
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'embedding_origin_v28'
sys.path.insert(0,str(phase))
from embedding_model import Model,recommended_configs,state_hash
from sequential_model import create as current_old
spec=importlib.util.spec_from_file_location('actual_v25_gate',ROOT/'sequential_origin_v25/snapshot/sequential_model.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)


def main():
    start=time.monotonic();records=[]
    if not read(ROOT/'T2_BASE_AUDIT.json')['valid']:raise ValueError('Actual parent audit required')
    plans=read(phase/'DATA_MANIFEST.json')['plans']
    for fold,plan in plans.items():
        # Outer arrays contain no target for query; only hash/field/role gates.
        for role in ('inner','outer'):
            if sha(plan[role])!=plan[role+'_sha256']:raise ValueError('Actual data hash')
            d=dict(np.load(plan[role],allow_pickle=False))
            keys={'fit_x','fit_y','fit_ids','query_x','query_ids'}
            if role=='inner':keys|={'selection_y','parent_prediction'}
            if set(d)!=keys or set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Physical FIT/query isolation')
            if role=='inner' and not np.array_equal(d['query_x'][:,22:],d['parent_prediction']):raise ValueError('Actual query parent')
        data=dict(np.load(plan['inner'],allow_pickle=False));x,y=data['fit_x'],data['fit_y'];q=data['query_x']
        for origin in ('time','direct'):
            ordinary=next(c for c in read(ROOT/'sequential_origin_v25/GRAMMAR.json') if c['id']==f'S_{origin}_uniform')
            ordinary=dict(ordinary,max_steps=4,checkpoints=[0,4])
            a=legacy.create(ordinary);b=current_old(ordinary)
            ha=a.fit(x,y,fixed=4);hb=b.fit(x,y,fixed=4)
            if ha!=hb or not np.array_equal(a.predict(q),b.predict(q)) or state_hash(a.net.state_dict())!=state_hash(b.net.state_dict()):
                raise ValueError('Actual historical short-control trajectory')
            cs=[]
            for rep in ('fixed_periodic','learned_periodic'):
                c=next(c for c in recommended_configs() if c['origin']==origin and c['representation']==rep and c['backbone']=='mlp')
                m=Model(c);h=m.fit(x,y,fixed=4,selection=object())
                if not np.array_equal(m.predict(q),pickle.loads(pickle.dumps(m,protocol=5)).predict(q)):
                    raise ValueError('Actual model serialization')
                if not np.array_equal(m.pre.center,x[:,:21].mean(0)) or not np.array_equal(m.pre.categories,np.unique(x[:,21])):
                    raise ValueError('Actual FIT-only statistics')
                if origin=='time' and not np.array_equal(m.predict(q)[:,0],q[:,22]):raise ValueError('Old Iron')
                if origin=='direct':
                    blind=q.copy();blind[:,22:]=np.nan
                    if not np.array_equal(m.predict(blind),m.predict(q)):raise ValueError('Direct reads parent')
                cs.append(dict(representation=rep,initial_hash=h['curves'][0]['actual_parameter_sha256'],
                               preprocessing_hash=m.preprocessing_sha256,updates=len(h['stage_events']),
                               frequency_motion=h['curves'][-1]['frequency_RMS_motion'],
                               frequency_gradient_sum=sum(e['frequency_gradient_norm'] for e in h['stage_events'])))
            if cs[0]['initial_hash']!=cs[1]['initial_hash'] or cs[0]['preprocessing_hash']!=cs[1]['preprocessing_hash'] or cs[0]['updates']!=cs[1]['updates']:
                raise ValueError('Actual paired initialization/statistics/budget')
            if cs[0]['frequency_motion']!=0 or cs[1]['frequency_motion']<=0:raise ValueError('Frequency state not active/frozen correctly')
            paired=[]
            for backbone in ('attention','attention_pc'):
                c=next(c for c in recommended_configs() if c['origin']==origin and c['representation']=='learned_periodic' and c['backbone']==backbone)
                m=Model(c);h=m.fit(x,y,fixed=4,selection=object())
                if not np.array_equal(m.predict(q),pickle.loads(pickle.dumps(m,protocol=5)).predict(q)):raise ValueError('Actual PC saved inference')
                paired.append(dict(backbone=backbone,initial_hash=h['curves'][0]['actual_parameter_sha256'],
                                   initial_aux=h['curves'][0]['auxiliary_reconstruction'],
                                   updates=len(h['stage_events']),state_RMS=h['curves'][-1]['state_update_RMS'],
                                   energy_before=h['curves'][-1]['reconstruction_energy_before'],energy_after=h['curves'][-1]['reconstruction_energy_after']))
            if paired[0]['initial_hash']!=paired[1]['initial_hash'] or paired[0]['initial_aux']!=paired[1]['initial_aux']:
                raise ValueError('Actual Attention/PC exposure/init mismatch')
            if paired[0]['state_RMS']!=0 or paired[1]['state_RMS']<=0 or paired[1]['energy_after']>paired[1]['energy_before']+1e-12:
                raise ValueError('Actual latent correction')
            records.append(dict(fold=fold,origin=origin,actual_V25_short_control_exact=True,periodic_controls=cs,
                                attention_PC_controls=paired,query_targets_not_accessed=True,saved_inference_exact=True))
    write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,records=records,seconds=time.monotonic()-start,
          official_scores_used=False,outer_query_targets_opened=False,original689_used=False))
    print(dict(actual_FIT_gates=True,paired_origins=len(records),seconds=time.monotonic()-start))


if __name__=='__main__':main()
