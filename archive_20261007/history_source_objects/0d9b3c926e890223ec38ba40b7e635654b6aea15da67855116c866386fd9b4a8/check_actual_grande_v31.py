"""Six actual FIT paired engineering origins, before independent freeze."""
import sys,time,pickle,importlib.util
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'grande_origin_v31';sys.path.insert(0,str(phase))
from grande_model import Model,recommended_configs
from embedding_model import create as oldfactory
oldpath=ROOT/'embedding_origin_v28/snapshot/embedding_model.py'
if sha(oldpath)!=sha(phase/'embedding_model.py'):raise ValueError('Actual prior source binding')
spec=importlib.util.spec_from_file_location('actual_v28_history',oldpath)
history=importlib.util.module_from_spec(spec);spec.loader.exec_module(history)

def main():
    started=time.monotonic();rows=[];plans=read(phase/'DATA_MANIFEST.json')['plans']
    for fold,plan in plans.items():
        if sha(plan['inner'])!=plan['inner_sha256']:raise ValueError('Actual FIT source')
        d=dict(np.load(plan['inner'],allow_pickle=False));x,y,q=d['fit_x'],d['fit_y'],d['query_x']
        # Do not access selection targets during this pre-freeze engineering gate.
        for c in read(phase/'GRAMMAR.json'):
            if c['method']!='numerical_embedding':continue
            a=oldfactory(c);a.fit(x,y,fixed=4)
            b=history.create(c);b.fit(x,y,fixed=4)
            if not np.array_equal(a.predict(q),b.predict(q)):raise ValueError('Actual V28 short control')
        for origin in ('time','direct'):
            pairs=[]
            for mechanism in ('fixed_uniform','learned_uniform','learned_global','learned_leaf'):
                c=next(c for c in recommended_configs() if c['origin']==origin and c['mechanism']==mechanism)
                m=Model(c);m.bind_ids(d['fit_ids'],d['query_ids']);h=m.fit(x,y,fixed=4,selection=object());p=m.predict(q)
                if not np.array_equal(p,pickle.loads(pickle.dumps(m)).predict(q)):raise ValueError('Save/load')
                if origin=='time' and not np.array_equal(p[:,0],q[:,22]):raise ValueError('Old Iron')
                if origin=='direct':
                    blind=q.copy();blind[:,22:]=np.nan
                    if not np.array_equal(p,m.predict(blind)):raise ValueError('Parent leakage')
                pairs.append(dict(mechanism=mechanism,initial_parameter_sha256=h['curves'][0]['actual_parameter_sha256'],
                    initial_training=h['curves'][0]['training'],updates=len(h['stage_events']),
                    reference_unchanged=all(e['reference_unchanged'] for e in h['stage_events']),
                    threshold_movement=h['curves'][-1]['threshold_RMS_movement'],
                    response_movement=h['curves'][-1]['response_RMS_movement'],
                    global_weight_movement=h['curves'][-1]['global_weight_RMS_movement'],
                    leaf_weight_movement=h['curves'][-1]['leaf_weight_RMS_movement'],
                    feature_gradient=sum(e['feature_gradient_norm'] for e in h['stage_events']),
                    path_mass_exact=all(row['hard_path_mass_exact'] for row in h['curves'])))
            if len({r['initial_parameter_sha256'] for r in pairs})!=1 or any(r['initial_training']!=pairs[0]['initial_training'] for r in pairs):raise ValueError('Matched origin')
            if any(r['updates']!=4 or not r['reference_unchanged'] or not r['path_mass_exact'] for r in pairs):raise ValueError('Budget/reference/path')
            if pairs[0]['threshold_movement']!=0 or pairs[0]['feature_gradient']!=0 or any(r['threshold_movement']<=0 or r['feature_gradient']<=0 for r in pairs[1:]):raise ValueError('Routing inactive')
            if pairs[2]['global_weight_movement']<=0 or pairs[3]['leaf_weight_movement']<=0 or any(r['response_movement']<=0 for r in pairs):raise ValueError('Response/weight inactive')
            rows.append(dict(fold=fold,origin=origin,paired=pairs,actual_old_controls_checked=True,query_targets_not_accessed=True))
    write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,records=rows,seconds=time.monotonic()-started,outer_targets_opened=False,official_score_used=False,original689_used=False))
    print(dict(passed=True,paired_origins=len(rows),seconds=time.monotonic()-started))
if __name__=='__main__':main()
