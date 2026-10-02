"""Actual FIT-only paired execution, no inner or outer query targets read."""
import sys,time,pickle,importlib.util
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'column_origin_v32';sys.path.insert(0,str(phase))
from column_model import Model,recommended_configs
from embedding_model import create as oldfactory
oldpath=ROOT/'embedding_origin_v28/snapshot/embedding_model.py'
if sha(oldpath)!=sha(phase/'embedding_model.py'):raise ValueError('Actual V28 source binding')
spec=importlib.util.spec_from_file_location('actual_v28_history',oldpath);history=importlib.util.module_from_spec(spec);spec.loader.exec_module(history)

def main():
    started=time.monotonic();rows=[]
    for fold,plan in read(phase/'DATA_MANIFEST.json')['plans'].items():
        if sha(plan['inner'])!=plan['inner_sha256']:raise ValueError('Actual FIT data')
        d=dict(np.load(plan['inner'],allow_pickle=False));x,y,q=d['fit_x'],d['fit_y'],d['query_x']
        for c in read(phase/'GRAMMAR.json'):
            if c['method']!='numerical_embedding':continue
            a=oldfactory(c);b=history.create(c);a.fit(x,y,fixed=4);b.fit(x,y,fixed=4)
            if not np.array_equal(a.predict(q),b.predict(q)):raise ValueError('Actual short history control')
        for origin in ('time','direct'):
            pairs=[]
            for mechanism in ('row_only','induced_column','length_scaling','query_scaling','query_scaling_pc'):
                c=next(c for c in recommended_configs() if c['origin']==origin and c['mechanism']==mechanism)
                m=Model(c);m.bind_ids(d['fit_ids'],d['query_ids']);h=m.fit(x,y,fixed=4,selection=object());p=m.predict(q)
                if not np.array_equal(p,pickle.loads(pickle.dumps(m)).predict(q)):raise ValueError('Saved inference')
                if origin=='time' and not np.array_equal(p[:,0],q[:,22]):raise ValueError('Old Iron')
                if origin=='direct':
                    blind=q.copy();blind[:,22:]=np.nan
                    if not np.array_equal(p,m.predict(blind)):raise ValueError('Parent slots')
                pairs.append(dict(mechanism=mechanism,initial_hash=h['curves'][0]['actual_parameter_sha256'],
                    initial_aux=h['curves'][0]['auxiliary'],episode_query_hashes=[e['query_ID_sha256'] for e in h['stage_events']],
                    episode_support_hashes=[e['support_ID_sha256'] for e in h['stage_events']],
                    column_gradient=sum(e['column_gradient_norm'] for e in h['stage_events']),
                    inducing_gradient=sum(e['inducing_gradient_norm'] for e in h['stage_events']),
                    scaling_gradient=sum(e['query_scaling_gradient_norm'] for e in h['stage_events']),
                    movement=h['curves'][-1]['PC_movement'],energy_before=h['curves'][-1]['energy_before'],energy_after=h['curves'][-1]['energy_after']))
            if len({p['initial_hash'] for p in pairs})!=1 or any(p['episode_query_hashes']!=pairs[0]['episode_query_hashes'] or p['episode_support_hashes']!=pairs[0]['episode_support_hashes'] for p in pairs):raise ValueError('Paired state/exposure')
            if pairs[0]['column_gradient']!=0 or any(p['column_gradient']<=0 or p['inducing_gradient']<=0 for p in pairs[1:]):raise ValueError('Column inactive')
            if pairs[3]['scaling_gradient']<=0 or pairs[4]['scaling_gradient']<=0:raise ValueError('Query-aware scaling inactive')
            if pairs[3]['initial_aux']!=pairs[4]['initial_aux'] or pairs[4]['movement']<=0 or pairs[4]['energy_after']>pairs[4]['energy_before']:raise ValueError('PC')
            rows.append(dict(fold=fold,origin=origin,paired=pairs,actual_V28_short_controls_exact=True,query_targets_accessed=False))
    write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,records=rows,seconds=time.monotonic()-started,official_scores_used=False,outer_targets_accessed=False,original689_used=False))
    print(dict(passed=True,paired_origins=len(rows),seconds=time.monotonic()-started))
if __name__=='__main__':main()
