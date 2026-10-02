"""Six actual FIT paired origins before freeze; no outer target access."""
import sys,pickle,time,importlib.util
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'axial_origin_v30';sys.path.insert(0,str(phase))
from axial_model import Model,recommended_configs
from embedding_model import create as current_old
spec=importlib.util.spec_from_file_location('actual_v28_axial_gate',ROOT/'embedding_origin_v28/snapshot/embedding_model.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
def main():
    started=time.monotonic();rows=[]
    if not read(ROOT/'T2_BASE_AUDIT.json')['valid']:raise ValueError('Actual teacher provenance')
    for fold,plan in read(phase/'DATA_MANIFEST.json')['plans'].items():
        for role in ('inner','outer'):
            if sha(plan[role])!=plan[role+'_sha256']:raise ValueError('Data')
            d=dict(np.load(plan[role],allow_pickle=False));fields={'fit_x','fit_y','fit_ids','query_x','query_ids'}
            if role=='inner':fields|={'selection_y','parent_prediction'}
            if set(d)!=fields or set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Boundary')
        d=dict(np.load(plan['inner'],allow_pickle=False));x,y,q=d['fit_x'],d['fit_y'],d['query_x']
        for name in ('E_direct_learned_periodic_attention','E_direct_learned_periodic_attention_pc'):
            c=next(c for c in read(ROOT/'embedding_origin_v28/GRAMMAR.json') if c['id']==name);c=dict(c,max_steps=4,checkpoints=[0,4])
            a,b=legacy.create(c),current_old(c)
            if a.fit(x,y,fixed=4)!=b.fit(x,y,fixed=4) or not np.array_equal(a.predict(q),b.predict(q)):raise ValueError('Actual V28 control')
        for origin in ('time','direct'):
            pairs=[]
            for mechanism in ('feature_only','alternating','alternating_thinking','alternating_thinking_pc'):
                c=next(c for c in recommended_configs() if c['origin']==origin and c['mechanism']==mechanism)
                m=Model(c);m.bind_ids(d['fit_ids'],d['query_ids']);h=m.fit(x,y,fixed=4,selection=object());p=m.predict(q)
                if not np.array_equal(p,pickle.loads(pickle.dumps(m)).predict(q)):raise ValueError('Saved inference')
                if origin=='time' and not np.array_equal(p[:,0],q[:,22]):raise ValueError('Old Iron')
                if origin=='direct':
                    blind=q.copy();blind[:,22:]=np.nan
                    if not np.array_equal(p,m.predict(blind)):raise ValueError('Parent leakage')
                pairs.append(dict(mechanism=mechanism,initial_hash=h['curves'][0]['actual_parameter_sha256'],
                    initial_aux=h['curves'][0]['auxiliary'],updates=len(h['stage_events']),
                    episode_query_hashes=[e['query_ID_sha256'] for e in h['stage_events']],
                    episode_support_hashes=[e['support_ID_sha256'] for e in h['stage_events']],
                    row_gradient=sum(e['row_attention_gradient_norm'] for e in h['stage_events']),
                    thinking_gradient=sum(e['thinking_gradient_norm'] for e in h['stage_events']),
                    movement=h['curves'][-1]['PC_movement'],energy_before=h['curves'][-1]['energy_before'],energy_after=h['curves'][-1]['energy_after']))
            if len({p['initial_hash'] for p in pairs})!=1 or any(p['episode_query_hashes']!=pairs[0]['episode_query_hashes'] or p['episode_support_hashes']!=pairs[0]['episode_support_hashes'] for p in pairs):raise ValueError('Paired state/exposure')
            if pairs[0]['row_gradient']!=0 or pairs[1]['row_gradient']<=0 or pairs[1]['thinking_gradient']!=0 or pairs[2]['thinking_gradient']<=0:raise ValueError('Inactive mechanism')
            if pairs[2]['initial_aux']!=pairs[3]['initial_aux'] or pairs[3]['movement']<=0 or pairs[3]['energy_after']>pairs[3]['energy_before']:raise ValueError('PC')
            rows.append(dict(fold=fold,origin=origin,paired=pairs,saved_inference_exact=True,actual_V28_short_controls_exact=True,outer_targets_not_accessed=True))
    write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,records=rows,seconds=time.monotonic()-started,official_scores_used=False,outer_query_targets_opened=False,original689_used=False))
    print(dict(passed=True,paired_origins=len(rows),seconds=time.monotonic()-started))
if __name__=='__main__':main()
