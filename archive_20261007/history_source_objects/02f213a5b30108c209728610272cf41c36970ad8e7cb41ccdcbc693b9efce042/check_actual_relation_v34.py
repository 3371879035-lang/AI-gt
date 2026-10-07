"""Actual same-FIT short paired checks; no selection or outer truth access."""
import sys,pickle,time,importlib.util
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'relation_origin_v34';sys.path.insert(0,str(phase))
from relation_model import create,recommended_configs
from router import create as factory
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old_arithmetic=load('actual_v33_for_v34',ROOT/'arithmetic_origin_v33/snapshot/arithmetic_model.py')
old_embedding=load('actual_v28_for_v34',ROOT/'embedding_origin_v28/snapshot/embedding_model.py')
start=time.monotonic();rows=[]
for fold,plan in read(phase/'DATA_MANIFEST.json')['plans'].items():
    if sha(plan['inner'])!=plan['inner_sha256']:raise ValueError('Actual FIT hash')
    d=dict(np.load(plan['inner'],allow_pickle=False));x,y,q=d['fit_x'],d['fit_y'],d['query_x']
    controls=[]
    for c in read(phase/'GRAMMAR.json'):
        if c['method'] not in ('arithmetic_attention','numerical_embedding'):continue
        a=factory(c);b=(old_arithmetic if c['method']=='arithmetic_attention' else old_embedding).create(c)
        if c['method']=='arithmetic_attention':
            a.bind_ids(d['fit_ids'],d['query_ids']);b.bind_ids(d['fit_ids'],d['query_ids'])
        ha=a.fit(x,y,selection=object(),fixed=4);hb=b.fit(x,y,selection=object(),fixed=4)
        if ha!=hb:raise ValueError('Actual historical short full curves/events differ')
        np.testing.assert_array_equal(a.predict(q),b.predict(q))
        controls.append(dict(config=c['id'],full_short_trajectory_exact=True))
    for origin in ('time','direct'):
        paired=[]
        for c in [c for c in recommended_configs() if c['origin']==origin]:
            a=create(c);a.bind_ids(d['fit_ids'],d['query_ids']);h=a.fit(x,y,selection=object(),fixed=4)
            p=a.predict(q);np.testing.assert_array_equal(p,pickle.loads(pickle.dumps(a)).predict(q))
            if origin=='time':np.testing.assert_array_equal(p[:,0],q[:,22])
            else:
                nq=q.copy();nq[:,22:]=np.nan;np.testing.assert_array_equal(p,a.predict(nq))
            first,last=h['curves'][0],h['curves'][-1];ev=h['stage_events']
            if any('selection' in row for row in h['curves']):raise ValueError('Fixed touched selection')
            tg=sum(e['topology_gradient_norm'] for e in ev);rg=sum(e['relation_gradient_norm'] for e in ev)
            if c['mechanism'].startswith('learned'):
                if tg<=0 or last['topology_RMS_movement']<=0:raise ValueError('Inactive shared topology')
            elif tg!=0 or last['topology_RMS_movement']!=0:raise ValueError('Frozen topology moved')
            if c['mechanism']=='learned_fixed_relation':
                if rg!=0 or last['relation_RMS_movement']!=0:raise ValueError('Fixed relation moved')
            elif rg<=0:raise ValueError('Inactive sample relation')
            if c['mechanism']!='unmasked_mean' and sum(e['readout_gradient_norm'] for e in ev)<=0:raise ValueError('Readout inactive')
            if c['mechanism'].endswith('_pc') and not last['energy_after']<last['energy_before']:raise ValueError('PC energy')
            if any(e['closed_edge_mass_max']!=0 for e in ev):raise ValueError('Finite mask saturation observed; review before freeze')
            paired.append(dict(mechanism=c['mechanism'],initial_hash=first['actual_parameter_sha256'],
                initial_aux=first['auxiliary'],updates=len(ev),rows_per_update=[e['rows'] for e in ev],
                topology_gradient=tg,relation_gradient=rg,topology_RMS=last['topology_RMS_movement'],
                graph_edge_changes=last['graph_edge_changes'],PC_movement=last['PC_movement']))
        if len({p['initial_hash'] for p in paired})!=1 or len({p['initial_aux'] for p in paired})!=1:raise ValueError('Pair init/supervision mismatch')
        rows.append(dict(fold=fold,origin=origin,paired=paired,actual_short_controls=controls,query_targets_accessed=False))
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,records=rows,seconds=time.monotonic()-start,
    source_sha256=sha(phase/'relation_model.py'),official_scores_used=False,outer_targets_accessed=False,original689_used=False))
print(dict(passed=True,paired_origins=len(rows),seconds=time.monotonic()-start))
