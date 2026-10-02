"""Six actual-FIT paired short gates; no selection/query labels accessed."""
import sys,pickle,time,importlib.util
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'arithmetic_origin_v33';sys.path.insert(0,str(phase))
from arithmetic_model import create,recommended_configs,state_hash
from embedding_model import create as old_create
spec=importlib.util.spec_from_file_location('actual_v28_for_v33',ROOT/'embedding_origin_v28/snapshot/embedding_model.py')
old_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(old_module)
start=time.monotonic();rows=[]
manifest=read(phase/'DATA_MANIFEST.json');old_configs=read(ROOT/'embedding_origin_v28/GRAMMAR.json')
for fold,plan in manifest['plans'].items():
    if sha(plan['inner'])!=plan['inner_sha256']:raise ValueError('Actual data hash')
    d=dict(np.load(plan['inner'],allow_pickle=False));x,y=d['fit_x'],d['fit_y'];query=d['query_x']
    for origin in ('time','direct'):
        paired=[]
        for c in [c for c in recommended_configs() if c['origin']==origin]:
            a=create(c);a.bind_ids(d['fit_ids'],d['query_ids']);h=a.fit(x,y,selection=object(),fixed=4)
            p=a.predict(query);b=pickle.loads(pickle.dumps(a));np.testing.assert_array_equal(p,b.predict(query))
            if origin=='time':np.testing.assert_array_equal(p[:,0],query[:,22])
            else:
                q=query.copy();q[:,22:]=np.nan;np.testing.assert_array_equal(p,a.predict(q))
            first,last=h['curves'][0],h['curves'][-1];ev=h['stage_events']
            if any('selection' in r for r in h['curves']):raise ValueError('Query truth touched')
            if 'product' in c['mechanism'] and sum(e['second_stream_gradient_norm'] for e in ev)<=0:raise ValueError('Inactive arithmetic')
            if c['mechanism'].startswith('prompt') and sum(e['prompt_gradient_norm'] for e in ev)<=0:raise ValueError('Inactive prompt')
            if c['mechanism'].endswith('_pc') and not last['energy_after']<last['energy_before']:raise ValueError('PC energy')
            paired.append(dict(mechanism=c['mechanism'],initial_hash=first['actual_parameter_sha256'],
                initial_aux=first['auxiliary'],updates=len(ev),rows_per_update=[e['rows'] for e in ev],
                second_gradient=sum(e['second_stream_gradient_norm'] for e in ev),prompt_gradient=sum(e['prompt_gradient_norm'] for e in ev),
                PC_movement=last['PC_movement'],exp_saturation_max=max(e['exp_saturation_fraction'] for e in ev)))
        if len({p['initial_hash'] for p in paired})!=1 or len({p['initial_aux'] for p in paired})!=1:raise ValueError('Pair init or supervision')
        control=next(c for c in old_configs if c['id']=='E_direct_learned_periodic_attention')
        a=old_create(control);b=old_module.create(control)
        ha=a.fit(x,y,selection=object(),fixed=4);hb=b.fit(x,y,selection=object(),fixed=4)
        if ha!=hb:raise ValueError('Actual old curve changed')
        np.testing.assert_array_equal(a.predict(query),b.predict(query))
        rows.append(dict(fold=fold,origin=origin,paired=paired,actual_V28_short_control_exact=True,query_targets_accessed=False))
write(phase/'ACTUAL_PRE_FREEZE_GATE.json',dict(passed=True,records=rows,seconds=time.monotonic()-start,
    source_sha256=sha(phase/'arithmetic_model.py'),official_scores_used=False,outer_targets_accessed=False,original689_used=False))
print(dict(passed=True,paired_origins=len(rows),seconds=time.monotonic()-start))
