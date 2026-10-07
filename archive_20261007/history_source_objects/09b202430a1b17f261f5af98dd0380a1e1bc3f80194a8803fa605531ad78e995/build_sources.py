"""Write new frozen dependencies; all original files remain untouched."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'history_crossfit'/'snapshot'
for n in ('rfr_model.py','worker.py','full_export.py'):(ROOT/n).write_bytes((OLD/n).read_bytes())
worker=(ROOT/'worker.py').read_text(encoding='utf-8')
anchor="        result['curves_sha256']=sha(out/'CURVES.json')"
worker=worker.replace(anchor,"        import sys\n        result['high_precision_fallbacks']=getattr(sys.modules.get('high_precision'),'EVENTS',[])\n        result['original_head_stationarity_threshold']=1e-8\n"+anchor)
(ROOT/'worker.py').write_text(worker,encoding='utf-8')
s=(OLD/'legacy_rfr.py').read_text(encoding='utf-8')
s=s.replace('    iterations=[];stats=[]','    iterations=[];stats=[];fallbacks=[]')
s=s.replace("            else:raise FloatingPointError('Head Armijo failed')","            else:\n                from high_precision import refine\n                wk,record=refine(d,target[:,k],wk,penalty,kind,delta);record.update(target=k,reason='original_Armijo_failed');fallbacks.append(record);break")
s=s.replace("        if stationarity>1e-8:raise FloatingPointError('Nonstationary head: '+str(stationarity))","        if stationarity>1e-8:\n            from high_precision import refine\n            original_stationarity=stationarity\n            wk,record=refine(d,target[:,k],wk,penalty,kind,delta);record.update(target=k,reason='original_stationarity_failed',original_stationarity=original_stationarity);fallbacks.append(record)\n            r=d@wk-target[:,k];_,g,_=loss_derivatives(r,kind,delta)\n            stationarity=float(np.max(np.abs(d.T@g/n+penalty*wk)))\n            if stationarity>1e-8:raise FloatingPointError('Original threshold still failed')")
old="    return w,dict(newton_iterations=iterations,head_stationarity=stats,\n                  head_objective=float(sum(loss_derivatives(d@w-target,kind,delta)[0].mean(0))+.5*np.sum(penalty[:,None]*w*w)))"
new="    info=dict(newton_iterations=iterations,head_stationarity=stats,\n                  head_objective=float(sum(loss_derivatives(d@w-target,kind,delta)[0].mean(0))+.5*np.sum(penalty[:,None]*w*w)))\n    if fallbacks:info['high_precision_fallbacks']=fallbacks\n    return w,info"
if old not in s:raise ValueError('Missing original result anchor')
s=s.replace(old,new);(ROOT/'legacy_rfr.py').write_text(s,encoding='utf-8')
ex=(ROOT/'full_export.py').read_text(encoding='utf-8')
ex=ex.replace("('rfr_model.py','legacy_rfr.py','full_export.py')","('rfr_model.py','legacy_rfr.py','high_precision.py','full_export.py')")
ex=ex.replace("('rfr_model.py','legacy_rfr.py','full_export.py','RECIPE.json','FIT.npz','QUERY.npz')","('rfr_model.py','legacy_rfr.py','high_precision.py','full_export.py','RECIPE.json','FIT.npz','QUERY.npz')")
(ROOT/'full_export.py').write_text(ex,encoding='utf-8')
print('New sources written; original snapshots not edited')
