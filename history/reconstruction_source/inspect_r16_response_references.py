"""Locate distinct surviving response objects inside the fixed original R16."""
import runtime
from runtime import X,XT,load_base
from pathlib import Path
import numpy as np,json,joblib,hashlib

base=load_base();out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/r16_target_provenance')
seen=set();groups={}
def visit(obj,path):
    if id(obj) in seen:return
    seen.add(id(obj))
    if all(hasattr(obj,k) for k in ['coords','design','p','c','target','mean','std']):
        digest=hashlib.sha256()
        for key in ['p','c','mean','std']:
            digest.update(np.asarray(getattr(obj,key)).tobytes())
        key=digest.hexdigest()
        if key not in groups:groups[key]=dict(object=obj,paths=[])
        groups[key]['paths'].append(path)
    if isinstance(obj,dict):items=obj.items()
    elif isinstance(obj,(tuple,list)):items=enumerate(obj)
    elif hasattr(obj,'__dict__') and not type(obj).__module__.startswith(('numpy','pandas','scipy','sklearn')):items=vars(obj).items()
    else:return
    for key,value in items:visit(value,path+'.'+str(key))
visit(base,'R16')
rows=[]
for index,value in enumerate(groups.values()):
    obj=value['object'];target=obj.target
    ref=base.base.time if target=='time' else base.base.iron
    row=dict(index=index,target=target,model=type(obj).__module__+'.'+type(obj).__name__,paths=value['paths'],
        parameters=len(obj.p),amplitudes=len(obj.c),reference_parameters=len(ref.p))
    if len(obj.p)==len(ref.p):
        row['parameter_max_difference']=float(abs(obj.p-ref.p).max())
        row['amplitude_max_difference']=float(abs(obj.c-ref.c).max())
        row['curve_max_difference']=float(abs(obj.predict(XT)-ref.predict(XT)).max())
        joblib.dump(obj,out/f'reference_{index:02d}.joblib',compress=3)
    rows.append(row)
(out/'response_references.json').write_text(json.dumps(rows,indent=2),'utf-8')
print(json.dumps(rows,indent=2))
