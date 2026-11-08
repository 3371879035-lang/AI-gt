"""Locate which surviving R16 submodel changes on a cold label-only fit."""
import runtime
from runtime import X,XT,load_base
from pathlib import Path
import numpy as np
import joblib,json

if __name__=='__main__':
    root=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102')
    saved=load_base();cold=joblib.load(root/'cold_r16/model16.joblib');rows=[]
    def visit(a,b,path,depth):
        if hasattr(a,'predict') and type(a).__module__ not in ['sklearn.linear_model._ridge','sklearn.decomposition._fastica']:
            # Structural predictors in this chain all accept the original frame.
            if type(a).__module__ in ['model16','model15','model14','round14_model','round12_model','round9_model','round8_model','latent_models']:
                pa=np.asarray(a.predict(XT));pb=np.asarray(b.predict(XT));d=pb-pa
                rows.append(dict(path=path,model=type(a).__module__+'.'+type(a).__name__,
                                 mean_absolute=np.abs(d).mean(axis=0).tolist(),maximum_absolute=np.abs(d).max(axis=0).tolist()))
        if depth==8:return
        for key in ['base','r12','latent','iron','time']:
            if hasattr(a,key) and hasattr(b,key):visit(getattr(a,key),getattr(b,key),path+'.'+key,depth+1)
    visit(saved,cold,'R16',0)
    (root/'cold_r16/component_differences.json').write_text(json.dumps(rows,indent=2),'utf-8')
    print(json.dumps(rows,indent=2),flush=True)
