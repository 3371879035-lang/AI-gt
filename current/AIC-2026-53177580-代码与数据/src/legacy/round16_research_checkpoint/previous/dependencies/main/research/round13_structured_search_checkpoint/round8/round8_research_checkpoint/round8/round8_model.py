"""Round-eight predictor: frozen round-seven base plus three response corrections.

The mixture/step choices are development-set selections, not independently
validated estimates of an entire search procedure. Every .fit call uses only
its explicit X/y arguments and fixed configuration; no sample identifiers.
"""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
PRE=ROOT.parent/'round7_research_checkpoint'
if str(PRE/'work') not in sys.path:sys.path.insert(0,str(PRE/'work'))
from round7_model import Round7Regressor,FEATURES
from warped_model import WarpedShape
from geometry_model import GeometryCorrection

class Round8Regressor:
    def __init__(self,config=None):
        self.config=json.loads((ROOT/'round8_config.json').read_text()) if config is None else config
    def fit(self,X,y):
        X=X[FEATURES]; y=np.asarray(y,dtype=float)
        self.base=Round7Regressor().fit(X,y)
        self.corrections=[]
        for entry in self.config['corrections']:
            kw=entry['model']; target=kw['target']
            reference=self.base.base.time_scale if target=='time' else self.base.base.iron_center
            yt=np.log(y[:,1]) if target=='time' else np.log(y[:,0])-.38*np.log(y[:,1])
            model=WarpedShape(**kw).fit(X,yt,reference,weights=y[:,1 if target=='time' else 0])
            self.corrections.append((target,entry['step'],model))
        if 'geometry' in self.config:
            g=self.config['geometry'];self.geometry=GeometryCorrection(**{k:v for k,v in g.items() if k!='step'}).fit(X,y,self.base.predict(X))
        return self
    def predict(self,X):
        X=X[FEATURES]; p=self.base.predict(X);delta=np.zeros_like(p)
        for target,step,model in self.corrections:
            reference=self.base.base.time_scale if target=='time' else self.base.base.iron_center
            d=model.predict(X)-reference.predict(X)
            if target=='time':delta+=step*np.column_stack([.38*d,d])
            else:delta[:,0]+=step*d
        if 'geometry' in self.config:delta+=self.config['geometry']['step']*self.geometry.predict(X)
        return p*np.exp(delta)
