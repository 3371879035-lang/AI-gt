"""Exact19 forward graph only. No FIT method, labels, data loader or old cache writes."""
import anchor_common as c
def checked(item):
    if c.sha(item['path'])!=item['sha256']:raise ValueError('Read-only constituent drift')
    return item['path']
class FullFunction:
    def __init__(self,stage):
        import numpy as np,torch
        self.np,self.torch=np,torch;self.stage=stage
        inventory=c.read(c.H.parent/'BUNDLE_INVENTORY.json');key='selection' if stage=='selected' else 'refit'
        self.bundle=inventory['stages'][key];meta,_=c.stage_boundary(stage)
        self.fit_ids=meta['stage_boundary']['fit_ids'];self.query_ids=meta['stage_boundary']['query_ids']
        if self.bundle['fit_count']!=len(self.fit_ids) or self.bundle['query_count']!=len(self.query_ids):raise ValueError('Exact current-stage teacher')
        for artifact in self.bundle['canonical_artifacts']:checked(artifact)
        self.runtime=c.load(c.H/'sealed/canonical_source/runtime.py','_anchor_canonical_runtime')
        self.recipe=c.read(c.H/'sealed/W07_RECIPE.json');self.pool=[]
        for entry in self.bundle['mutable13']:
            path=checked(entry['checkpoint']);checked(entry['metadata']);source=checked(entry['source'])
            d=c.load(source,'_anchor_pool_distribution_'+entry['member'])
            z=torch.load(path,map_location='cpu',weights_only=True)
            recipe=d.validate_recipe(z['recipe'])
            model=d._model(len(recipe['input_features']),np.ones((2,2)),z['cols'],recipe,z['seed'])
            model.load_state_dict(z['state_dict']);model.eval()
            self.pool.append((model,z,recipe))
        self.pool_checkpoint_deserializations=13;self.canonical_forward_calls=0
    def predict(self,x,names,ids,role):
        np,torch=self.np,self.torch
        if role=='supervised_self_fit_anchor':
            if list(ids)!=self.fit_ids:raise ValueError('Self-FIT function only exact ordered FIT; not honest OOF')
        elif role=='excluded_query':
            if len(ids)!=len(set(ids)) or set(ids)&set(self.fit_ids) or not set(ids)<=set(self.query_ids):raise ValueError('All query labels excluded from every component')
        else:raise ValueError('Explicit selfFIT versus excludedquery role')
        if x.shape!=(len(ids),22) or list(names)!=self.runtime.FEATURES:raise ValueError('Exact raw22 feature order')
        import pandas as pd
        frame=pd.DataFrame(x,columns=names);frame.insert(0,'sample_id',ids)
        parent,parts=self.runtime.predict_frame(frame,models=self.bundle['canonical_directory']+'/models',return_parts=True)
        self.canonical_forward_calls+=1;members=list(parts['expert_times'])
        for model,z,recipe in self.pool:
            arr=x[:,[names.index(n) for n in recipe['input_features']]]
            arr=(arr-np.asarray(z['center']))/np.asarray(z['scale'])
            with torch.no_grad():out=np.concatenate([model(torch.tensor(arr[i:i+recipe['batch_size']],dtype=torch.float32)).numpy() for i in range(0,len(arr),recipe['batch_size'])])
            members.append(out[:,0,1] if out.ndim==3 else out[:,0])
        matrix=np.asarray(members,float);roles=self.recipe['roles']
        # Original arithmetic order is required for actual exact cache replay.
        raw=.5*(.7*parts['actual_baseline_time']+.3*matrix[roles['base6']].mean(0))+.5*matrix[roles['top16']].mean(0)
        pred=np.column_stack((parent[:,0],raw));pred[:,1]-=self.bundle['calibration_shift_minutes']
        if not np.isfinite(pred).all() or (pred<=0).any():raise ValueError('Finite positive full function')
        return pred
