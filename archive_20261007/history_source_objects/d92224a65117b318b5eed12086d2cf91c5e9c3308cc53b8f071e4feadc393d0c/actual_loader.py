"""Reviewed explicit D1 adapter; no execution at import and no teacher fits.

All actual input/teacher reads require load_bound_stage to be called by a
separately root-reviewed engineering/worker entry point. This source is not
an authorization to call it.
"""
import copy,hashlib,importlib.util,json,pathlib,sys
sys.dont_write_bytecode=True
import numpy as np
import torch
from differentiable_world_view import DifferentiableWorldView

HERE=pathlib.Path(__file__).resolve().parent
STORAGE_SHA256='ab932c60c6243c9f1d5cad4f9796ddcdca09d6ebac33ce70798a5e7cab8f8445'
def storage():
    p=HERE/'MODEL_EXECUTION_STORAGE.json'
    if hashlib.sha256(p.read_bytes()).hexdigest()!=STORAGE_SHA256:raise ValueError('immutable D1 storage binding')
    b=json.loads(p.read_text('utf-8'));root=pathlib.Path(b['root']).resolve();data=pathlib.Path(b['data']).resolve();service=pathlib.Path(b['service_readonly']).resolve();store=pathlib.Path(b['output_store']).resolve()
    expected=pathlib.Path(r'D:\AI+钢铁2\research\20261003_causal_reset').resolve()
    if root!=expected or data!=root/'data' or service!=root/'service_objective' or store!=root/'model_execution':raise ValueError('D1 storage outside authorized newroot')
    return root,data,service,store
ROOT,DATA,SERVICE,STORE=storage()

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def ih(rows):return hashlib.sha256(np.asarray(rows,dtype='<i8').tobytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text('utf-8-sig'))

def p1_module():
    source=SERVICE/'service_model_v2.py'
    storage()
    original=read(SERVICE/'ACTUAL_STUDENT_SOURCE_BINDING_V2.json')
    for name,digest in original.items():
        if sha(SERVICE/name)!=digest:raise ValueError('actual P1 dependency changed '+name)
    expected=original['service_model_v2.py']
    if sha(source)!=expected:raise ValueError('approved P1 source changed')
    sys.path.insert(0,str(SERVICE))
    spec=importlib.util.spec_from_file_location('_D1_readonly_P1_adapter',source)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

class FrozenInputTransform:
    def __init__(self,checkpoint,names,dtype):
        self.columns=[names.index(n) for n in checkpoint['recipe']['input_features']]
        self.center=torch.tensor(checkpoint['center'],dtype=torch.float64)
        self.scale=torch.tensor(checkpoint['scale'],dtype=torch.float64)
        self.dtype=dtype
    def __call__(self,x):
        # Exact raw-column order and A-only centering/scaling; original expert
        # forward dtype retained. Cast is graph-safe and inputs have no labels.
        return ((x[:,self.columns].to(torch.float64)-self.center)/self.scale).to(self.dtype)

class BoundStage:
    def __init__(self,names,binding,worlds,reference_binding,reference):
        self.names=list(names);self.binding=binding;self.worlds=worlds
        self.reference_binding=reference_binding;self.reference=reference
        transforms=[];experts=[];provenance=[]
        for branch,w in enumerate(worlds):
            transforms.append([]);experts.append([])
            for ordinal,(expert,checkpoint,entry) in enumerate(zip(w.experts,w.checkpoints,w.binding['entries'])):
                if entry['member']['index']!=ordinal:raise ValueError('canonical direction member order')
                if sha(entry['path'])!=entry['sha256'] or sha(entry['source'])!=entry['source_sha256']:raise ValueError('actual teacher file hash')
                clone=copy.deepcopy(expert).eval()
                dtype=next(clone.parameters()).dtype
                experts[-1].append(clone);transforms[-1].append(FrozenInputTransform(checkpoint,names,dtype))
                provenance.append(dict(branch=branch,ordinal=ordinal,checkpoint_path=entry['path'],checkpoint_sha256=entry['sha256'],
                    source_path=entry['source'],source_sha256=entry['source_sha256'],actual_seed=checkpoint['seed'],original_dtype=str(dtype)))
        def fixed_time(x):
            # Only immutable A-only baselines are evaluated here. BODY graph
            # travels in member_geometry; baseline is intentionally fixed.
            if len({(w.binding['identity'],w.binding['shift']) for w in worlds})!=1:raise ValueError('shared A-only baseline identity')
            value=worlds[0].baseline.predict(x.detach().cpu().numpy())[1]
            values=np.column_stack([value,value,value])
            return torch.tensor(values,dtype=torch.float64,device=x.device)
        self.view=DifferentiableWorldView(experts,np.stack([w.coefficients for w in worlds]),fixed_time,transforms,
            dict(actual_artifacts=provenance,teacher_A=binding['teacher_fit_idx'],C=binding['correction_calibration_idx'],A_only_initial_teacher=True,
                 adapted_BODY_C_not_honest_OOF=True,expert_dtype_unchanged=True,physical_accumulation_dtype='float64',geometry_cache_disabled=True))
        self.theta0=self.view.clone_initial_theta()

    def teacher_hash_backstop(self):
        for e in self.view.provenance['actual_artifacts']:
            if sha(e['checkpoint_path'])!=e['checkpoint_sha256'] or sha(e['source_path'])!=e['source_sha256']:raise ValueError('immutable teacher/source changed')

    def fix_initial_geometry(self,Cx,mean_time,chunk=16):
        if self.view.normalization is not None:raise ValueError('fixed geometry already set')
        raw=[]
        with torch.no_grad():
            for start in range(0,len(Cx),chunk):raw.append(self.view.components(self.theta0,Cx[start:start+chunk])[1])
        raw=torch.cat(raw)
        rms=raw.square().mean(0).sqrt()
        rms=torch.where(rms>1e-12,rms,torch.ones_like(rms))
        self.view.normalization=dict(rms=rms.detach().clone(),mean_time=float(mean_time))
        return self.view.normalization

    def predict(self,theta,beta,X,chunk=16):
        times=[]
        with torch.no_grad():
            for start in range(0,len(X),chunk):times.append(self.view.functional_predict(theta,beta,X[start:start+chunk]))
        time=torch.cat(times).cpu().numpy()
        iron,_=self.reference.predict(X.detach().cpu().numpy())
        prediction=np.column_stack([iron,time])
        if not np.isfinite(prediction).all() or (prediction<=0).any():raise FloatingPointError('final D1 serving')
        return prediction

    def parity(self,X):
        with torch.no_grad():anchors,raw=self.view.components(self.theta0,X)
        actual_anchor=anchors.cpu().numpy();actual_raw=raw.cpu().numpy()
        original_anchor=np.column_stack([w.anchor(X.cpu().numpy())[1] for w in self.worlds])
        original_raw=np.stack([w.raw_features(X.cpu().numpy()) for w in self.worlds],axis=1)
        def compare(a,b):return dict(max_abs=float(abs(a-b).max()),bitwise_equal=bool(np.array_equal(a,b)),strict_1e_8=bool(np.allclose(a,b,rtol=0,atol=1e-8)),compatible_1e_3=bool(np.allclose(a,b,rtol=0,atol=1e-3)))
        return dict(anchor=compare(actual_anchor,original_anchor),physical_HEAD_JVP=compare(actual_raw,original_raw),dtype_changed=False,
                    physical_accumulation_dtype='float64_same_as_P1',sources_members=len(self.view.provenance['actual_artifacts']))

def load_bound_stage(config,fit_X,query_X,names):
    """No fitting and no labels accepted. Reuse actual P1 scope/hash verifier."""
    storage()
    mod=p1_module()
    binding,worlds=mod.load_stage_worlds(config,np.asarray(fit_X),np.asarray(query_X),names)
    reference_binding=read(SERVICE/'REFERENCE_BINDINGS.json')[ih(config['fit_idx'])]
    reference=mod.Baseline(reference_binding,names)
    if len(worlds)!=3 or any(len(w.checkpoints)!=19 for w in worlds):raise ValueError('actual complete57')
    A=set(binding['teacher_fit_idx']);C=set(binding['correction_calibration_idx'])
    if A&C or A|C!=set(config['fit_idx']) or set(config['fit_idx'])&set(config['query_idx']):raise ValueError('A/C/query isolation')
    for w in worlds:
        if set(w.binding['teacher_fit_idx'])!=A or set(w.binding['correction_calibration_idx'])!=C:raise ValueError('all57 common A/C')
    result=BoundStage(names,binding,worlds,reference_binding,reference);result.teacher_hash_backstop();return result
