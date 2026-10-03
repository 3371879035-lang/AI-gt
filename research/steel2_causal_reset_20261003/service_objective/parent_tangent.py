"""Frozen complete19 physical parent BODY/readout JVP sketch plus LAD MAP.

Finite rank projection only. Parent already learned current-fit labels; this
is not honest OOF, an infinite NTK, or a predictive Bayesian median.
"""
import hashlib,json,pathlib,types
import numpy as np
import torch
from torch.func import functional_call,jvp
from stage_binding import Baseline,load_stage,sha,ih
from lad_map import solve_lad

RANK = 32
DIRECTION_SEED = 261003
CHUNK = 64
ARMS = ('anchor','body','head')
HERE = pathlib.Path(__file__).resolve().parent

def direction(member, name, tensor, ordinal):
    """Stable signs depend on geometry/identity, never tensor values or rows."""
    if not 0 <= ordinal < RANK:
        raise ValueError('direction ordinal')
    key = json.dumps([DIRECTION_SEED,ordinal,int(member),name,list(tensor.shape)],separators=(',',':')).encode()
    size = tensor.numel()
    signs = np.empty(size, dtype=np.float32)
    for start in range(0,size,256):
        digest = hashlib.sha256(key+b'|'+str(start//256).encode()).digest()
        bits = np.unpackbits(np.frombuffer(digest,dtype=np.uint8),bitorder='big')
        stop = min(size,start+256)
        signs[start:stop] = (2*bits[:stop-start].astype(np.float32)-1)/np.sqrt(RANK)
    return torch.from_numpy(signs.reshape(tensor.shape)).to(dtype=tensor.dtype,device=tensor.device)

def scope_names(expert,arm):
    if arm not in ('body','head'):
        raise ValueError('JVP arm must be body/head')
    prefix = 'backbone.' if arm=='body' else 'median_head.'
    names = tuple(name for name,_ in expert.named_parameters() if name.startswith(prefix))
    if not names:
        raise ValueError('empty derivative scope')
    return names

def median_time(output):
    if output.ndim==3:
        output = output[:,:,1]
    if output.ndim!=2 or output.shape[1]!=1:
        raise ValueError('expected original Time-only member median output')
    return output[:,0]

def prepare_member_jvp(expert,member,arm,ordinal):
    # Original module is always eval; buffers and out-of-scope parameters are
    # included untouched in strict functional_call. No mutated parent values.
    expert.eval()
    parameters = dict(expert.named_parameters())
    buffers = dict(expert.named_buffers())
    names = scope_names(expert,arm)
    scoped = {name:parameters[name] for name in names}
    tangent = {name:direction(member,name,value,ordinal) for name,value in scoped.items()}
    def apply(inputs):
        def physical(current):
            complete = {**parameters,**current}
            return median_time(functional_call(expert,(complete,buffers),(inputs,),strict=True))
        _, derivative = jvp(physical,(scoped,),(tangent,))
        return derivative.detach()
    return apply

def member_jvp(expert,inputs,member,arm,ordinal):
    return prepare_member_jvp(expert,member,arm,ordinal)(inputs)

def verify_loader_binding():
    meta = json.loads((HERE/'SOURCE_BINDINGS.json').read_text(encoding='utf-8-sig'))
    if sha(meta['original_source'])!=meta['original_source_sha256'] or sha(meta['bindings_path'])!=meta['bindings_sha256']:
        raise ValueError('audited stage source/bindings changed')

class ParentTangentModel:
    def __init__(self,config,names,binding,checkpoints,sources,coefficients,rms=None,beta=None,mean_time=1.):
        self.config = dict(config)
        if self.config['arm'] not in ARMS:
            raise ValueError('arm')
        self.names = list(names)
        self.binding = binding
        self.checkpoints = checkpoints
        self.sources = list(sources)
        self.coefficients = np.asarray(coefficients,dtype=np.float64)
        if len(checkpoints)!=19 or len(sources)!=19 or len(binding['entries'])!=19:
            raise ValueError('complete19 required')
        if abs(self.coefficients.sum()-.65)>1e-12:
            raise ValueError('original coefficient sum required')
        self.rms = np.ones(RANK) if rms is None else np.asarray(rms,dtype=np.float64)
        self.beta = np.zeros(RANK) if beta is None else np.asarray(beta,dtype=np.float64)
        self.mean_time = float(mean_time)
        if self.rms.shape!=(RANK,) or self.beta.shape!=(RANK,) or (self.rms<=0).any() or self.mean_time<=0:
            raise ValueError('invalid fitted normalization/state')
        if not np.isfinite(self.rms).all() or not np.isfinite(self.beta).all() or not np.isfinite(self.mean_time):
            raise ValueError('nonfinite normalization/state')
        self.baseline = Baseline(binding,self.names)
        self.experts = []
        ordinals = []
        for checkpoint,source,entry,coefficient in zip(checkpoints,sources,binding['entries'],self.coefficients):
            if hashlib.sha256(source.encode('utf-8')).hexdigest()!=entry['serialized_source_sha256']:
                raise ValueError('serialized expert source hash mismatch')
            if coefficient!=entry['coefficient']:
                raise ValueError('coefficient binding mismatch')
            scope = types.ModuleType('_sealed_parent_tangent')
            exec(compile(source,'<sealed_parent_tangent>','exec'),scope.__dict__)
            recipe = scope.validate_recipe(checkpoint['recipe'])
            expert = scope._model(len(recipe['input_features']),np.ones((2,2)),[1],recipe,checkpoint['seed'])
            expert.load_state_dict(checkpoint['state_dict'])
            expert.eval()
            for parameter in expert.parameters():
                parameter.requires_grad_(False)
            self.experts.append(expert)
            ordinals.append(int(entry['member']['index']))
        if len(set(ordinals))!=19 or set(ordinals)!=set(range(19)):
            raise ValueError('unique original canonical member ordinals required')
        self.member_ordinals = ordinals

    def inputs(self,x,member):
        checkpoint = self.checkpoints[member]
        cols = [self.names.index(n) for n in checkpoint['recipe']['input_features']]
        a = (np.asarray(x,dtype=np.float64)[:,cols]-np.asarray(checkpoint['center']))/np.asarray(checkpoint['scale'])
        parameter = next(self.experts[member].parameters())
        return torch.as_tensor(a,dtype=parameter.dtype,device=parameter.device)

    def anchor(self,x,chunk=CHUNK):
        if chunk<1:
            raise ValueError('chunk')
        x = np.asarray(x,dtype=np.float64)
        if x.ndim!=2 or x.shape[1]!=len(self.names) or not np.isfinite(x).all():
            raise ValueError('finite input matrix required')
        iron,fixed = self.baseline.predict(x)
        time = np.asarray(fixed,dtype=np.float64).copy()
        # Canonical accumulation order also makes permuted serialization stable.
        for j in sorted(range(19),key=lambda j:self.member_ordinals[j]):
            for start in range(0,len(x),chunk):
                with torch.no_grad():
                    value = median_time(self.experts[j](self.inputs(x[start:start+chunk],j)))
                time[start:start+chunk] += self.coefficients[j]*value.double().cpu().numpy()
        return np.asarray(iron,dtype=np.float64),time

    def raw_features(self,x,chunk=CHUNK,callback=None):
        if self.config['arm']=='anchor':
            return np.zeros((len(x),RANK),dtype=np.float64)
        if chunk<1:
            raise ValueError('chunk')
        result = np.zeros((len(x),RANK),dtype=np.float64)
        for j in sorted(range(19),key=lambda j:self.member_ordinals[j]):
            for ordinal in range(RANK):
                if callback is not None:
                    callback()
                # Keep one member-direction tangent, reused across row chunks.
                # Rebuilding SHA256 signs for every chunk would multiply work.
                apply = prepare_member_jvp(self.experts[j],self.member_ordinals[j],self.config['arm'],ordinal)
                for start in range(0,len(x),chunk):
                    derivative = apply(self.inputs(x[start:start+chunk],j))
                    result[start:start+chunk,ordinal] += self.coefficients[j]*derivative.double().cpu().numpy()
                del apply
        if not np.isfinite(result).all():
            raise FloatingPointError('nonfinite JVP features')
        return result

    def prediction_from(self,iron,anchor,raw):
        time = np.asarray(anchor)+self.mean_time*(raw/self.rms)@self.beta
        prediction = np.column_stack([iron,time])
        if not np.isfinite(prediction).all() or (prediction<=0).any():
            raise FloatingPointError('nonpositive/nonfinite parent tangent serving')
        return prediction

    def predict(self,x,parent=None):
        iron,anchor = self.anchor(x)
        raw = np.zeros((len(x),RANK)) if not np.any(self.beta) else self.raw_features(x)
        return self.prediction_from(iron,anchor,raw)

    def save(self,path):
        payload = dict(config=self.config,names=self.names,binding=self.binding,checkpoints=self.checkpoints,
            sources=self.sources,coefficients=self.coefficients,rms=self.rms,beta=self.beta,mean_time=self.mean_time)
        torch.save(dict(format='complete19_parent_tangent_v1',rank=RANK,direction_seed=DIRECTION_SEED,payload=payload),path)

    @classmethod
    def load(cls,path):
        state = torch.load(path,map_location='cpu',weights_only=False)
        if state['format']!='complete19_parent_tangent_v1' or state['rank']!=RANK or state['direction_seed']!=DIRECTION_SEED:
            raise ValueError('model format/feature geometry mismatch')
        return cls(**state['payload'])

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    """Existing selection/refit interface; parent prediction arrays unused."""
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):
        raise ValueError('selection XOR refit')
    arm = config['arm']
    if arm not in ARMS:
        raise ValueError('arm')
    for key,value in [('rank',RANK),('direction_seed',DIRECTION_SEED),('lambda_l2',.003)]:
        if key in config and config[key]!=value:
            raise ValueError('fixed feature/objective setting cannot be changed: '+key)
    if selected_settings is not None:
        if selected_settings['arm']!=arm or selected_settings['rank']!=RANK or selected_settings['direction_seed']!=DIRECTION_SEED:
            raise ValueError('fixed settings mismatch')
        if selected_settings.get('lambda_l2',.003)!=.003:
            raise ValueError('fixed regularization mismatch')
        chosen = selected_settings['stage']
        if chosen not in (0,1) or (arm=='anchor' and chosen!=0):
            raise ValueError('only zero or converged solution allowed')
    x,y,query_x = np.asarray(x,dtype=float),np.asarray(y,dtype=float),np.asarray(query_x,dtype=float)
    if y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():
        raise ValueError('positive finite fit targets required')
    verify_loader_binding()
    binding,checkpoints,sources,coefficients = load_stage(config,x,query_x,names)
    # Source-text digest differs from raw file digest when UTF-8 BOM stripped.
    binding = {**binding,'entries':[{**e,'serialized_source_sha256':hashlib.sha256(s.encode('utf-8')).hexdigest()}
        for e,s in zip(binding['entries'],sources)]}
    model = ParentTangentModel(dict(arm=arm),names,binding,checkpoints,sources,coefficients)
    model.mean_time = float(y[:,1].mean())
    iron,anchor = model.anchor(x)
    query_iron,query_anchor = model.anchor(query_x)
    # refit stage0 genuinely avoids feature extraction and numerical solve.
    need_fit = arm!='anchor' and (selected_settings is None or chosen==1)
    certificate = None
    raw = np.zeros((len(x),RANK))
    query_raw = np.zeros((len(query_x),RANK))
    solution = np.zeros(RANK)
    if need_fit:
        raw = model.raw_features(x,callback=callback)
        model.rms = np.sqrt(np.mean(raw*raw,axis=0))
        model.rms = np.where(model.rms>1e-12,model.rms,1.)
        solution,certificate = solve_lad(raw/model.rms,(y[:,1]-anchor)/model.mean_time,callback=callback)
        query_raw = model.raw_features(query_x,callback=callback)
    # Candidate positivity is an evidence validity check, not a rejection that
    # converts numerical/serving failure into a selected negative result.
    model.beta = solution
    fitted = model.prediction_from(query_iron,query_anchor,query_raw)
    fitted_train = model.prediction_from(iron,anchor,raw)
    model.beta = np.zeros(RANK)
    zero = model.prediction_from(query_iron,query_anchor,query_raw)
    metrics = None
    if selection_y is not None:
        labels = np.asarray(selection_y,dtype=float)
        if labels.shape!=(len(query_x),2) or not np.isfinite(labels).all() or (labels<=0).any():
            raise ValueError('finite positive selection labels required')
        zero_mae = float(np.mean(np.abs(labels[:,1]-zero[:,1])))
        fit_mae = float(np.mean(np.abs(labels[:,1]-fitted[:,1])))
        chosen = int(need_fit and fit_mae<zero_mae-1e-8)
        metrics = dict(zero_Time_MAE=zero_mae,converged_fitted_Time_MAE=fit_mae)
    model.beta = solution if chosen else np.zeros(RANK)
    settings = dict(arm=arm,stage=int(chosen),rank=RANK,direction_seed=DIRECTION_SEED,lambda_l2=.003,outer_labels_used=False)
    prediction = fitted if chosen else zero
    train_prediction = fitted_train if chosen else model.prediction_from(iron,anchor,raw)
    return dict(model=model,prediction=prediction,train_prediction=train_prediction,selected_settings=settings,
        curves=[dict(candidate='zero',stage=0),dict(candidate='one_converged_solution',stage=1,certificate=certificate)] if need_fit else [dict(candidate='zero',stage=0)],
        diagnostics=dict(full19=True,parameter_scope=arm,body_parameters_frozen=True,no_honest_OOF=True,
            parent_Time_used=False,actual_baseline_x_function=True,fit_rows_sha256=ih(config['fit_idx']),
            query_rows_sha256=ih(config['query_idx']),solver_certificate=certificate,selection_comparison=metrics,
            fit_mean_Time=model.mean_time,feature_rms=model.rms.tolist(),fit_feature_map_label_adaptive=True))
