"""Fixed RNC geometry, historical local-linear response diagnostic.

This is V11's estimator transferred to an existing frozen learned kernel, not a
new local-linear algorithm. No encoder optimizer, target-dependent key update,
query labels, metric selection, or production job launcher exists here.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import hashlib
import importlib.util
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import torch

KEY_DIM=64
RIDGE=0.1
TEMPERATURE=2.0
SCHEMA='frozen_RNC_geometry_V11_local_response_diagnostic_v1'
_SOURCE_DIRECTORY=Path(__file__).resolve().parent
# A standalone frozen snapshot carries its exact canonical kernel beside this
# file. If present, it is authoritative and must pass the same hash check; do
# not fall back from a present but mismatched dependency.
_LOCAL_ORIGINAL_SOURCE=_SOURCE_DIRECTORY/'model.py'
ORIGINAL_SOURCE=(_LOCAL_ORIGINAL_SOURCE if _LOCAL_ORIGINAL_SOURCE.is_file() else
                 _SOURCE_DIRECTORY.parent/'rank_geometry_recovery_v1/snapshot/model.py')
ORIGINAL_SHA256='1eeb8f7d7d6b6eaa179af0ca5321238c22f70c4428194f109d8534777d0b2e35'
_ORIGINAL=None

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_original_kernel():
    """Read only the exact frozen source; never load an official FIT capsule."""
    global _ORIGINAL
    if sha256(ORIGINAL_SOURCE)!=ORIGINAL_SHA256:
        raise ValueError('Frozen constant-kernel source mismatch')
    if _ORIGINAL is None:
        name='_frozen_RNC_response_control_'+ORIGINAL_SHA256[:12]
        spec=importlib.util.spec_from_file_location(name,ORIGINAL_SOURCE)
        module=importlib.util.module_from_spec(spec)
        sys.modules[name]=module
        spec.loader.exec_module(module)
        _ORIGINAL=module
    return _ORIGINAL

def _tensor_digest(*values):
    h=hashlib.sha256()
    for value in values:
        if isinstance(value,torch.Tensor):
            a=value.detach().cpu().contiguous().numpy()
        else:
            a=np.asarray(value)
        h.update(str(a.dtype).encode()+repr(a.shape).encode()+a.tobytes())
    return h.hexdigest()

class FrozenGeometryResponse:
    """A private FIT memory with fixed keys and one scalar response column.

    Constant mode calls the old literal_kernel unchanged. Local-linear mode
    solves weighted L2 with a free intercept and fixed .1 slope penalty. It may
    extrapolate through signed equivalent label weights; it is not a median or
    nonnegative literal-voting guarantee. Same-FIT supervised keys are not an
    end-to-end honest representation.
    """
    def __init__(self,support_keys,support_values,support_ids,binding=None):
        if not isinstance(support_keys,torch.Tensor) or not isinstance(support_values,torch.Tensor):
            raise ValueError('Frozen original tensors required')
        if support_keys.device.type!='cpu' or support_values.device.type!='cpu':
            raise ValueError('This diagnostic prototype is CPU only')
        if support_keys.dtype!=torch.float32 or support_values.dtype!=torch.float32:
            raise ValueError('Original key/value float32 state required')
        if support_keys.ndim!=2 or support_keys.shape[1]!=KEY_DIM or len(support_keys)<2:
            raise ValueError('Fixed 64D nonempty FIT key memory')
        if support_values.shape!=(len(support_keys),1):
            raise ValueError('Only predeclared raw-Time scalar origin')
        if not torch.isfinite(support_keys).all() or not torch.isfinite(support_values).all():
            raise ValueError('Finite frozen FIT keys/responses')
        ids=np.asarray(support_ids)
        if ids.ndim!=1 or len(ids)!=len(support_keys) or len(np.unique(ids))!=len(ids):
            raise ValueError('Actual unique FIT support IDs')
        if ids.dtype.kind=='O' or (ids.dtype.kind in 'biufc' and not np.isfinite(ids).all()):
            raise ValueError('Primitive finite actual FIT IDs')
        self.support_keys=support_keys.detach().clone().contiguous()
        self.support_values=support_values.detach().clone().contiguous()
        self.support_ids=ids.copy()
        self.binding=dict(binding or {})
        allowed={'source_RESULT_sha256','checkpoint_sha256','model_sha256','data_sha256',
                 'fold','encoder_step','source_hashes','target_space','unit_sha256'}
        if set(self.binding)-allowed:
            raise ValueError('Only declared source/config bindings, no query truth')
        json.dumps(self.binding,allow_nan=False)
        self.frozen_digest=self.digest()
        load_original_kernel()

    def digest(self):
        h=hashlib.sha256(_tensor_digest(self.support_keys,self.support_values,self.support_ids).encode())
        h.update(json.dumps(self.binding,sort_keys=True,allow_nan=False).encode())
        return h.hexdigest()

    def _check_immutable(self):
        if self.digest()!=self.frozen_digest:
            raise ValueError('Frozen FIT key/value/role/binding memory mutated')

    def _query(self,keys,ids):
        self._check_immutable()
        if not isinstance(keys,torch.Tensor) or keys.device.type!='cpu' or keys.dtype!=torch.float32:
            raise ValueError('Original CPU float32 query keys')
        ids=np.asarray(ids)
        if keys.ndim!=2 or keys.shape[1]!=KEY_DIM or not len(keys) or len(keys)!=len(ids):
            raise ValueError('Fixed 64D query keys/ID shape')
        if ids.ndim!=1 or len(np.unique(ids))!=len(ids) or not torch.isfinite(keys).all():
            raise ValueError('Finite unique query roles')
        if ids.dtype.kind=='O' or (ids.dtype.kind in 'biufc' and not np.isfinite(ids).all()):
            raise ValueError('Primitive finite actual query IDs')
        return keys.detach(),ids

    def _kernel(self,qkeys,mask=None):
        original=load_original_kernel()
        with torch.no_grad():
            mean,weights=original.literal_kernel(qkeys,self.support_keys,self.support_values,
                                                 T=TEMPERATURE,mask=mask)
        return mean,weights

    def _centered(self,qkey,weights):
        z=self.support_keys.double().numpy()
        t=self.support_values.double().numpy()
        a=np.asarray(weights,dtype=np.float64)
        mass=float(a.sum())
        if not np.isfinite(mass) or mass<=0:
            raise ValueError('Nonempty finite kernel mass')
        mu=(a[:,None]*z).sum(0)/mass
        response_mean=(a[:,None]*t).sum(0)/mass
        centered=z-mu
        covariance=centered.T@(a[:,None]*centered)
        covariance=.5*(covariance+covariance.T)
        rhs=centered.T@(a[:,None]*(t-response_mean))
        matrix=covariance+RIDGE*np.eye(KEY_DIM)
        try:
            factor=np.linalg.cholesky(matrix)
            slope=np.linalg.solve(factor.T,np.linalg.solve(factor,rhs))
        except np.linalg.LinAlgError as exc:
            raise ValueError('Fixed-ridge local response failed; do not retune') from exc
        displacement=np.asarray(qkey,dtype=np.float64)-mu
        value=response_mean+displacement@slope
        residual=value+(z-np.asarray(qkey))@slope-t
        gradient0=(a[:,None]*residual).sum(0)
        gradient1=(z-np.asarray(qkey)).T@(a[:,None]*residual)+RIDGE*slope
        stationarity=float(max(np.max(np.abs(gradient0)),np.max(np.abs(gradient1))))
        limit=1e-9*(1+float(np.max(np.abs(rhs))))
        if not np.isfinite(value).all() or stationarity>limit:
            raise ValueError('Local normal equations not stationary')
        projection=np.linalg.solve(factor.T,np.linalg.solve(factor,displacement))
        equivalent=a/mass+a*(centered@projection)
        info=dict(stationarity=stationarity,slope_norm=float(np.linalg.norm(slope)),
                  displacement_norm=float(np.linalg.norm(displacement)),
                  signed_weight_sum_error=float(abs(equivalent.sum()-1)),
                  signed_weight_negative_mass=float(-equivalent[equivalent<0].sum()),
                  signed_weight_L1=float(np.abs(equivalent).sum()),
                  covariance_rank=int(np.linalg.matrix_rank(covariance)),
                  effective_support=float(mass*mass/(a@a)))
        return value,equivalent,info

    def _predict(self,qkeys,mask,mode):
        if mode not in ('constant','local_linear'):
            raise ValueError('Only fixed constant/local-linear pair')
        mean,weights=self._kernel(qkeys,mask)
        if mode=='constant':
            pred=mean
            details=[]
        else:
            values=[];details=[]
            for q,a in zip(qkeys.double().numpy(),weights.numpy()):
                v,_,info=self._centered(q,a);values.append(v);details.append(info)
            pred=torch.from_numpy(np.asarray(values,dtype=np.float64))
        self._check_immutable()
        diag=dict(mode=mode,local_estimator_is_historical_V11=True,new_algorithm_claim=False,
                  temperature=TEMPERATURE,ridge=RIDGE,intercept_penalized=False,key_dim=KEY_DIM,
                  original_source_sha256=ORIGINAL_SHA256,FIT_memory_digest=self.frozen_digest,
                  allowed_support_min=int(mask.sum(1).min()),
                  kernel_mass_max_error=float((weights.sum(1)-1).abs().max()),
                  constant_control_bitexact_original=True,
                  max_stationarity=max([d['stationarity'] for d in details],default=0.),
                  mean_slope_norm=float(np.mean([d['slope_norm'] for d in details])) if details else 0.,
                  mean_negative_mass=float(np.mean([d['signed_weight_negative_mass'] for d in details])) if details else 0.,
                  max_signed_weight_L1=max([d['signed_weight_L1'] for d in details],default=1.),
                  query_labels_read=False,optimizer_updates=0)
        return pred,diag

    def predict_heldout(self,query_keys,query_ids,mode='constant'):
        q,ids=self._query(query_keys,query_ids)
        if np.isin(ids,self.support_ids).any():
            raise ValueError('Heldout query absent from all FIT memory')
        mask=load_original_kernel().id_allowed_mask(ids,self.support_ids)
        return self._predict(q,mask,mode)

    def predict_fit_chunk(self,query_keys,query_ids,mode='constant'):
        q,ids=self._query(query_keys,query_ids)
        lookup={v:i for i,v in enumerate(self.support_ids.tolist())}
        if not np.isin(ids,self.support_ids).all():
            raise ValueError('FIT diagnostic roles must be actual memory IDs')
        indices=[lookup[v] for v in ids.tolist()]
        if _tensor_digest(q)!=_tensor_digest(self.support_keys[indices]):
            raise ValueError('FIT diagnostic query key must match frozen actual row')
        mask=load_original_kernel().id_allowed_mask(ids,self.support_ids,excluded_support_ids=ids)
        return self._predict(q,mask,mode)

    def equivalent_weights(self,query_keys,mask=None):
        """Private derived label sensitivities; do not publish per-row arrays."""
        self._check_immutable()
        if query_keys.ndim!=2 or query_keys.shape[1]!=KEY_DIM or query_keys.dtype!=torch.float32:
            raise ValueError('Original fixed query key shape/dtype')
        _,weights=self._kernel(query_keys,mask)
        rows=[self._centered(q,a)[1] for q,a in zip(query_keys.double().numpy(),weights.numpy())]
        self._check_immutable()
        return np.asarray(rows)

    def save(self,path):
        """Trusted local private-memory artifact; never a public aggregate."""
        self._check_immutable()
        body=pickle.dumps(dict(keys=self.support_keys,values=self.support_values,
                               ids=self.support_ids,binding=self.binding,
                               memory_digest=self.frozen_digest),protocol=5)
        packet=dict(schema=SCHEMA,original_source_sha256=ORIGINAL_SHA256,
                    body_sha256=hashlib.sha256(body).hexdigest(),body=body)
        Path(path).write_bytes(pickle.dumps(packet,protocol=5))

    @classmethod
    def load(cls,path):
        # Own trusted files only: pickle is not an untrusted-upload format.
        load_original_kernel()
        packet=pickle.loads(Path(path).read_bytes())
        if set(packet)!={'schema','original_source_sha256','body_sha256','body'}:
            raise ValueError('Decoder artifact schema')
        if packet['schema']!=SCHEMA or packet['original_source_sha256']!=ORIGINAL_SHA256:
            raise ValueError('Decoder source/schema binding')
        if hashlib.sha256(packet['body']).hexdigest()!=packet['body_sha256']:
            raise ValueError('Decoder memory body hash mismatch')
        b=pickle.loads(packet['body'])
        if set(b)!={'keys','values','ids','binding','memory_digest'}:
            raise ValueError('Only private FIT memory/source bindings')
        result=cls(b['keys'],b['values'],b['ids'],b['binding'])
        if result.frozen_digest!=b['memory_digest']:
            raise ValueError('Decoder actual memory digest mismatch')
        return result
