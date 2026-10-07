"""Bounded CPU/CUDA engineering fixtures, never a research score or prior fit."""
from __future__ import annotations
import argparse
import copy
import hashlib
from pathlib import Path
import time
import numpy as np
import torch
from source.packet_contract import (METHODS, validate_packet, hash_text_ids, tensor_sha,
                                   tree_hash, sha, require, write_new)
from source.engine import FreshTraining,configure
from source.model import literal_neighbors

def fixture():
    # Discarded algebra fixture. No pretraining, checkpoint reuse, or real query truth.
    rng=np.random.default_rng(263103)
    x=torch.tensor(rng.normal(size=(24,22)),dtype=torch.float64); x[:,21]=torch.arange(24)%2
    q=torch.tensor(rng.normal(size=(7,22)),dtype=torch.float64); q[:,21]=torch.arange(7)%2
    y=torch.tensor(np.exp(rng.normal(size=(24,2))*.2)*[400.,100.],dtype=torch.float64)
    ids=[f'engineering_FIT_{i}' for i in range(24)]
    transforms={'feature_mean':[0.]*21,'feature_std':[1.]*21,'skipped_indices':[],
                'numeric_clip':8,'spout_encoding':'spout_no minus 1','FIT_only':True}
    return {'schema':'model_dream_fit_packet_v1','scope':'repeat_f0_inner','fit_x22':x,
            'fit_y_physical':y,'query_x22':q,'fit_ids':ids,'query_ids':[f'engineering_query_{i}' for i in range(7)],
            'feature_names':[f'feature_{i}' for i in range(21)],'target_names':['tap_iron','tap_time_len'],
            'transforms':transforms,'query_truth_physically_absent':True,
            'provenance':{'parent_packet_sha256':'1'*64,'official_provenance_review_sha256':'2'*64,
                          'FIT_ids_sha256':hash_text_ids(ids),
                          'FIT_x21_fp32_sha256':hashlib.sha256(np.ascontiguousarray(x[:,:21].numpy(),dtype=np.float32).tobytes()).hexdigest(),
                          'FIT_y_physical_sha256':tensor_sha(y),'legacy_state_discarded':True}}

def check_rejections(packet):
    results=[]
    for name,mutate in [
        ('query_target_field',lambda p:p.update(query_y=torch.ones((7,2)))),
        ('FIT_ID_reorder',lambda p:p['fit_ids'].reverse()),
        ('FIT_target_change',lambda p:p['fit_y_physical'].__setitem__((0,0),1.)),
        ('FIT_feature_change',lambda p:p['fit_x22'].__setitem__((0,0),99.)),
        ('query_nonfinite',lambda p:p['query_x22'].__setitem__((0,0),float('nan'))),
        ('role_overlap',lambda p:p['query_ids'].__setitem__(0,p['fit_ids'][0]))]:
        changed=copy.deepcopy(packet); mutate(changed)
        try: validate_packet(changed)
        except ValueError: results.append(name); continue
        raise AssertionError('Invalid packet accepted '+name)
    return results

def check_literal_math(device):
    q=torch.tensor([[0.,0.],[1.,0.]],device=device,requires_grad=True)
    k=torch.tensor([[0.,0.],[1.,0.],[2.,0.]],device=device,requires_grad=True)
    y=torch.tensor([[10.,20.],[30.,40.],[50.,60.]],dtype=torch.float64,device=device,requires_grad=True)
    allowed=torch.tensor([[False,True,True],[True,False,True]],device=device)
    p,w=literal_neighbors(q,k,y,allowed)
    require(bool((w[~allowed]==0).all()) and bool(torch.allclose(w.sum(1),torch.ones(2,device=device,dtype=torch.float64))),'Exact self-mask/probability')
    require(bool((p>=y.min(0).values).all()) and bool((p<=y.max(0).values).all()),'Convex literal physical prediction')
    hand=torch.stack([(y[1]+np.exp(-1)*y[2])/(1+np.exp(-1)),(y[0]+y[2])/2])
    require(bool(torch.allclose(p,hand,rtol=1e-12,atol=1e-12)),'Hand literal equation')
    p.sum().backward()
    require(bool(torch.isfinite(q.grad).all()) and bool(torch.isfinite(k.grad).all()),'Active finite distance gradients')
    require(bool((y.grad>=0).all()),'Positive literal label derivative')
    return {'hand_equation':True,'all_self_aliases_masked':True,'finite_encoder_and_label_gradients':True,
            'AdamW_updates':0,'backward_calls':1}

def check(device,source_hashes,packet=None,*,query_isolation=True):
    configure(2)
    packet=fixture() if packet is None else packet
    validate_packet(packet)
    rejected=check_rejections(packet)
    started=time.perf_counter(); math=check_literal_math(device)
    records=[]; initial={}; initial_core={}; actual_updates=0; backward_calls=1
    for method in METHODS:
        a=FreshTraining(packet,method,seed=263103,device=device,packet_sha256='0'*64,source_hashes=source_hashes)
        initial[method]=a.initial_parameter_sha256
        start_state=a.state()
        initial_core[method]=tree_hash({k:start_state[k] for k in ('model','optimizer','rows_rng','support_rng',
                                     'torch_cpu_rng','torch_cuda_rng','module_training_modes','preprocessing','steps','trace')})
        a.update(); actual_updates+=1; backward_calls+=1
        middle=a.state()
        a.update(); actual_updates+=1; backward_calls+=1
        final=a.state()
        b=FreshTraining(packet,method,seed=263103,device=device,packet_sha256='0'*64,source_hashes=source_hashes,resume=middle)
        require(tree_hash(b.state())==tree_hash(middle),'Exact full saved state restore')
        b.update(); actual_updates+=1; backward_calls+=1
        require(tree_hash(b.state())==tree_hash(final),'Continuous versus restored training byteexact')
        before=tree_hash(b.state()); pred=b.predict()
        singleton=torch.cat([b.predict(packet['query_x22'][i:i+1]) for i in range(len(packet['query_ids']))])
        reverse=b.predict(packet['query_x22'].flip(0)).flip(0)
        max_relative=float(((pred-singleton).abs()/pred).max())
        require(bool(torch.allclose(pred,singleton,rtol=2e-5,atol=2e-6)),'Singleton prediction tolerance')
        require(bool(torch.allclose(pred,reverse,rtol=2e-5,atol=2e-6)),'Query permutation tolerance')
        require(tree_hash(b.state())==before,'Inference preserves every training/RNG field')
        if query_isolation:
            altered=copy.deepcopy(packet); altered['query_x22'][:,:21]+=7.
            c=FreshTraining(altered,method,seed=263103,device=device,packet_sha256='0'*64,source_hashes=source_hashes)
            c.update();c.update(); actual_updates+=2; backward_calls+=2
            require(tree_hash(c.state())==tree_hash(final),'Query features cannot affect complete training state')
        ages=[int(v['step']) for v in b.optimizer.state.values() if 'step' in v]
        require(ages and all(age==2 for age in ages),'Every active AdamW age exact')
        records.append({'method':method,'initial_parameter_sha256':initial[method],
                        'continuous_resume_byteexact':True,'query_feature_training_isolation':query_isolation,
                        'query_permutation_singleton_passed':True,'maximum_singleton_relative_movement':max_relative,
                        'complete_state_prediction_unchanged':True,'optimizer_age':2,
                        'parameters':sum(p.numel() for p in b.net.parameters()),
                        'active_gradient_parameters':b.trace[-1]['active_gradient_parameters']})
    require(initial['nca_full']==initial['nca_sns50'],'Matched NCA initialization')
    require(initial_core['nca_full']==initial_core['nca_sns50'],'Matched model/optimizer/RNG/sampler/preprocessing initial state')
    return {'schema':'model_dream_engineering_contract_v1','passed':True,'device':device,
            'source_hashes':source_hashes,'worker_source_hashes':source_hashes,'methods':records,
            'closed_packet_rejections':rejected,'literal_math':math,
            'NCA_initial_model_optimizer_rng_sampler_preprocessing_exact':True,
            'actual_engineering_AdamW_updates':actual_updates,'actual_backward_calls':backward_calls,
            'research_updates':0,'synthetic_prior_or_pretraining':False,'query_truth_read':False,
            'elapsed_seconds':time.perf_counter()-started,'noise_floor_calibrated':False}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    require(Path(sys.executable).resolve()==Path('D:/python/python.exe').resolve(),'Authorized Dpython')
    from research_worker import SOURCE_FILES
    root=Path(__file__).resolve().parent
    result=check('cpu',{name:sha(root/name) for name in SOURCE_FILES})
    write_new(a.output,result)

if __name__=='__main__':
    import sys
    main()
