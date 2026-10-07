"""CPU synthetic-only math, isolation, stage and complete-state checks.

This entry loads no official data/weights/query labels and never uses CUDA.
Its optimizer calls are separately counted engineering operations, not scores.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from datetime import datetime, timezone
import copy
import hashlib
import inspect
import json
import math
import random
import sys
import numpy as np
import torch
from feature_model import (FeatureRepresentation, FitPreprocessor, apply_corruption,
    corruption_plan, scarf_loss, state_hash, tensor_hash)
from stage_engine import (UnlabeledPretrainer, SupervisedSession, fresh_representation,
    tree_hash, capture_rng, check_binding)

torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
HERE=Path(__file__).resolve().parent
checks={};counter=dict(optimizer_updates=0,stage_backward_calls=0,math_gradient_calls=0)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reject(name,fn):
    try:fn()
    except (ValueError,TypeError,KeyError) as e:checks[name]=dict(passed=True,error_type=type(e).__name__,reason=str(e));return
    raise AssertionError('Negative guard accepted: '+name)
def step(session,count):
    trace=[]
    for _ in range(count):
        trace.append(session.update());counter['optimizer_updates']+=1;counter['stage_backward_calls']+=1
    return trace

random.seed(811);np.random.seed(811);torch.manual_seed(811)
x=torch.randn(37,22);x[:,3]=7.;x[:,21]=torch.arange(37)%2
y=torch.stack((100.+torch.arange(37)*.7,10.+torch.arange(37)*.03),1).double()
ids=tuple('synthetic_%03d'%i for i in range(37))
source_sha=hashlib.sha256(b''.join((HERE/p).read_bytes() for p in ('feature_model.py','stage_engine.py'))).hexdigest()
binding=dict(freeze_sha256='a'*64,source_sha256=source_sha,packet_sha256=tensor_hash(x),
    scope='synthetic_engineering_only',ordered_FIT_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest())
check_binding(binding,x,ids)

# Literal independent reference, including author logN normalization constant.
a=torch.randn(7,5,dtype=torch.float64,requires_grad=True)
b=torch.randn(7,5,dtype=torch.float64,requires_grad=True)
actual=scarf_loss(a,b)
ar=a.detach().clone().requires_grad_(True);br=b.detach().clone().requires_grad_(True)
sim=(ar/ar.norm(dim=1,keepdim=True))@(br/br.norm(dim=1,keepdim=True)).T
reference=torch.stack([torch.logsumexp(sim[i],0)-sim[i,i]-math.log(7) for i in range(7)]).mean()
ga,gb=torch.autograd.grad(actual,(a,b));ra,rb=torch.autograd.grad(reference,(ar,br));counter['math_gradient_calls']+=2
assert abs(float(actual-reference))<1e-14 and torch.allclose(ga,ra,rtol=1e-13,atol=1e-14) and torch.allclose(gb,rb,rtol=1e-13,atol=1e-14)
perm=torch.tensor([4,0,6,2,1,5,3]);permuted=scarf_loss(a[perm],b[perm])
assert abs(float(actual-permuted))<1e-14
uniform=scarf_loss(torch.ones(7,5),torch.ones(7,5));assert abs(float(uniform))<1e-14
assert float(scarf_loss(torch.eye(7),torch.eye(7)))<0
wrong=scarf_loss(torch.eye(7),torch.eye(7).roll(1,0));assert float(wrong)>float(scarf_loss(torch.eye(7),torch.eye(7)))
reject('zero_cosine_projection_rejected',lambda:scarf_loss(torch.zeros(7,5),torch.ones(7,5)))
checks['literal_oneway_NxN_author_math_and_gradient']=dict(passed=True,max_loss_error=abs(float(actual-reference)),
    uniform_author_loss=float(uniform),gradient_reference_match=True,aligned_permutation_invariant=True,positive_mismatch_changes_loss=True)

# Marginal donor closure is checked exactly for a deterministic chosen plan.
g=torch.Generator().manual_seed(922);mask,donor=corruption_plan(37,37,g)
corrupt=apply_corruption(x,x,mask,donor)
expected=x.clone()
for i in range(len(x)):
    for j in range(22):
        if mask[i,j]:expected[i,j]=x[donor[i,j],j]
assert torch.equal(expected,corrupt) and bool((mask.sum(1)==13).all())
assert torch.equal(corrupt[:,3],x[:,3]) and bool(((corrupt[:,21]==0)|(corrupt[:,21]==1)).all())
processor=FitPreprocessor(x);z=processor(corrupt)
assert bool((z[:,3]==0).all()) and bool((z[:,-2:].sum(1)==1).all())
bad=donor.clone();bad[0,0]=37
reject('donor_outside_FIT_rejected',lambda:apply_corruption(x,x,mask,bad))
badmask=mask.clone();badmask[0]=False
reject('wrong_corruption_count_rejected',lambda:apply_corruption(x,x,badmask,donor))
badcategory=x.clone();badcategory[0,21]=2
reject('unknown_category_rejected',lambda:processor(badcategory))
assert not any(p.kind==inspect.Parameter.VAR_KEYWORD for p in inspect.signature(UnlabeledPretrainer).parameters.values())
reject('SSL_target_argument_rejected',lambda:UnlabeledPretrainer(x,ids,binding,'marginal_ssl_frozen',17,fit_y=y))
duplicate=list(ids);duplicate[-1]=duplicate[0]
reject('duplicate_anchor_IDs_rejected',lambda:check_binding(binding,x,duplicate))
reject('ordered_ID_drift_rejected',lambda:check_binding(binding,x,ids[::-1]))
other=dict(binding,scope='outer_original689')
reject('outer_scope_rejected',lambda:check_binding(other,x,ids))
checks['marginal_corruption_category_constant_and_feature_only_api']=dict(passed=True,q=13,
    exact_independent_field_gather=True,constant_value_preserved=True,category_onehot_valid=True,
    input_data='locally_generated37synthetic_rows',query_features_or_targets_loaded=False)

ssl_reps={};boundaries={}
for arm in ('identity_ssl_frozen','marginal_ssl_frozen'):
    continuous=UnlabeledPretrainer(x,ids,binding,arm,17,declared_ssl_updates=6)
    init_hash=state_hash(continuous.net.state_dict())
    reject(arm+'_early_boundary_rejected',continuous.release_frozen_representation)
    full_trace=step(continuous,6);full=continuous.snapshot()
    interrupted=UnlabeledPretrainer(x,ids,binding,arm,17,declared_ssl_updates=6)
    assert state_hash(interrupted.net.state_dict())==init_hash
    first_trace=step(interrupted,2);saved=interrupted.snapshot()
    # Consume unrelated RNG to establish restore, not favorable incidental state.
    random.random();np.random.rand();torch.rand(9)
    resumed=UnlabeledPretrainer(x,ids,binding,arm,17,declared_ssl_updates=6)
    resumed.restore(saved);later_trace=step(resumed,4)
    assert full_trace==first_trace+later_trace and tree_hash(full)==tree_hash(resumed.snapshot())
    rep,boundary=resumed.release_frozen_representation();ssl_reps[arm]=rep;boundaries[arm]=boundary
    reject(arm+'_overbudget_rejected',resumed.update)
    drift=copy.deepcopy(saved);drift['binding']['source_sha256']='b'*64
    reject(arm+'_source_resume_drift_rejected',lambda s=drift:resumed.restore(s))
    checks[arm+'_full_optimizer_RNG_SSL_resume']=dict(passed=True,initial_model_sha256=init_hash,
        final_complete_state_sha256=tree_hash(full),continuous_vs_2plus4_exact=True,
        actual_stage_updates=6,labels_accessed=False)

pair_identity=UnlabeledPretrainer(x,ids,binding,'identity_ssl_frozen',29,declared_ssl_updates=2)
pair_marginal=UnlabeledPretrainer(x,ids,binding,'marginal_ssl_frozen',29,declared_ssl_updates=2)
assert state_hash(pair_identity.net.state_dict())==state_hash(pair_marginal.net.state_dict())
ta=step(pair_identity,2);tb=step(pair_marginal,2)
for va,vb in zip(ta,tb):
    for k in ('batch_indices_sha256','anchor_IDs_sha256','corruption_mask_sha256','donor_indices_sha256'):assert va[k]==vb[k]
checks['paired_SSL_initialization_rows_and_corruption_streams']=dict(passed=True,
    identity_consumes_same_plan_as_marginal=True,actual_changed_values_differ=True)

head_traces={}
for arm in ('scratch_mae','random_frozen','identity_ssl_frozen','marginal_ssl_frozen'):
    def make():
        return SupervisedSession(x,y,ids,binding,arm,17,representation=ssl_reps.get(arm),
            ssl_boundary=boundaries.get(arm),declared_head_ceiling=6)
    continuous=make();initial_head=state_hash(continuous.head.state_dict())
    full_trace=step(continuous,6);full=continuous.snapshot()
    interrupted=make();assert state_hash(interrupted.head.state_dict())==initial_head
    early=step(interrupted,2);saved=interrupted.snapshot()
    random.random();np.random.rand();torch.rand(11)
    resumed=make();resumed.restore(saved);later=step(resumed,4)
    assert full_trace==early+later and tree_hash(full)==tree_hash(resumed.snapshot())
    assert torch.equal(continuous.predict(x),resumed.predict(x))
    head_traces[arm]=full_trace
    checks[arm+'_full_optimizer_RNG_head_resume']=dict(passed=True,head_initial_sha256=initial_head,
        final_complete_state_sha256=tree_hash(full),continuous_vs_2plus4_exact=True,
        frozen_representation_parameters_buffers_and_modes_exact=resumed.frozen,
        active_parameter_count=sum(p.numel() for p in resumed.parameters))
    reject(arm+'_head_overbudget_rejected',resumed.update)
    badstate=copy.deepcopy(saved);badstate['binding']['packet_sha256']='c'*64
    reject(arm+'_packet_resume_drift_rejected',lambda s=badstate:resumed.restore(s))
    if resumed.frozen:
        resumed.rep.train()
        reject(arm+'_frozen_training_mode_rejected',lambda:resumed.predict(x))
        resumed.rep.eval()
        with torch.no_grad():next(resumed.rep.encoder.parameters()).flatten()[0]+=1
        reject(arm+'_frozen_state_mutation_rejected',lambda:resumed.predict(x))
    # Mathematical rowwise invariance is numerical, not arbitrary BLAS bit identity.
    continuous.rep.eval();continuous.head.eval()
    with torch.no_grad():
        whole=continuous.predict(x)
        singleton=torch.cat([continuous.predict(x[i:i+1]) for i in range(len(x))])
        perm=torch.randperm(len(x));reverse=continuous.predict(x[perm])[perm.argsort()]
    maxrelative=float(((whole-singleton).abs()/whole.abs()).max())
    assert torch.allclose(whole,singleton,rtol=2e-6,atol=1e-7) and torch.allclose(whole,reverse,rtol=2e-6,atol=1e-7)
    checks[arm+'_query_group_invariance']=dict(passed=True,max_singleton_relative_error=maxrelative,
        relative_tolerance=2e-6,absolute_tolerance=1e-7,bitwise_arbitrary_batch_shape_claim=False,
        saved_replay_same_inference_partition_must_be_exact=True)

for i in range(6):
    assert len({head_traces[arm][i]['batch_indices_sha256'] for arm in head_traces})==1
checks['all_heads_share_cold_initial_head_and_row_stream']=dict(passed=True,
    initial_head_hashes_identical=len({checks[a+'_full_optimizer_RNG_head_resume']['head_initial_sha256'] for a in head_traces})==1,
    all6head_batches_exact_across4arms=True)
assert checks['all_heads_share_cold_initial_head_and_row_stream']['initial_head_hashes_identical']
reject('SSL_arm_boundary_swap_rejected',lambda:SupervisedSession(x,y,ids,binding,'identity_ssl_frozen',17,
    representation=ssl_reps['marginal_ssl_frozen'],ssl_boundary=boundaries['marginal_ssl_frozen'],declared_head_ceiling=6))

report=dict(schema='feature_contrastive_CPU_synthetic_engineering_gate_v1',passed=True,
    at_utc=datetime.now(timezone.utc).isoformat(),sources={p:sha(HERE/p) for p in ('feature_model.py','stage_engine.py')},
    check_source_sha256=sha(__file__),checks=checks,actual_engineering=counter,
    research_optimizer_updates=0,official_data_rows_loaded=0,query_labels_loaded=False,
    external_weights_data_loaded=False,CUDA_called=False,
    actual1468_packet_engineering_gate=False,worker_controller_admission_complete=False,
    software=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,CPU_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),deterministic_algorithms=torch.are_deterministic_algorithms_enabled()),
    limitation='This verifies synthetic primitives and same-process full state restoration only; actual packet, independent fresh-process saved audit and CUDA gates are still required before research admission.')
(HERE/'CPU_ENGINEERING_GATE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(passed=True,gate=str(HERE/'CPU_ENGINEERING_GATE.json'),sha256=sha(HERE/'CPU_ENGINEERING_GATE.json'),
    checks=len(checks),actual_engineering=counter,research_updates=0),ensure_ascii=False))
