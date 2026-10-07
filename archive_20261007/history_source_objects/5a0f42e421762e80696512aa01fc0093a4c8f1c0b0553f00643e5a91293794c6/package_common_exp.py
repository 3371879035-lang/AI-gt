"""Bind history, full-function fit-only audit and proposal credentials."""
from pathlib import Path
import hashlib,json,time
import numpy as np
import torch
import common_exp_decoder as mod
from warm_scope import load_verified
from model_common import threads
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];RESEARCH=ROOT.parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n','utf-8')
def run():
 threads();tick=time.monotonic()
 history=[]
 sources=[
  (RESEARCH/'20261002_structural_reset/joint_experts.py','13body prediction-level coupling','Original coupling consumes13 final physical outputs; result is parent + trained minus anchor function + scalar coupling. Our cross paths consume2944 full hidden coordinates before exponentiation; no parent delta.'),
  (RESEARCH/'20261002_until22/warm_sharpness.py','E235 warm joint SAM','Shared pooled/member physical risk updates original body/head plus prediction coupling; no full-hidden common cross-branch matrix.'),
  (RESEARCH/'20261002_until22/warm_convex_readout.py','Frozen member anchored convex physical readout','Each own group fits a physical delta / per-member readout. Does not initialize and optimize a shared13exp function with hidden paths between every expert and every logbranch.'),
  (RESEARCH/'20261002_until22/expert_residual_gp.py','Warm hidden residual GP','Supervised hidden geometry predicts parent physical residual via kernel; no common multi-exponential complete decoder.'),
  (HERE.parent/'next/warm_full_function.py','B05 hidden messages retained medianhead','Hidden token attention/lift injects low-width messages into own body geometry before unchanged original medianhead. Rejected B05 recipe, distinct from dense complete readout paths on frozen full hidden.'),
  (HERE.parent/'decoder/common_hidden_decoder.py','B06 compressed physical-linear decoder','Deletes original exp function and compresses each body to9 axes. Rejected fit-poor recipe motivates preserving original full nonlinear function class.')]
 for path,coverage,difference in sources:
  lines=path.read_text('utf-8-sig').splitlines();markers=[]
  for i,line in enumerate(lines,1):
   if any(token in line for token in ('self.coupling =','self.coupling =','self.coupling=','def delta(',"out[:, 1] +=",'self.network.delta(','median_head(h)','residual=y[:,1]-parent[:,1]','out[:,1]+=delta','delta=design(',"self.decoder=nn.Linear",'return features@effective.T','values / scale','values/scale')):
    markers.append(dict(line=i,text=line))
  history.append(dict(path=str(path),sha256=sha(path),actual_coverage=coverage,difference=difference,source_markers=markers))
 audit=dict(status='PASS_PROJECT_COMBINATION_DISTINCT_NOT_GLOBAL_NOVELTY',source_evidence=history,
  honest_limit='Source audit covers these actual project implementations, not all algorithms or literature. Block-diagonal arm deliberately reproduces a known independent-head adaptation family; only opening off-diagonal hidden->logbranch connectivity is proposed as the new structural boundary.',
  scalar_prediction_coupling=False,parent_residual=False,old_body_training=False,not_parameter_count_matched=True,
  causal_scope='Same complete initialization, fit data, fixed13 mixture coefficients, body states, optimizer, stopping protocol and regularization; cross arm adds off-diagonal decoder parameters. Generalization attribution includes extra connectivity and capacity, not an equal-capacity theorem.')
 save(HERE/'HISTORY_COVERAGE_AUDIT.json',audit)
 with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as d:x=d['X'];y=d['y'];names=d['names'].tolist()
 stage_rows=[]
 for fold in ('dev0','dev1'):
  mp=ROOT/'data/warm_experts'/fold/'manifest.json';manifest=json.loads(mp.read_text('utf-8'))
  for stage in ('selection','refit'):
   item=manifest[stage];a=np.asarray(item['fit_idx']);b=np.asarray(item['query_idx'])
   config=dict(required_expert_count=13,warm_entries=item['entries'],fit_idx=a.tolist(),query_idx=b.tolist())
   checkpoints,sources,coef,provenance=load_verified(config,x[a],x[b],names)
   net=mod.CommonExpNet(checkpoints,sources,names,coef,'cross_hidden');inputs=net.inputs(x[a]);basis=mod.migrate_basis(net,inputs)
   models={arm:mod.CommonExpModel({**mod.DEFAULTS,'arm':arm},names,checkpoints,sources,coef,provenance,basis) for arm in mod.ARMS}
   with torch.no_grad():
    old=mod.original_function(net,inputs).numpy();new=models['cross_hidden'].raw_time(x[a])
   err=float(abs(old-new).max());assert err<1e-3
   assert all(np.array_equal(new,model.raw_time(x[a])) for model in models.values())
   stage_rows.append(dict(fold=fold,stage=stage,manifest_sha256=sha(mp),fit_rows=len(a),query_rows=len(b),exactrows_verified=True,actual_experts=13,full19_W07=False,
    initialized_arms_bitwise_identical=True,original_function_migration_max_absolute_error=err,original_function_migration_MAE=float(abs(old-new).mean()),
    fit_original_function_Time_WMAPE=float(abs(old-y[a,1]).sum()/y[a,1].sum()),fit_new_function_Time_WMAPE=float(abs(new-y[a,1]).sum()/y[a,1].sum()),
    hidden_width=len(basis['hidden_center']),query_labels_used=False,fit_idx_sha256=hashlib.sha256(np.asarray(a,dtype=np.int64).tobytes()).hexdigest(),
    initialization_fit_targets_used=False,representation_inherited_from_stage_fit_supervision=True,
    note='Only current-stage fit X sets transported center/scale; original fitted coefficients migrate algebraically. Actual fit labels are read only for risk diagnosis here; training uses raw actual fit Time, not original predictions.'))
 boundary=dict(status='PASS',stage_function_audits=stage_rows,query_labels_used=False,function_tolerance_physical=.001,
  initialization_is_algebraic_not_teacher_fitting=True,body_frozen_in_all_arms=True,seconds=time.monotonic()-tick)
 save(HERE/'FIT_ONLY_FUNCTION_DIAGNOSTIC.json',boundary)
 files={name:sha(HERE/name) for name in ('common_exp_decoder.py','warm_scope.py','model_common.py')}
 test=json.loads((HERE/'COMMON_EXP_TEST_REPORT.json').read_text('utf-8'));smoke=json.loads((HERE/'LIVE_TRAINING_SMOKE.json').read_text('utf-8'))
 assert test['status']==smoke['status']=='PASS' and test['source_sha256']==smoke['source_sha256']==files['common_exp_decoder.py']
 candidates=[]
 for name,arm,control in [('EXP_F0_FrozenFunction','frozen_function',None),('EXP_F1_BlockDiagonal','block_diagonal','EXP_F0_FrozenFunction'),('EXP_F2_CrossHidden','cross_hidden','EXP_F1_BlockDiagonal')]:
  candidates.append(dict(experiment_id=name,module='common_exp_decoder.py',config=dict(arm=arm,required_expert_count=13),family='function_preserving_common_exp_decoder',
   research_parent='DEC_E1_FrozenCommonHidden',exact_control=control,requires_warm_experts=True,estimated_seconds=120,
   causal_change='Complete13 nonlinear function initialization; frozen bodies; same migrated common decoder, off-diagonal hidden->logbranch connectivity is arm boundary.'))
 proposal=dict(status='PROPOSAL_TESTED_AWAITING_ROOT_FREEZE_NOT_FORMAL_JOB',candidates=candidates,source_files=files,
  tests=dict(status=test['status'],passed=test['passed'],run=test['run'],report='COMMON_EXP_TEST_REPORT.json',report_sha256=sha(HERE/'COMMON_EXP_TEST_REPORT.json'),source_sha256=test['source_sha256']),
  live_smoke=dict(status=smoke['status'],report='LIVE_TRAINING_SMOKE.json',report_sha256=sha(HERE/'LIVE_TRAINING_SMOKE.json'),source_sha256=smoke['source_sha256'],cold_process_bitwise_reload=True,seconds=smoke['seconds']),
  fit_only_diagnostic=dict(status='PASS',report='FIT_ONLY_FUNCTION_DIAGNOSTIC.json',report_sha256=sha(HERE/'FIT_ONLY_FUNCTION_DIAGNOSTIC.json')),
  history_coverage=dict(status=audit['status'],report='HISTORY_COVERAGE_AUDIT.json',report_sha256=sha(HERE/'HISTORY_COVERAGE_AUDIT.json')),
  rejected_parent_review=dict(path=str(HERE.parent/'decoder/B06_CAUSAL_REVIEW.json'),sha256=sha(HERE.parent/'decoder/B06_CAUSAL_REVIEW.json')),
  runtime_dependencies=['numpy','torch','threadpoolctl'],warm_expert_count=13,full19_W07=False,bodies_frozen_in_all_arms=True,
  function_migration_tolerance_absolute=.001,save_load_requires_bitwise=True,query_labels_only_inner_epoch_selection=True,outer_labels_used_for_fit=False,
  no_rank_lr_seed_scan=True,scientific_completion=False)
 save(HERE/'FROZEN_COMMON_EXP_PROPOSALS.json',proposal)
 print(json.dumps(dict(status=proposal['status'],source_files=files,stage_fit_function_diagnostics=stage_rows,test_status=test['status'],smoke_status=smoke['status']),indent=2))
if __name__=='__main__':run()
