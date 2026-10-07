"""Bounded SOURCE evidence: synthetic tensors only; never official fits."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

P = Path(__file__).resolve().parent
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
groups = []
started = time.perf_counter()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    groups.append(name)


main = module('SOURCE_wrapper_test', P/'main.py')
before = set(sys.modules)
try:
    main.fit_predict()
except PermissionError:
    pass
else:
    raise AssertionError('Absent gate ran numerical import')
check('absent_ROOT_GATE_rejected_before_numeric_import', not ({'numpy','torch'} & (set(sys.modules)-before)))
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
s = module('SOURCE_synthetic_numeric', P/'source.py')
rng = np.random.default_rng(90)
u = np.linspace(-2, 2, 24)
x = np.c_[u, u + .08*rng.normal(size=len(u)), rng.normal(size=len(u)), np.arange(len(u)) % 3]
names = ['pressureA','pressureB','temperature','spout_no']
prep = s.Prep(x, names)
z = prep.transform(x)
check('fit_only_prep_missing_unknowncategory_without_refit',
      np.isfinite(prep.transform(np.array([[np.nan, 0, 0, 99.]]))).all()
      and prep.transform(np.array([[np.nan, 0, 0, 99.]]))[0,-1] == 1)
features, mask, feature_metadata = s.rff_features(z[:, :3])
check('nonlinear_RFF_interfield_mask_excludes_same_field',
      features.shape == (24,6) and not mask[:2,:2].any()
      and mask[0,2] and feature_metadata['excludes_spout_parent_targets_query'])
logits = torch.linspace(-.3, .3, 24, dtype=torch.float64, requires_grad=True)
p = s.probabilities(logits)
loss, _, _ = s.decorrelation_objective(features, mask, p)
gradient = torch.autograd.grad(loss, logits)[0]
eps = 1e-6
plus = logits.detach().clone(); minus = logits.detach().clone()
plus[5] += eps; minus[5] -= eps
fd = (s.decorrelation_objective(features,mask,s.probabilities(plus))[0]
      - s.decorrelation_objective(features,mask,s.probabilities(minus))[0]) / (2*eps)
check('weighted_covariance_gradient_matches_finite_difference', abs(float(fd-gradient[5])) < 1e-8)
parent = np.c_[np.full(24,500.), 120+3*u]
y = parent.copy(); y[:,1] += 1.5*u + .5*x[:,2]
qx = x[:7].copy(); qp = parent[:7].copy()
results = {}
for arm in s.ARMS:
    result = s.fit_predict({'arm':arm},x,y,parent,qx,qp,names,77,selection_y=y[:7])
    results[arm] = result
    d = result['diagnostics']; w = d['weight_learning']
    check(arm+'_finite64weight32supervised_correct_VJP_budget',
          d['optimizer_updates']==32 and d['training_primary_VJPs']==32
          and w['optimizer_steps']==64 and w['training_weight_VJPs']==64
          and d['extra_diagnostic_VJPs']==0 and len(result['curves'])==33)
    check(arm+'_bounded_weights_mass_ESS',
          .25-1e-12 <= w['weight_min'] <= w['weight_max'] <= 4+1e-12
          and abs(w['weight_mean']-1)<1e-12 and w['ESS']>=len(x)/4-1e-12)
    check(arm+'_inner_only_bookends_and_Iron_parent_bits',
          [r['epoch'] for r in result['curves'] if 'selection_time_mae_min' in r]==[0,32]
          and np.array_equal(result['prediction'][:,0],qp[:,0]))
check('paired_same_initial_predictor_and_same_Xonly_learned_weights',
      results['uniform']['diagnostics']['initial_parameter_sha256'] == results['decorrelated']['diagnostics']['initial_parameter_sha256']
      and results['uniform']['diagnostics']['weight_learning']['weights_sha256'] == results['decorrelated']['diagnostics']['weight_learning']['weights_sha256'])
check('new_fit_measure_actually_nonuniform_not_an_inert_extra_branch',
      results['decorrelated']['diagnostics']['weight_learning']['weight_min'] < .99
      and results['uniform']['diagnostics']['used_weights_sha256'] != results['decorrelated']['diagnostics']['used_weights_sha256']
      and not np.array_equal(results['uniform']['terminal_model'].predict(qx,qp),
                             results['decorrelated']['terminal_model'].predict(qx,qp)))
state = {**s.FIXED,'arm':'decorrelated','epochs':0}
refit0=s.fit_predict({'arm':'decorrelated'},x,y,parent,qx,qp,names,77,selected_settings=state)
check('query_truth_NaN_not_an_argument_parent0_genuine_zero_both_optimizers',
      refit0['diagnostics']['optimizer_updates']==0
      and refit0['diagnostics']['weight_optimizer_updates']==0
      and np.array_equal(refit0['prediction'],qp))
try:
    s.fit_predict({'arm':'decorrelated'},x,y,parent,qx,qp,names,77,
                  selected_settings={**state,'epochs':12})
except ValueError:
    groups.append('wrong_refit_clock_rejected')
else:
    raise AssertionError('Wrong refit clock accepted')
tree=ast.parse((P/'source.py').read_text())
weights_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fit_weights')
check('fit_weight_function_has_no_label_parent_query_interface',
      [a.arg for a in weights_node.args.args]==['continuous','callback']
      and not any(isinstance(n,ast.Name) and n.id in ['y','parent','query_x','query_parent','selection_y'] for n in ast.walk(weights_node)))
report=dict(status='SOURCE_SYNTHETIC_CONTRACTS_PASS_ACTUAL_PENDING',groups=groups,count=len(groups),
            source_sha256=hashlib.sha256((P/'source.py').read_bytes()).hexdigest(),
            wrapper_sha256=hashlib.sha256((P/'main.py').read_bytes()).hexdigest(),
            test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            synthetic_fits=2, synthetic_supervised_updates=64, synthetic_weight_updates=128,
            synthetic_VJPs=192, zero_budget_fixture_calls=1,
            actual_fits=0, official_target_decodes=0, parent_or_checkpoint_loads=0,
            real_child_processes=0, same_process_toy_only=True,
            elapsed_seconds=time.perf_counter()-started)
(P/'GENERATED_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
print(json.dumps(report))
