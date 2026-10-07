"""Actual FIT-only semantic/paired isolation gates before independent freeze."""
import importlib.util
import pickle
import sys
import time
import numpy as np
from common import ROOT, read, write, sha
phase = ROOT / 'soft_origin_v21'; sys.path.insert(0, str(phase))
import soft_model as new
import posterior_model as hard
import honest_model as forest
prior_path = ROOT / 'posterior_origin_v20/snapshot/posterior_model.py'
if sha(prior_path) != sha(phase / 'posterior_model.py'): raise ValueError('Hard source drift')
spec = importlib.util.spec_from_file_location('actual_hard_prior', prior_path)
prior = importlib.util.module_from_spec(spec); sys.modules[spec.name] = prior; spec.loader.exec_module(prior)
plans = read(phase / 'DATA_MANIFEST.json')['plans']; rows = []; start = time.monotonic()
tiny = dict(trees=8, burn=8, retain=8, thin=1, max_depth=3, min_leaf=16, cut_count=8)
for fold, plan in plans.items():
    d = dict(np.load(plan['inner'], allow_pickle=False)); x, y = d['fit_x'], d['fit_y']
    if sha(plan['inner']) != plan['inner_sha256'] or set(d['fit_ids']) & set(d['query_ids']): raise ValueError('Actual identity boundary')
    cfg = next(c for c in hard.recommended_configs() if c['id'] == 'B_time_mean'); cfg['sampler'] = tiny
    a = hard.create(cfg); b = prior.create(cfg)
    ra = a.fit(x, y, fixed=1); rb = b.fit(x, y, fixed=1)
    if ra['curves'] != rb['curves'] or ra['stage_events'] != rb['stage_events'] or not np.array_equal(a.predict(x), b.predict(x)):
        raise ValueError('Actual hard short trajectory')
    models = []; results = []
    for name in ('S_time_fixed', 'S_time_adaptive', 'S_time_last', 'S_time_median'):
        cfg = next(c for c in new.recommended_configs() if c['id'] == name); cfg['sampler'] = tiny
        m = new.create(cfg); r = m.fit(x, y, fixed=1); models.append(m); results.append(r)
    if len({models[i].chains[0].bank_sha256 for i in (1, 2, 3)}) != 1: raise ValueError('Same actual adaptive chain')
    if models[0].chains[0].burn_state_sha256 != models[1].chains[0].burn_state_sha256 or results[0]['stage_events'][:8] != results[1]['stage_events'][:8]:
        raise ValueError('Actual shared fixed/adaptive burn state')
    for m in models:
        if not np.array_equal(m.predict(x)[:, 0], x[:, 22]) or not np.array_equal(m.predict(x), pickle.loads(pickle.dumps(m)).predict(x)):
            raise ValueError('Actual oldIron/saved inference')
    cfg = next(c for c in new.recommended_configs() if c['id'] == 'S_direct_adaptive'); cfg['sampler'] = tiny
    a = new.create(cfg); b = new.create(cfg); q = x.copy(); q[:, 22:] = np.nan
    ra = a.fit(x, y, fixed=1); rb = b.fit(q, y, selection=('invalid', object()), fixed=1)
    if ra['stage_events'] != rb['stage_events'] or not np.array_equal(a.predict(x), b.predict(q)):
        raise ValueError('Actual direct parent-blind/fixed selection')
    if sha(phase/'honest_model.py') != sha(ROOT/'local_linear_origin_v11/snapshot/honest_model.py'):
        raise ValueError('Actual strong source drift')
    rows.append(dict(fold=fold, data_sha256=sha(plan['inner']), fit_rows=len(x), actual_hard_short_trajectory_exact=True,
        actual_same_adaptive_bank=True, actual_shared_burn=True, oldIron_and_saved_inference_exact=True,
        direct_NaN_parent_blind=True, query_truth_opened=False,
        actual_bandwidth_accepts=sum(t['bandwidth_accepted'] for t in results[1]['stage_events'])))
    print(dict(fold=fold, actual_FIT_gate_done=True), flush=True)
# Prespecified single full-budget FIT-only feasibility run, not another CV exposure.
d = dict(np.load(next(iter(plans.values()))['inner'], allow_pickle=False))
cfg = next(c for c in new.recommended_configs() if c['id'] == 'S_time_adaptive')
m = new.create(cfg); tick = time.monotonic(); r = m.fit(d['fit_x'], d['fit_y'], fixed=1)
benchmark = dict(seconds=time.monotonic()-tick, sweeps=len(r['stage_events']), retained_draws=len(m.chains[0].draws),
    actual_grows=sum(t['actual_grows'] for t in r['stage_events']), actual_prunes=sum(t['actual_prunes'] for t in r['stage_events']),
    actual_bandwidth_accepts=sum(t['bandwidth_accepted'] for t in r['stage_events']),
    maximum_partial_sum_error=max(t['partial_sum_max_error'] for t in r['stage_events']), query_truth_opened=False)
write(phase/'ACTUAL_PRE_FREEZE_GATE.json', dict(passed=True, folds=rows, full_FIT_budget_benchmark=benchmark,
    source_sha256=sha(phase/'soft_model.py'), hard_source_sha256=sha(phase/'posterior_model.py'),
    seconds=time.monotonic()-start, no_query_truth_or_original689=True,
    short_budgets_are_engineering_not_scientific_configs=True, scope='FIT-only engineering/feasibility, not score evidence'))
print(dict(passed=True, actual_FIT_folds=len(rows), full_budget=benchmark))
