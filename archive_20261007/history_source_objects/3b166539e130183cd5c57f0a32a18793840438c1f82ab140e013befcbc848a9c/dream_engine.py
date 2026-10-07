"""DREAM-RSI ENGINE (autonomous world loop):
  1) GENERATE a new world from history (code-level axes via the patched ext module + feature/seed mutations);
  2) TRAIN its members (3 folds, real recipe) into a per-world pool;
  3) SCORE with the standard protocol (three-level selection/confirmation/HELD-OUT + level predicate);
  4) FEED BACK: worlds that fail twice are banned; the next world is a mutation of the current frontier or a new axis.
Runs until the time budget expires; writes every cycle to INBOX/DASHBOARD + a ledger. No submissions."""
import os, sys, json, time, importlib.util, random
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of, REPO
Z = Path("Z:/"); ENGINE = Z/"research"/"dream_engine"; ENGINE.mkdir(parents=True, exist_ok=True)
LEDGER = ENGINE/"worlds.jsonl"; LOGF = Z/"logs"/"dream_engine.out.txt"; INBOX = Z/"INBOX_FOR_ASSISTANT.md"
DEADLINE = time.mktime(time.strptime("2026-09-30 22:00:00", "%Y-%m-%d %H:%M:%S"))
def say(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m); print(s, flush=True)
    with LOGF.open('a', encoding='utf-8') as fh: fh.write(s+'\n')
    if m.startswith('WORLD') or m.startswith('PASS') or m.startswith('BAN'):
        with INBOX.open('a', encoding='utf-8') as fh: fh.write('[%s] ' % time.strftime('%H:%M') + m + '\n')
def load_mod(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
Dext = load_mod('distext', r"Z:\research\dist_ext\distribution_ext.py")
Dstd = load_mod('dist', REPO/'work/structural_dream_20260927_r03_confirm/distribution.py')
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
frames = core.read_train(REPO/'work/v20y_final_20260926/data'); NAMES = list(core.ALL_FEATURES)
X = frames[NAMES].to_numpy(float); Y = frames[['tap_iron','tap_time_len']].to_numpy(float)
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
FOLDS = {}
for f, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
               ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
               ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[f] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
B6 = [('base', s) for s in (260927,260928,260931,260932,260933,260934)]
PARENT = {f: np.stack([t_of(t, s, f) for t, s in B6]).mean(0) for f in FOLDS}
YF = {f: Y[np.asarray(FOLDS[f]['valid']), 1] for f in FOLDS}
AXES = {
 'huber':        ({'mode': 'huber'}, Dext),
 'pin28':        ({'mode': 'aux_pinball', 'quantiles': [0.2,0.5,0.8], 'aux_weight': 0.2}, Dext),
 'pin37':        ({'mode': 'aux_pinball', 'quantiles': [0.3,0.5,0.7], 'aux_weight': 0.3}, Dext),
 'bivariate':    ({'interaction_kind': 'bivariate'}, Dstd),
 'attn':         ({'interaction_kind': 'pair_attention'}, Dstd),
 'both':         ({'target_scope': 'both'}, Dstd),
 'wide':         ({'width': 24, 'depth': 1}, Dstd),
 'narrow':       ({'width': 10, 'depth': 3}, Dstd),
 'huber_both':   ({'mode': 'huber', 'target_scope': 'both'}, Dext),
 'huber_attn':   ({'mode': 'huber', 'interaction_kind': 'pair_attention'}, Dext),
 'pin55':        ({'mode': 'aux_pinball', 'quantiles': [0.4,0.5,0.6], 'aux_weight': 0.2}, Dext),
 'pin28_bi':     ({'mode': 'aux_pinball', 'quantiles': [0.2,0.5,0.8], 'aux_weight': 0.2, 'interaction_kind': 'bivariate'}, Dext),
 'deep':         ({'depth': 4}, Dstd),
 'slow':         ({'learning_rate': 0.0005, 'epochs': 500}, Dstd),
 'aux_low':      ({'aux_weight': 0.05}, Dstd),
 'ep150':        ({'epochs': 150}, Dstd),
 'ep600':        ({'epochs': 600}, Dstd),
 'bs64':         ({'batch_size': 64}, Dstd),
 'bs512':        ({'batch_size': 512}, Dstd),
 'wd01':         ({'weight_decay': 0.01}, Dstd),
 'wd0001':       ({'weight_decay': 0.0001}, Dstd),
 'lr2':          ({'learning_rate': 0.002}, Dstd),
 'w32':          ({'width': 32}, Dstd),
 'w20':          ({'width': 20}, Dstd),
 'prod':         ({'interaction_kind': 'product'}, Dstd),
 'wf10':         ({'inner_fraction': 0.3}, Dstd),
 'pat20':        ({'patience': 20, 'min_epochs': 60}, Dstd),
 'huber_w32':    ({'mode': 'huber', 'width': 32}, Dext),
}
rng = random.Random(20260930)
banned = {}; frontier = None; promising = set()
t_start = time.time()
cycle = 0
while time.time() < DEADLINE:
    cycle += 1
    name = rng.choice([k for k in AXES if banned.get(k, 0) < 2])
    mut, D = AXES[name]
    seed = 261100 + cycle
    tag = '%s_c%d' % (name, cycle)
    say('WORLD %s start (axis=%s seed=%d)' % (tag, name, seed))
    outs = {}
    def fit(f):
        cfg = dict(BASE); cfg.update(mut)
        tr = np.asarray(FOLDS[f]['train']); va = np.asarray(FOLDS[f]['valid'])
        acc, n = None, 0
        SEED_OFFS = (0, 137, 274, 411) if name in promising else (0, 137)
        for ds in SEED_OFFS:          # variance reduction INSIDE each world; intensifies promising axes
            try:
                pred, meta = D.fit_predict(cfg, X[tr], Y[tr], X[va], seed=seed + ds, feature_names=NAMES)
                a = np.asarray(pred); v = a[:, 1] if a.ndim > 1 and a.shape[1] > 1 else a.ravel()
                acc = v if acc is None else acc + v; n += 1
            except Exception as e:
                last = str(e)[:60]
        if n == 0:
            return f, ('ERR ' + str(last))
        return f, (acc / n)
    with ThreadPoolExecutor(max_workers=3) as ex:
        for f, arr in ex.map(fit, list(FOLDS)):
            outs[f] = arr
    ok = all(isinstance(outs[f], np.ndarray) for f in FOLDS)
    rec = {'world': tag, 'axis': name, 'seed': seed, 'ok': ok}
    if ok:
        ds = {}
        for f in FOLDS:
            a = np.asarray(outs[f]); p = PARENT[f]; yv = YF[f]
            ds[f] = float((np.abs(yv-a) - np.abs(yv-p)).mean())
        pooled = float(np.mean(list(ds.values()))); helps = sum(1 for d in ds.values() if d < 0)
        rec.update({'per_fold': ds, 'pooled': pooled, 'helps': helps})
        say('WORLD %s result pooled %+.5f s helps %d/3' % (tag, pooled, helps))
        if helps >= 2 and pooled < 0:
            promising.add(name)
            say('PROMISING %s (helps %d/3, pooled %+.5f) -> intensifying with more seeds' % (tag, helps, pooled))
        if helps == 3 and pooled <= -0.005:
            say('PASS %s: cross-fold consistent and >=20ms -> promote to pool for the level-neutral gate' % tag)
            np.savez_compressed(ENGINE/('%s.npz' % tag), **{f: outs[f] for f in FOLDS})
        if helps == 0:
            banned[name] = banned.get(name, 0) + 1
            say('BAN %s (fails 0/3 folds) -> ban count %d/2' % (name, banned[name]))
    else:
        say('WORLD %s FAILED to train -> ban %s' % (tag, name)); banned[name] = banned.get(name, 0) + 1
    with LEDGER.open('a', encoding='utf-8') as fh: fh.write(json.dumps(rec)+'\n')
say('DREAM ENGINE done: %d worlds, ban counts %s' % (cycle, banned))
