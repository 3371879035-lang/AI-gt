"""Batch 2 of NEW neural members (no stopping): (a) the champion recipe with 8 fresh seeds, (b) objective/representation
mutations (interaction_kind, aux_weight+quantiles joint, feature-subset, pair-subset). Everything cached to the same
pool so eval_newpool.py can score old+new under the corrected three-level gate."""
import os, sys, json, time, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
REPO = Path(r'Z:/repro_repo'); Z = Path('Z:/'); POOL = Z/'research'/'newpool'/'pool'; LOGF = Z/'logs'/'newpool2.out.txt'
def say(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m); print(s, flush=True)
    with LOGF.open('a', encoding='utf-8') as fh: fh.write(s+'\n')
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load('dist', REPO/'work/structural_dream_20260927_r03_confirm/distribution.py')
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
frames = core.read_train(REPO/'work/v20y_final_20260926/data'); NAMES = list(core.ALL_FEATURES)
X = frames[NAMES].to_numpy(float); Y = frames[['tap_iron','tap_time_len']].to_numpy(float)
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
FOLDS = {}
for f, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
               ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
               ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[f] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
newseeds = [260951,260952,260953,260954,260955,260956,260957,260958]
VAR = []
for s in newseeds: VAR.append(('s%d' % s, {}))
VAR.append(('addi', {'interaction_kind': 'additive'}))
VAR.append(('ax10', {'aux_weight': 0.1}))
VAR.append(('ax30', {'aux_weight': 0.3}))
if isinstance(BASE.get('pair_names'), list) and len(BASE['pair_names']) >= 2:
    VAR.append(('pr1', {'pair_names': BASE['pair_names'][:1]}))
    VAR.append(('pr2', {'pair_names': BASE['pair_names'][:2]}))
if isinstance(BASE.get('input_features'), list) and len(BASE['input_features']) > 6:
    VAR.append(('if8', {'input_features': BASE['input_features'][:8]}))
def train_one(tag, mut, fold):
    out = POOL/('%s__%s__%s.npz' % (tag, '260950', fold))
    if out.exists(): return 'cached'
    cfg = dict(BASE); cfg.update(mut)
    tr = np.asarray(FOLDS[fold]['train']); va = np.asarray(FOLDS[fold]['valid'])
    try:
        pred, meta = D.fit_predict(cfg, X[tr], Y[tr], X[va], seed=260950, feature_names=NAMES)
        a = np.asarray(pred); np.savez_compressed(out, time=a[:, 1] if a.ndim > 1 else a)
        return 'ok %s %s' % (tag, fold)
    except Exception as e:
        return 'FAIL %s %s: %s' % (tag, fold, str(e)[:70])
if __name__ == '__main__':
    jobs = [(t, m, f) for (t, m) in VAR for f in FOLDS]
    say('BATCH2 start: %d fits (%d variants x 3 folds)' % (len(jobs), len(VAR)))
    with ThreadPoolExecutor(max_workers=14) as ex:
        res = list(ex.map(lambda j: train_one(*j), jobs))
    ok = sum(1 for r in res if r.startswith('ok')); cached = res.count('cached'); bad = [r for r in res if r.startswith('FAIL')]
    say('BATCH2 training: ok=%d cached=%d fail=%d' % (ok, cached, len(bad)))
    for r in bad[:6]: say('  ' + r)
    say('BATCH2 training done')
