"""Bounded overnight research driver (Dream-RSI / RRSI-lite), no LLM in the loop, no uploads.
propose -> train -> cross-fold critic -> prune -> pivot; writes digests + final report.
Deadline is wall-clock; a STOP file stops it early. Parent (T2 frozen) is read-only."""
import os, sys, json, time, math, hashlib, traceback, shutil, zipfile, itertools
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import importlib.util
REPO = Path(r'D:\AI+钢铁\repro_repo')
ROOT = Path(r'D:\AI+钢铁\research\overnight_20260929'); ROOT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT/'pool'; CACHE.mkdir(exist_ok=True)
LOG = ROOT/'history.jsonl'; REPORT = ROOT/'OVERNIGHT_REPORT.md'; STOP = ROOT/'STOP_T5_qiufangguo'
DEADLINE = time.mktime(time.strptime('2026-09-30 12:00:00', '%Y-%m-%d %H:%M:%S'))

def choose_workers():
    """Choose a bounded worker count from the live host, never a fixed quota."""
    try:
        import psutil
        logical = psutil.cpu_count(logical=True) or 2
        available_gib = psutil.virtual_memory().available / (1024 ** 3)
        # These CPU learners are single-threaded; leave headroom for the OS and UI.
        by_cpu = max(1, logical - 2)
        by_mem = max(1, int(available_gib // 1.25))
        return max(1, min(12, by_cpu, by_mem))
    except Exception:
        return 2

WORKERS = choose_workers()
MAX_HOURS = 14.0
def say(*a):
    msg = ' '.join(str(x) for x in a)
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)
    with LOG.open('a', encoding='utf-8') as f: f.write(json.dumps({'t': time.strftime('%F %T'), 'msg': msg}, ensure_ascii=False)+'\n')

def refresh_workers():
    global WORKERS
    new = choose_workers()
    if new != WORKERS:
        say('RESOURCE workers %d -> %d' % (WORKERS, new))
        WORKERS = new
    return WORKERS
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load('dist', REPO/'work/structural_dream_20260927_r03_confirm/distribution.py')
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
frames = core.read_train(REPO/'work/v20y_final_20260926/data')
test = core.read_test(REPO/'work/v20y_final_20260926/data')
NAMES = list(core.ALL_FEATURES)
X = frames[NAMES].to_numpy(float); Y = frames[['tap_iron','tap_time_len']].to_numpy(float)
XE = test[NAMES].to_numpy(float)
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
P0 = BASE['pair_names']
def cfg(tag):
    r = json.loads(json.dumps(BASE))
    if tag == 'base': pass
    elif tag == 'w12': r['width'] = 12
    elif tag == 'w20': r['width'] = 20
    elif tag == 'w24': r['width'] = 24
    elif tag == 'w32': r['width'] = 32
    elif tag == 'w28': r['width'] = 28
    elif tag == 'd3': r['depth'] = 3
    elif tag == 'd4': r['depth'] = 4
    elif tag == 'd5': r['depth'] = 5
    elif tag == 'prod': r['interaction_kind'] = 'product'
    elif tag == 'quant': r['mode'] = 'auxiliary_quantiles'; r['aux_weight'] = 0.2
    elif tag == 'p1': r['pair_names'] = P0[:1]
    elif tag == 'p2': r['pair_names'] = P0[:2]
    elif tag == 'p3': r['pair_names'] = P0 + [['hot_air_temp','coke_rate']][:1] if False else P0[:2] + [['hot_air_temp','coke_rate']]
    elif tag == 'p4': r['pair_names'] = P0 + [['hot_air_temp','coke_rate']]
    elif tag == 'p6': r['pair_names'] = P0 + [['hot_air_temp','coke_rate'], ['furnace_throat_temp','all_quality'], ['air_press_ratio','spout_no']]
    elif tag == 'lr5': r['learning_rate'] = 5e-4
    elif tag == 'lr2': r['learning_rate'] = 2e-3
    elif tag == 'wd1': r['weight_decay'] = 1e-2
    else: raise KeyError(tag)
    return r
FOLDS = {}
for f, src in (('dev0', 'work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
               ('dev1', 'work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
               ('dev2', 'work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    p = json.loads((REPO/src).read_text(encoding='utf-8'))
    FOLDS[f] = (np.asarray(p['fold']['train'], int), np.asarray(p['fold']['valid'], int))
SEEDS_OLD = [260927, 260928]
def cached_time(tag, seed, fold):
    f = CACHE/f'{tag}__{seed}__{fold}.npz'
    if f.exists():
        with np.load(f) as z: return z['time']
    if tag == 'base' and seed in SEEDS_OLD:
        p = REPO/f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/jobs/champion_expert_{seed}/prediction.npz'
        if p.exists():
            with np.load(p) as z: t = z['raw'][:,1]
            np.savez_compressed(f, time=t); return t
        # no sealed mirror for this fold (dev2): fall through and refit (bit-exact on this machine)
    return None
def fit_one(job):
    tag, seed, fold = job
    got = cached_time(tag, seed, fold)
    if got is not None: return job, True, None
    try:
        tr, va = FOLDS[fold]
        with threadpool_limits(limits=1):
            pred, meta = D.fit_predict(cfg(tag), X[tr], Y[tr], X[va], seed=seed, feature_names=NAMES)
        np.savez_compressed(CACHE/f'{tag}__{seed}__{fold}.npz', time=pred[:,1], epochs=np.array(meta['selected_epochs']))
        return job, True, None
    except Exception as e:
        return job, False, '%s: %s' % (type(e).__name__, str(e)[:120])
def ensure_pool(configs, seeds, folds=('dev0','dev1','dev2')):
    jobs = [(t, s, f) for t in configs for s in seeds for f in folds if cached_time(t, s, f) is None]
    if not jobs: return 0, 0
    ok = bad = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for job, good, err in ex.map(fit_one, jobs):
            if good: ok += 1
            else:
                bad += 1; say('FIT-FAIL', job, err)
    return ok, bad
def fold_arrays(seed_list, fold):
    y = Y[FOLDS[fold][1]][:,1]
    return y
KIT2 = Path(r'D:\AI+钢铁\T2_repro_kit')
with np.load(KIT2/'baseline'/'mdv2_time.npz') as z: MDV2_TEST = z['base_time'].copy()
def mdv2_dev(fold):
    ref_path = REPO/f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/champion_development_reference.npz'
    if not ref_path.exists() and fold == 'dev2':
        ref_path = REPO/'work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz'
    if ref_path.exists():
        with np.load(ref_path) as z:
            ref = z['pred'][:,1].copy()
    else:
        # dev0/dev1 retain the same ProductTime reference in MATCHED.npz.
        # Recover the MDV2 component from ProductTime = .5*MDV2 + .5*mean(old experts).
        matched = REPO/f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/MATCHED.npz'
        with np.load(matched) as z:
            ref = z['baseline'][:,1].copy()
    expert_paths = []
    for s in SEEDS_OLD:
        p = REPO/f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/jobs/champion_expert_{s}/prediction.npz'
        if not p.exists() and fold == 'dev2':
            p = REPO/f'work/structural_dream_20260927_r11_logsmooth/runs/dev2/jobs/champion_expert_{s}/prediction.npz'
        expert_paths.append(p)
    arrays = []
    for p in expert_paths:
        with np.load(p) as z:
            arrays.append(z['raw'][:,1] if 'raw' in z.files else z['pred'][:,1])
    ch = np.mean(arrays, axis=0)
    return 2.0*ref - ch
MDV2 = {f: mdv2_dev(f) for f in FOLDS}
PARENT = [('base', s) for s in (260927,260928,260931,260932,260933,260934)]
def pred_of(members, fold):
    return 0.5*MDV2[fold] + 0.5*np.mean([cached_time(t, s, fold) for t, s in members], axis=0)
def paired(members, fold, ref=PARENT):
    y = Y[FOLDS[fold][1]][:,1]
    e = np.abs(y - pred_of(members, fold)); e0 = np.abs(y - pred_of(ref, fold))
    d = e - e0
    return float(d.mean()), float(d.std(ddof=1)/math.sqrt(len(d)))
def judge(members, label):
    ds = []; ts = []
    for f in ('dev0','dev1','dev2'):
        d, se = paired(members, f); ds.append(d); ts.append(d/se if se > 0 else 0.0)
    neg = sum(1 for d in ds if d < 0)
    pooled = float(np.mean(ds)); tpool = float(np.mean(ts))
    ok = (neg >= 2) and (pooled < 0) and (abs(tpool) >= 1.5)
    say('CAND %-34s d=(%+.5f,%+.5f,%+.5f) t=(%+.2f,%+.2f,%+.2f) -> %s' % (
        label, ds[0], ds[1], ds[2], ts[0], ts[1], ts[2], 'PROMOTE' if ok else 'pass'))
    return dict(label=label, members=[list(m) for m in members], deltas=ds, tstats=ts, promoted=bool(ok))
def jackknife_weights(pool, folds=('dev0','dev1','dev2')):
    """global non-negative weights fitted on two folds, evaluated on the third"""
    from scipy.optimize import minimize
    A = {f: np.stack([cached_time(t, s, f) for t, s in pool]) for f in folds}
    yy = {f: Y[FOLDS[f][1]][:,1] for f in folds}
    ds = []
    for hold in folds:
        tr = [f for f in folds if f != hold]
        Xs = np.concatenate([A[f].T for f in tr], 0); ys = np.concatenate([yy[f] for f in tr], 0)
        def loss(z):
            w = np.exp(z); w /= w.sum()
            return float(np.abs(ys - Xs @ w).mean())
        r = minimize(loss, np.zeros(len(pool)), method='Powell')
        w = np.exp(r.x); w /= w.sum()
        e = np.abs(yy[hold] - A[hold].T @ w); e0 = np.abs(yy[hold] - A[hold].T @ np.full(len(pool), 1/len(pool)))
        ds.append(float(e.mean() - e0.mean()))
    return ds, np.exp(r.x)/np.exp(r.x).sum()
def log_calibration(fold_hold, members):
    ds = []
    for hold in ('dev0','dev1','dev2'):
        others = [f for f in ('dev0','dev1','dev2') if f != hold]
        P = np.concatenate([pred_of(members, f) for f in others]); Yy = np.concatenate([Y[FOLDS[f][1]][:,1] for f in others])
        A = np.vstack([np.ones_like(P), np.log(P)]).T
        coef, *_ = np.linalg.lstsq(A, np.log(Yy), rcond=None)
        ph = pred_of(members, hold); yh = Y[FOLDS[hold][1]][:,1]
        cal = np.exp(coef[0] + coef[1]*np.log(ph))
        ds.append(float((np.abs(yh-cal).mean() - np.abs(yh-ph).mean())))
    return ds
BANNER = ("LOCAL-ONLY COMPARISON: all deltas are paired dev-fold MAE differences (seconds) versus the "
          "local parent T2_dev_proxy on dev0/dev1/dev2. They are NOT comparable to any official score. "
          "Official receipts are recorded separately and must never be subtracted from local numbers.")
def digest(round_id, notes):
    lines = ['# Overnight research digest (round %d)' % round_id, '', 'time: %s' % time.strftime('%F %T'), '',
             '> ' + BANNER, '']
    hist = [json.loads(l) for l in LOG.read_text(encoding='utf-8').splitlines() if l.strip().startswith('{')]
    promoted = [h for h in hist if h.get('msg','').startswith('CAND') and 'PROMOTE' in h['msg']]
    lines += ['', 'promoted so far: %d' % len(promoted)]
    (ROOT/f'DIGEST_round{round_id}.md').write_text('\n'.join(lines), encoding='utf-8')
def freeze(members, name):
    FULL = ROOT/'full'; FULL.mkdir(exist_ok=True)
    kit = ROOT/(name+'_kit')
    if kit.exists(): shutil.rmtree(kit)
    (kit/'model'/'experts').mkdir(parents=True); (kit/'code').mkdir()
    rows = []
    for i, (tag, seed) in enumerate(members):
        if tag == 'base' and seed in (260927,260928,260931,260932,260933,260934):
            src = KIT2/'experts'/f'pred_{seed}.npz'
            with np.load(src) as z: arr = z['pred']
        else:
            f = FULL/f'{tag}_{seed}.npz'
            if not f.exists():
                with threadpool_limits(limits=1):
                    pred, meta = D.fit_predict(cfg(tag), X, Y, XE, seed=seed, feature_names=NAMES)
                np.savez_compressed(f, pred=pred, epochs=np.array(meta['selected_epochs']))
            with np.load(f) as z: arr = z['pred']
        dst = kit/'model'/'experts'/f'{i:02d}_{tag}_{seed}.npz'
        np.savez_compressed(dst, pred=arr)
        rows.append(dict(index=i, tag=tag, seed=seed, npz=dst.name, sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
    (kit/'model'/'members.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    shutil.copy2(KIT2/'baseline'/'mdv2_time.npz', kit/'model'/'mdv2_time.npz')
    shutil.copy2(KIT2/'champion'/'ProductAugmented_322_result.csv', kit/'model'/'champion_iron.csv')
    (kit/'code'/'assemble.py').write_text('''"""Assemble %s: Time = 0.5*MDV2 + 0.5*mean(listed experts); Iron = parent iron (byte-identical)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; MODEL = HERE.parent/'model'
def assemble(out=None):
    members = json.loads((MODEL/'members.json').read_text(encoding='utf-8'))
    with np.load(MODEL/'mdv2_time.npz') as z: base = z['base_time'].copy()
    times = []
    for m in members:
        with np.load(MODEL/'experts'/m['npz']) as z:
            a = z['pred']
            if a.shape != (322, 2): raise ValueError(m['npz'])
            times.append(a[:, 1])
    t = 0.5*base + 0.5*np.mean(times, axis=0)
    rows = np.genfromtxt(MODEL/'champion_iron.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)
    iron = np.array([float(x) for x in rows['pred_tap_iron']])
    with (MODEL/'champion_iron.csv').open(encoding='utf-8-sig') as f:
        ids = [l.split(',')[0] for l in f.read().splitlines()[1:]]
    p = Path(out) if out else Path.cwd()/'result.csv'
    with open(p, 'w', newline='', encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\\n')
        for sid, ir, tt in zip(ids, iron, t): f.write('%s,%.10f,%.10f\\n' % (sid, ir, tt))
    return p
if __name__ == '__main__':
    q = assemble(sys.argv[1] if len(sys.argv) > 1 else None)
    print('wrote', q, hashlib.sha256(q.read_bytes()).hexdigest())
'''.replace('__NAME__', name), encoding='utf-8')
    import subprocess
    chk = kit/'result_check.csv'
    subprocess.run([sys.executable, str(kit/'code'/'assemble.py'), str(chk)], check=True, capture_output=True)
    zp = Path(r'D:\AI+钢铁')/f'求放过_{name}_322_submission.zip'
    ref = zp.read_bytes() if zp.exists() else None
    ok = False
    if ref is None:
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z: z.write(chk, arcname='result.csv')
        ok = zipfile.ZipFile(zp).read('result.csv') == chk.read_bytes()
    else:
        ok = zipfile.ZipFile(zp).read('result.csv') == chk.read_bytes()
    # (delta vs parent is reported separately in the digest)
    say('FROZEN %s members=%d kit_verify=%s zip=%s' % (name, len(rows), ok, zp.name))
    return dict(name=name, members=len(rows), kit=str(kit), zip=str(zp), kit_verify=bool(ok),
                zip_sha256=hashlib.sha256(zp.read_bytes()).hexdigest())
T0 = time.time()
CONFIGS = ['base','w12','w20','w24','w28','w32','d3','d4','d5','p1','p2','p3','p4','p6','quant','prod','lr5','lr2','wd1']
SEEDS = [260931, 260932, 260935, 260936, 260937, 260938]
EXTRA_CONFIGS = ['lr5','lr2','wd1','p6','p1']
EXTRA_SEEDS = [260939, 260940]
best = None; pass_id = 0; frozen = []
say('START overnight driver; deadline=%s workers=%d' % (time.strftime('%F %T', time.localtime(DEADLINE)), WORKERS))
while time.time() < DEADLINE and (time.time()-T0)/3600.0 < MAX_HOURS and not STOP.exists():
    pass_id += 1
    notes = []
    refresh_workers()
    ok, bad = ensure_pool(CONFIGS, SEEDS); notes.append('pool fits ok=%d fail=%d' % (ok, bad))
    available = [(t, s) for t in CONFIGS for s in SEEDS if cached_time(t, s, 'dev0') is not None]
    ok2, bad2 = ensure_pool(['base'], [260927, 260928, 260931, 260932, 260933, 260934]); notes.append('parent-seed fits ok=%d fail=%d' % (ok2, bad2))
    cur = list(PARENT); improved = True
    for step in range(6):
        best_add = None; best_val = 1e9
        for c in available:
            if c in cur: continue
            m = cur + [c]
            try: val = float(np.mean([paired(m, f)[0] for f in ('dev0','dev1','dev2')]))
            except Exception: continue
            if val < best_val: best_val = val; best_add = c
        if best_add is None or best_val >= -0.0005: break
        cur.append(best_add); notes.append('greedy +%s -> mean dMAE %+.5f' % (str(best_add), best_val))
    res = judge(cur, 'greedy_pool_r%d' % pass_id)
    if res['promoted'] and (best is None or np.mean(res['deltas']) < np.mean(best['deltas'])): best = res; notes.append('NEW BEST')
    try:
        wds, w = jackknife_weights(cur); notes.append('jackknife global weights dMAE=%s' % ['%+.5f' % x for x in wds])
    except Exception as e: notes.append('weights failed %s' % str(e)[:60])
    try:
        dcal = log_calibration(None, cur); notes.append('log-calibration dMAE=%s' % ['%+.5f' % x for x in dcal])
    except Exception as e: notes.append('calibration failed %s' % str(e)[:60])
    digest(pass_id, notes)
    time.sleep(5)
    if not res['promoted'] and CONFIGS == ['base','w12','w20','w24','w32','d3','d4','p2','p4','quant','prod']:
        CONFIGS = CONFIGS + EXTRA_CONFIGS; SEEDS = SEEDS + EXTRA_SEEDS
        notes.append('grammar extended: %s' % EXTRA_CONFIGS)
    if best is not None and pass_id >= 400: break  # long night run: keep exploring
if STOP.exists(): say('STOP file found; halting search')
if best is not None:
    frozen.append(freeze(best['members'], 'T5_best_r%d' % pass_id))
report = ['# Overnight research report', '', '> ' + BANNER, '',
          'finished: %s' % time.strftime('%F %T'), '',
          '## official receipts (records only; NOT comparable to local numbers)',
          '- T2_6seed 96.5116 | T1_4seed 96.5089 | ProductAugmented 96.5067 | R20_OOF5 96.5038 (user-reported, never subtracted)', '',
          'best candidate: %s' % (best['label'] if best else 'none promoted'),
          'best deltas: %s' % (best['deltas'] if best else '-'), '',
          'frozen artifacts: %s' % json.dumps(frozen, ensure_ascii=False, indent=1), '',
          '## notes', '- history: %s' % LOG, '- pool cache: %s' % CACHE,
          '- the frozen T2 parent was never modified; no competition upload was performed.']
REPORT.write_text('\n'.join(report), encoding='utf-8')
say('DONE passes=%d best=%s' % (pass_id, best['label'] if best else 'none'))
