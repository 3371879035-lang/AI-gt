"""Fine sweep of the ONLY mechanism with official positive transfer: level-controlled shape change.
Grid: w x alpha x k x selection criterion. Objective (receipt-informed): maximise |shape| - 60*level.
Writes the top candidates to INBOX so the 30-min wake-up carries them."""
import sys, json, time, itertools
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
Z = Path("Z:/"); LOGF = Z/"logs"/"fine_sweep.out.txt"; INBOX = Z/"INBOX_FOR_ASSISTANT.md"
def say(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m); print(s, flush=True)
    with LOGF.open('a', encoding='utf-8') as fh: fh.write(s+'\n')
def build():
    X, names, Y, parent_t, cover, folds, n = load_all()
    y = Y[:, 1]; FL = ("dev0","dev1","dev2")
    mem = json.loads((Z/'research'/'lineUnion'/'T5_union29_kit'/'model'/'members.json').read_text(encoding='utf-8'))
    MS = [(m['tag'], m['seed']) for m in mem]
    SUB = np.where(np.isfinite(parent_t))[0]
    fc = np.full(n, -1); po = np.full(n, -1)
    for ci, f in enumerate(FL):
        fi = np.asarray(folds[f]['valid']); fc[fi] = ci; po[fi] = np.arange(len(fi))
    def full(arrs):
        o = np.zeros(len(SUB))
        for ci, f in enumerate(FL):
            m = fc[SUB] == ci; o[m] = arrs[f][po[SUB][m]]
        return o
    M6 = full({f: np.stack([t_of(t, s, f) for t, s in (("base",260927),("base",260928),("base",260931),("base",260932),("base",260933),("base",260934))]).mean(0) for f in FL})
    MEM = np.stack([full({f: t_of(k[0], k[1], f) for f in FL}) for k in MS])
    def ref_and_ch(fold):
        rp = Z/'repro_repo'/f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/champion_development_reference.npz'
        if not rp.exists() and fold == 'dev2': rp = Z/'repro_repo'/'work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz'
        if rp.exists():
            with np.load(rp) as z: ref = z['pred'][:, 1].copy()
        else:
            with np.load(Z/'repro_repo'/f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/MATCHED.npz') as z: ref = z['baseline'][:, 1].copy()
        arr = []
        for s in (260927, 260928):
            p = Z/'repro_repo'/f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/jobs/champion_expert_{s}/prediction.npz'
            if not p.exists() and fold == 'dev2': p = Z/'repro_repo'/f'work/structural_dream_20260927_r11_logsmooth/runs/dev2/jobs/champion_expert_{s}/prediction.npz'
            with np.load(p) as z: arr.append(z['raw'][:, 1] if 'raw' in z.files else z['pred'][:, 1])
        return 2.0*ref - np.mean(arr, axis=0)
    MDV = full({f: ref_and_ch(f) for f in FL})
    return SUB, y, M6, MEM, MDV, parent_t
def run_cfg(args):
    w, a, k, crit = args
    SUB, y, M6, MEM, MDV, parent_t = build()
    P = w*MDV + (1-w)*M6
    b = {1: [], 2: [], 3: []}; lv = 0.0
    for seed in range(1, 7):
        bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for i in range(5):
            va_i = order[i::5]; tr_i = np.setdiff1d(SUB, va_i)
            va = np.isin(SUB, va_i); tr = np.isin(SUB, tr_i)
            if crit == 'robust':
                parts = np.array_split(np.arange(tr.sum()), 3)
                sc = np.stack([np.abs(MEM[:, tr][:, p]-y[SUB][tr][p]).mean(1) for p in parts]).max(0)
            else:
                sc = np.abs(MEM[:, tr]-y[SUB][tr]).mean(1)
            pick = np.argsort(sc)[:k]
            pred = (1-a)*P + a*MEM[pick].mean(0)
            pred = pred - float(np.mean(pred[tr]-P[tr]))
            lv = max(lv, abs(float(np.mean(pred[va]-P[va]))))
            b[bucket].append(float((np.abs(y[SUB][va]-pred[va]) - np.abs(y[SUB][va]-P[va])).mean()))
    r = {"arm": "w%.2f_a%.2f_k%d_%s" % (w, a, k, crit), "level": lv,
         "sel": float(np.mean(b[1])), "conf": float(np.mean(b[2])), "test": float(np.mean(b[3]))}
    r["neg"] = "%d/%d/%d" % (sum(1 for x in b[1] if x < 0), sum(1 for x in b[2] if x < 0), sum(1 for x in b[3] if x < 0))
    r["score"] = r["sel"] - 60.0*lv
    return r
if __name__ == '__main__':
    cfgs = [(w, a, k, c) for w in (0.62,0.66,0.70,0.74) for a in (0.30,0.35,0.40,0.45) for k in (12,16,20,24) for c in ("mae","robust")]
    say("fine sweep: %d configs" % len(cfgs))
    with ProcessPoolExecutor(max_workers=10) as ex:
        res = list(ex.map(run_cfg, cfgs))
    res.sort(key=lambda r: r["score"])
    for r in res[:10]:
        say("%-24s level %.4f sel %+.5f conf %+.5f test %+.5f neg %s score %+.5f" % (r["arm"], r["level"], r["sel"], r["conf"], r["test"], r["neg"], r["score"]))
    safe = [r for r in res if r["level"] <= 0.045 and r["neg"] == "10/10/9" or (r["level"] <= 0.045 and r["neg"].count("10") == 3)]
    best = res[0]
    with INBOX.open("a", encoding="utf-8") as fh:
        fh.write("[%s] FINE SWEEP: best=%s level=%.4f sel=%+.5f test=%+.5f | safe(level<=0.045)=%d\n" % (
            time.strftime("%H:%M"), best["arm"], best["level"], best["sel"], best["test"], len(safe)))
    (Z/"research"/"fine_sweep.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    say("FINE SWEEP done; best=%s" % best["arm"])
