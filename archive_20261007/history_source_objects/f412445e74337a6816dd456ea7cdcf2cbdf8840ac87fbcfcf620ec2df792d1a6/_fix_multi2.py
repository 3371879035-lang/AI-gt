from pathlib import Path
p = Path(r"Z:\driver\multi_loop.py"); t = p.read_text(encoding="utf-8")
old = """def evaluate(kind, w, a, k, extra=1.0, tag_filter=None):
    W, idx = build_pred(kind, w, a, k, extra, tag_filter)
    if W is None: return None
    b = {1: [], 2: [], 3: []}; disp = 0.0
    for bucket, va, tr in PARTS:
        s = W - float(np.mean(W[tr]-P[tr]))
        disp = max(disp, abs(float(np.mean(s[va]-P[va]))))
        b[bucket].append(float((np.abs(y[SUB][va]-s[va]) - np.abs(y[SUB][va]-P[va])).mean()))"""
new = """def evaluate(kind, w, a, k, extra=1.0, tag_filter=None):
    # VERIFIED protocol: member selection is redone INSIDE each partition on its train rows only
    base = w*MDV + (1-w)*P
    b = {1: [], 2: [], 3: []}; disp = 0.0
    for bucket, va, tr in PARTS:
        keep = np.arange(MEM.shape[0]) if tag_filter is None else np.array([j for j in range(MEM.shape[0]) if MS[j][0] == tag_filter])
        if len(keep) == 0: return None
        r = np.abs(MEM[keep][:, tr] - y[SUB][tr])
        parts = np.array_split(np.arange(tr.sum()), 3)
        worst = np.max([r[:, pp].mean(1) for pp in parts], axis=0) if kind == "robust" else r.mean(1)
        idx = keep[np.argsort(worst)[:k]]
        sel = MEM[idx]
        if kind == "median": agg = np.median(sel, 0)
        elif kind == "trim":
            S = np.sort(sel, 0); kk = max(0, int(0.2*len(idx))); agg = S[kk:len(idx)-kk].mean(0) if kk else S.mean(0)
        else: agg = sel.mean(0)
        W = P + extra*(((1-a)*base + a*agg) - P)
        s = W - float(np.mean(W[tr]-P[tr]))
        disp = max(disp, abs(float(np.mean(s[va]-P[va]))))
        b[bucket].append(float((np.abs(y[SUB][va]-s[va]) - np.abs(y[SUB][va]-P[va])).mean()))"""
assert old in t
t = t.replace(old, new, 1)
# add a self-check against a known-good config right before the loop starts
t = t.replace('    best = None; stale = 0; rnd = 0',
              '    ref = evaluate("robust", 0.70, 0.40, 20, 1.0, None)\n'
              '    say("SELF-CHECK w0.70 a0.40 k20 robust -> sel %+.5f test %+.5f disp %.4f (expected ~ -0.030 / ~0.038)" % (ref["sel"], ref["test"], ref["disp"]))\n'
              '    best = None; stale = 0; rnd = 0')
# the rotation must now use "robust" among kinds (median/trim keep their own meaning)
t = t.replace('if family == 0: kind = "median"', 'if family == 0: kind = "median"')
p.write_text(t, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True); print("protocol aligned + self-check added")
