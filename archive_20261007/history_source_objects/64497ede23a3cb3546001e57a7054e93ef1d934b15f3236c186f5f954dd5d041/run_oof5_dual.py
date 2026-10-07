import argparse, importlib.util, json, hashlib, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OLD = Path(r'D:\AI+钢铁1\repro_repo\_stage\structural_dream_20260927_r20_mechanisms')
V20 = OLD.parent / 'v20y_final_20260926'
R17 = OLD.parent / 'structural_dream_20260927_r17_roots'
DATA = Path(r'D:\AI+钢铁4\research\dual_oof5_v1\remote_package')

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

oof = load('oof5_source', OLD / 'oof5.py')
tree_mod = load('tree_source', R17 / 'neural.py')
sys.path.insert(0, str(V20))
from v20y_model import V20Y

def frame(x, names, y=None):
    import pandas as pd
    f = pd.DataFrame(x, columns=names)
    f.insert(0, 'sample_id', [f'adapter_row_{i}' for i in range(len(x))])
    if y is not None:
        f['tap_iron'] = y[:, 0]; f['tap_time_len'] = y[:, 1]
    return f

def baseline_fit(x, y, names):
    m = V20Y().fit(frame(x, names, y))
    return lambda xe: np.asarray(m.predict(frame(xe, names)), float)

def tree_fit(x, y, xe, seed, names):
    return tree_mod.fit_predict(dict(family='soft_tree', shared=False), x, y, xe,
                                seed=seed, feature_names=names)

def wmape(pred, truth):
    return np.mean(np.abs(pred-truth), axis=0) / np.mean(np.abs(truth), axis=0)

def weight(y, base, cand):
    return oof.weight(y, base, cand)

def run_fold(dev):
    z = np.load(DATA/'dataset.npz', allow_pickle=True)
    X, y, names = z['X'].astype(float), z['y'].astype(float), [str(a) for a in z['names']]
    parent = np.load(DATA/'parents_w07'/f'dev{dev}'/'predictions.npz', allow_pickle=True)
    tr, va = parent['train_idx'], parent['valid_idx']
    xt, yt, xv, yv = X[tr], y[tr], X[va], y[va]
    seed = 260927
    with threadpool_limits(limits=1):
        oof_base = np.empty_like(yt); oof_tree = np.empty_like(yt)
        parts=[]
        for k,(itr, iva) in enumerate(KFold(5, shuffle=True, random_state=seed).split(xt)):
            bf = baseline_fit(xt[itr], yt[itr], names); oof_base[iva] = bf(xt[iva])
            pp=[]
            for s in (seed, seed+1):
                q,m = tree_fit(xt[itr], yt[itr], xt[iva], s, names); pp.append(q)
            oof_tree[iva] = np.mean(pp, axis=0)
            parts.append({'fold':k, 'train_rows':len(itr), 'valid_rows':len(iva)})
        alpha = np.array([weight(yt[:,j], oof_base[:,j], oof_tree[:,j]) for j in range(2)])
        bf = baseline_fit(xt, yt, names); base = bf(xv); base_train = bf(xt)
        trees=[]; tree_train=[]
        for s in (seed, seed+1):
            q,m = tree_fit(xt, yt, xv, s, names); trees.append(q); tree_train.append(m['train_predictions'])
        tree = np.mean(trees, axis=0); tree_t = np.mean(tree_train, axis=0)
        pred = base.copy(); pred_train = base_train.copy()
        pred = (1-alpha[None,:])*base + alpha[None,:]*tree
        pred_train = (1-alpha[None,:])*base_train + alpha[None,:]*tree_t
    parent_pred = parent['valid_pred']
    out = {
      'dev':dev, 'seed':seed, 'train_rows':len(tr), 'valid_rows':len(va),
      'alpha':alpha.tolist(), 'wmape_parent':wmape(parent_pred,yv).tolist(),
      'wmape_base':wmape(base,yv).tolist(), 'wmape_tree':wmape(tree,yv).tolist(),
      'wmape_candidate':wmape(pred,yv).tolist(),
      'gain_vs_parent':(wmape(parent_pred,yv)-wmape(pred,yv)).tolist(),
      'gain_base_vs_parent':(wmape(parent_pred,yv)-wmape(base,yv)).tolist(),
      'train_wmape_candidate':wmape(pred_train,yt).tolist(),
      'train_wmape_base':wmape(base_train,yt).tolist(),
      'selection_oof_wmape_base':wmape(oof_base,yt).tolist(),
      'selection_oof_wmape_tree':wmape(oof_tree,yt).tolist(),
      'selection_oof_wmape_candidate':wmape((1-alpha[None,:])*oof_base+alpha[None,:]*oof_tree,yt).tolist(),
      'parts':parts,
    }
    np.savez_compressed(ROOT/f'dev{dev}_predictions.npz', valid_idx=va, pred=pred, parent=parent_pred,
                        truth=yv, base=base, tree=tree, alpha=alpha)
    (ROOT/f'dev{dev}_RESULT.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    print(json.dumps(out,indent=2))
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--dev',type=int,required=True); args=ap.parse_args(); run_fold(args.dev)


