"""Small, offline, independently tested utilities. Timestamps use a shared local axis."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np

TARGETS = ['tap_iron', 'tap_time_len']
OUTPUT_COLS = ['sample_id', 'pred_tap_iron', 'pred_tap_time_len']

def read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def seconds(values) -> np.ndarray:
    return np.asarray(values, dtype='datetime64[s]').astype(np.int64).astype(float)

def numeric(rows, columns) -> np.ndarray:
    return np.asarray([[float(r[c]) if r[c].strip() else np.nan for c in columns] for r in rows], dtype=float)

def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.shape != p.shape or y.ndim != 2 or y.shape[1] != 2 or not len(y):
        raise ValueError('Expected nonempty matching (n,2) arrays')
    if not np.isfinite(y).all() or not np.isfinite(p).all() or (y.sum(0) <= 0).any():
        raise ValueError('Nonfinite values or nonpositive target denominators')
    error = np.abs(y-p); w = error.sum(0)/y.sum(0)
    return dict(score=float(max(0., 100*(1-w.mean()))), wmape_iron=float(w[0]),
                wmape_time=float(w[1]), mae_iron=float(error[:,0].mean()), mae_time=float(error[:,1].mean()))

def asof_indices(times: np.ndarray, query: np.ndarray) -> np.ndarray:
    times, query = np.asarray(times), np.asarray(query)
    if np.any(np.diff(times)<0): raise ValueError('Source timestamps must be sorted')
    return np.searchsorted(times, query, side='right')-1

def permitted_history(start, end, cutoff):
    return (np.asarray(start)<cutoff) & (np.asarray(end)<=cutoff)

def opening_features(query, spout, times, spouts, taps):
    """Only already-started taps; deliberately never uses the next start or end time."""
    order=np.argsort(times,kind='stable'); times=np.asarray(times)[order]
    spouts=np.asarray(spouts)[order]; taps=np.asarray(taps)[order]
    names=['gap_prev_min','gap_same_spout_min','same_as_prev_spout']
    names += [f'gap_lag{k}_min' for k in [1,2,3,4,6]]
    for k in [3,6,12,24]: names += [f'gap_mean{k}',f'gap_std{k}',f'gap_median{k}']
    names += [f'opening_count_{h}h' for h in [6,12,24,48,168]]
    out=[]
    for q,s in zip(query,spout):
        end=np.searchsorted(times,q,side='left'); t=times[:end]
        same=t[spouts[:end]==s]
        vals=[(q-t[-1])/60 if len(t) else np.nan,
              (q-same[-1])/60 if len(same) else np.nan,
              float(spouts[end-1]==s) if end else np.nan]
        gaps=np.diff(np.r_[t,q])/60
        vals += [gaps[-k] if len(gaps)>=k else np.nan for k in [1,2,3,4,6]]
        for k in [3,6,12,24]:
            g=gaps[-k:]; vals += [float(g.mean()),float(g.std()),float(np.median(g))] if len(g) else [np.nan]*3
        vals += [float(end-np.searchsorted(t,q-h*3600,side='left')) for h in [6,12,24,48,168]]
        out.append(vals)
    return np.asarray(out,dtype=float).reshape(len(query),len(names)), names

def write_submission(path, ids, pred):
    ids=list(ids); pred=np.asarray(pred,float)
    if len(set(ids))!=len(ids) or any(not x for x in ids): raise ValueError('Duplicate/blank ID')
    if pred.shape!=(len(ids),2) or not np.isfinite(pred).all() or np.any(pred<=0):
        raise ValueError('Predictions must be finite positive values with shape (n,2)')
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n'); w.writerow(OUTPUT_COLS)
        for sid,p in zip(ids,pred): w.writerow([sid,f'{p[0]:.6f}',f'{p[1]:.6f}'])
