"""Recover a missing optimizer convention using only labels and training logs.

There is no prediction-reference input in this search. Candidates are retained
by the three recorded objective values and termination diagnostics.
"""
import runtime
from runtime import X, Y, load_base
from whitened_cubic import WhitenedCubicPursuit
from joblib import Parallel, delayed
from pathlib import Path
import argparse
import csv
import json
import joblib
import numpy as np
import time

LOSSES = np.array([-.00687112949424888, -.0056010756433956315, -.005601248242939457])
_context = None


def trial(seed, layout, gtol=1e-5, normalize_starts=False):
    global _context
    if _context is None:
        base = load_base()
        _context = base, np.log(Y[:, 1]/base.predict(X)[:, 1])
    base, target = _context
    config = dict(seed=seed, layout=layout, projection_alpha=.01, penalize_intercept=True,
                  direction_alpha=1000., ftol=1e-9, gtol=gtol, maxiter=25, normalize_starts=normalize_starts)
    first = WhitenedCubicPursuit(**config).fit(X, target, base.base.time, base.base.iron, stages=1)
    diagnostic = first.diagnostics[0]
    row = dict(configuration=config, first=diagnostic,
               first_error=diagnostic['training_direction_objective']-LOSSES[0])
    if diagnostic['iterations'] != 17 or abs(row['first_error']) > 3e-10:
        return row, None
    full = WhitenedCubicPursuit(**config).fit(X, target, base.base.time, base.base.iron)
    errors = np.array([d['training_direction_objective'] for d in full.diagnostics])-LOSSES
    row.update(diagnostics=full.diagnostics, log_errors=errors.tolist(),
               max_log_error=float(np.abs(errors).max()),
               iteration_match=[d['iterations'] for d in full.diagnostics]==[17,25,23],
               status_match=[d['success'] for d in full.diagnostics]==[True,False,True])
    return row, full


def fast_trial(seed, layout, gtol=1e-5, normalize_starts=False):
    from fast_trace_screen import first_stage
    diagnostic = first_stage(seed, layout, gtol, normalize_starts)
    error = diagnostic['training_direction_objective']-LOSSES[0]
    if not 15 <= diagnostic['iterations'] <= 20 or abs(error) > 3e-9:
        return dict(configuration=dict(seed=seed,layout=layout,gtol=gtol,normalize_starts=normalize_starts), first=diagnostic,
                    first_error=error, screening_only=True), None
    # Recompute qualifying starts with the original matrix-Jacobian arithmetic.
    return trial(seed, layout, gtol, normalize_starts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stop', type=int, default=8192)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fast-screen', action='store_true')
    parser.add_argument('--gtol', type=float, default=1e-5)
    parser.add_argument('--normalized-starts', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    from search_default_stopping import trial as direct_worker, fast_trial
    worker = fast_trial if args.fast_screen else direct_worker
    tasks = [(s,l) for s in range(args.start,args.stop)
             for l in ['native_response_time_iron','native_response_iron_time']]
    started = time.time(); retained=[]; best=None
    stream = Parallel(n_jobs=8, return_as='generator_unordered', batch_size=16, max_nbytes=None)(
        delayed(worker)(seed,layout,args.gtol,args.normalized_starts) for seed,layout in tasks)
    with (args.output/'training_trace_trials.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.writer(handle)
        writer.writerow(['seed','layout','first_objective','first_error','first_iterations','first_success'])
        for index,(row,model) in enumerate(stream,1):
            c=row['configuration']; d=row['first']
            writer.writerow([c['seed'],c['layout'],d['training_direction_objective'],row['first_error'],d['iterations'],d['success']])
            if model is not None:
                name=f"seed_{c['seed']}_{c['layout']}"
                destination=args.output/name; destination.mkdir()
                joblib.dump(model,destination/'cubic.joblib',compress=3)
                (destination/'training.json').write_text(json.dumps(row,indent=2),'utf-8')
                retained.append(dict(row,directory=str(destination)))
                if best is None or row['max_log_error']<best['max_log_error']:
                    best=row
                    print('BEST_LOG_MATCH',json.dumps(row),flush=True)
            if index%1024==0:
                handle.flush()
                print('PROGRESS',index,'/',len(tasks),'retained',len(retained),'seconds',round(time.time()-started,1),flush=True)
    retained.sort(key=lambda row:row['max_log_error'])
    report=dict(total=len(tasks),retained=retained,seconds=time.time()-started,selection='Historical training diagnostics only')
    (args.output/'completed.json').write_text(json.dumps(report,indent=2),'utf-8')
    print('COMPLETE',len(tasks),'retained',len(retained),flush=True)
