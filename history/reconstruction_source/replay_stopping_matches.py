"""Retain historical stopping matches separately from scalar-loss ranking."""
import runtime
from rng_state_recovery import training_only
from replay_rng_state import fit_one
from pathlib import Path
from joblib import Parallel,delayed
import argparse,json,joblib,time


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('searches',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();training_only();args.output.mkdir()
    rows=[]
    for search in args.searches:
        trials=json.loads((search/'complete_replay/training_trials.json').read_text('utf-8'))
        rows.extend(dict(row,source=str(search)) for row in trials if 'log_errors' in row)
    exact=[row for row in rows if row['iteration_match'] and row['status_match']]
    capped=[row for row in rows if row['diagnostics'][1]['iterations']==25 and not row['diagnostics'][1]['success']]
    selected=[];seen=set()
    for pool in [exact,capped]:
        count=0
        for row in sorted(pool,key=lambda r:r['max_log_error']):
            key=tuple(row['log_errors'])
            if key in seen:continue
            seen.add(key);selected.append(row);count+=1
            if count==12:break
    started=time.time();saved=[]
    for index,(record,(row,model)) in enumerate(zip(selected,Parallel(n_jobs=4,batch_size=1)(
            delayed(fit_one)(record['configuration']) for record in selected))):
        assert model is not None
        directory=args.output/f'candidate_{index:02d}';directory.mkdir()
        joblib.dump(model,directory/'cubic.joblib',compress=3)
        row['source']=record['source']
        (directory/'training.json').write_text(json.dumps(row,indent=2),'utf-8')
        saved.append(dict(row,directory=str(directory)))
    report=dict(total=len(rows),all_steps_and_status_matches=len(exact),second_stage_capped_matches=len(capped),
                unique_refits=len(saved),seconds=time.time()-started,retained=saved,
                selection='Only recorded optimizer objectives, iterations and success status; no reference CSV')
    (args.output/'completed.json').write_text(json.dumps(report,indent=2),'utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='retained'}),flush=True)
