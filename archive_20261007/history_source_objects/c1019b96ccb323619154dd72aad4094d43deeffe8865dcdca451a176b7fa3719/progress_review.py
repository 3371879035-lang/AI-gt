"""One-shot read-only progress and selection audit; no waiting or training."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,hashlib,pickle,sys
from pathlib import Path
import numpy as np
from provenance import read,sha,write,require,session_gate,worker_point,externally_selected,RECOVERY,CORE

def run(forward=False):
    s=session_gate();state=read(RECOVERY/'STATE.json');rows=[];checked={};curve_summaries=[]
    for sid,row in state['jobs'].items():
        points=[]
        for event in state['events']:
            if event.get('job')!=sid or event.get('event')!='actual_own_inner_feedback':continue
            # Controller event formats remain owned by their frozen source.
            if event.get('source_result'):points.append(Path(event['source_result']))
        # Immutable completed result directories are scanned once, not waited on.
        config=row['base_job']['config'];fold=row['base_job']['fold']
        points.extend(sorted((RECOVERY/'results').glob(sid+'__to*/RESULT.json')))
        # Only externally ingested complete points; an unscored finished child is pending.
        pending=[]
        for p in dict.fromkeys(points):
            if not (p.parent/'INNER_METRIC.json').is_file():pending.append(str(p));continue
            k=str(p.resolve())
            if k not in checked:checked[k]=worker_point(p,s)
        chain=sorted([p for p in checked.values() if p['result']['fold']==fold and p['result']['config']==config],key=lambda p:p['result']['completed_steps'])
        require(chain,'At least one completed ingested point exists')
        latest=worker_point(row['last_result'],s,row['last_RESULT_sha256']);best=externally_selected(row,s)
        prefix_checks=0
        for a,b in zip(chain,chain[1:]):
            ae=read(Path(a['result_path']).parent/'STAGES.json');be=read(Path(b['result_path']).parent/'STAGES.json')
            ac=read(Path(a['result_path']).parent/'CURVES.json');bc=read(Path(b['result_path']).parent/'CURVES.json')
            require(be[:len(ae)]==ae and bc[:len(ac)]==ac,'Retained actual event/curve prefix')
            prefix_checks+=1
        summary=[dict(step=p['result']['completed_steps'],FIT=p['result']['latest_fit_metrics'],own_inner=p['metric']['metrics'],
                      RESULT_sha256=p['result_sha256'],external_metric_sha256=p['metric_sha256']) for p in chain]
        curve_summaries.append(dict(chain=sid,checkpoints=summary))
        if forward:
            sys.path.insert(0,s['snapshot']);import recovery_model
            p=Path(best['result_path']);m=pickle.loads((p.parent/'model.pkl').read_bytes());cp=pickle.loads((p.parent/'checkpoint.pkl').read_bytes())
            from column_runtime import state_hash
            before=(sha(p.parent/'model.pkl'),sha(p.parent/'checkpoint.pkl'))
            require(state_hash(m.net.state_dict())==cp['latest_parameter_sha256']==best['result']['latest_parameter_sha256'],'External best model is actual latest at its source rung')
            with np.load(row['base_job']['data'],allow_pickle=False) as d,np.load(p.parent/'prediction.npz',allow_pickle=False) as pred:
                require(np.array_equal(m.predict(d['query_x']),pred['prediction']),'External selected source inference exact')
            require(before==(sha(p.parent/'model.pkl'),sha(p.parent/'checkpoint.pkl')),'Read-only forward cannot mutate saved artifacts')
        rows.append(dict(chain=sid,status_at_one_shot=row['status'],observed_steps=row['completed_steps'],best_steps=row['best_steps'],
            best_source=best['result_path'],best_source_sha256=best['result_sha256'],best_model_entry='recovery_model.py',
            latest_metric=latest['metric']['metrics'],best_metric=best['metric']['metrics'],
            best_actual_controls=best['metric']['matched_actual_controls'],actual_prefix_checks=prefix_checks,
            eligible_observation_for_recipe=row['completed_steps']>=8192,nonzero_actual_best=row['best_steps']>0,
            completed_unscored_points=pending,saved_selected_forward_exact=forward))
    record=dict(status='READ_ONLY_PROGRESS_PARTIAL' if not (RECOVERY/'COMPLETED.json').exists() else 'READ_ONLY_PROGRESS_FINITE_COMPLETED',
        source_hashes=s['sources'],SESSION_sha256=sha(RECOVERY/'SESSION.json'),STATE_snapshot_taken_once=True,
        chains=rows,completed_ingested_points=len(checked),actual_new_causal_factors=2,actual_new_factorial_configs=3,actual_new_chains=9,
        actual_checkpoint_curves=curve_summaries,optimizer_updates=0,outer_truth_opened=False,
        actual_saved_best_forward_checked=forward,source_mutated=False,training_launched=False,model_export_ready=False,
        claim_limit='Conditional reused own-inner evidence; no independent confirmation, official score, convergence or noise-floor claim.')
    write(Path(__file__).parent/'RECOVERY_PROGRESS_READ_ONLY_REVIEW.json',record)
    print({k:record[k] for k in ('status','completed_ingested_points','optimizer_updates','outer_truth_opened','model_export_ready')})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--forward',action='store_true');run(p.parse_args().forward)
