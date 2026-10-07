"""Read actual completed point evidence once; no optimization or new metrics."""
import json,hashlib,os,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    folder=ROOT/'representation_recovery_v1';state=read(folder/'STATE.json');rows=[]
    for name,row in state['jobs'].items():
        if not row.get('last_result'):continue
        path=Path(row['last_result']);r=read(path);out=path.parent
        assert sha(path)==row['last_RESULT_sha256']
        curves=read(out/'CURVES.json');events=read(out/'STAGES.json')
        assert sha(out/'CURVES.json')==r['curves_sha256'] and sha(out/'STAGES.json')==r['stage_events_sha256']
        assert len(events)==r['completed_steps'] and curves[-1]['step']==r['completed_steps']
        assert all(e['FIT_only'] and e['support_queries_disjoint'] for e in events)
        assert r['worker_query_truth_physically_absent'] and not r['query_labels_in_optimizer']
        recent=events[-min(32,len(events)):] if events else []
        def avg(key):return sum(e.get(key,0) for e in recent)/len(recent) if recent else None
        rows.append(dict(id=name,completed_steps=r['completed_steps'],best_steps=row['best_steps'],
            latest_metrics=row['latest_metrics'],best_metrics=row['best_metrics'],
            actual_strong_own_inner_control=row['strongest_registered_own_inner_control']['kind'],
            actual_strong_metrics=row['strongest_registered_own_inner_control']['metrics'],
            latest_FIT_metrics=r['latest_fit_metrics'],curves_sha256=r['curves_sha256'],events_sha256=r['stage_events_sha256'],
            mean_last32_bypass_gradient=avg('query_bypass_gradient_norm'),mean_last32_bypass_RMS=avg('query_bypass_RMS'),
            mean_last32_label_gradient=avg('label_gradient_norm'),mean_last32_FIT_MAE=avg('FIT_MAE'),
            complete_curves_and_event_role_flags_read=True))
    record=dict(at_UTC=datetime.fromtimestamp(time.time(),timezone.utc).isoformat(),root_partial_review=True,
        actual_completed_points=state['completed_segments'],actual_chains=len(rows),models_finished=False,points_include_zero=True,
        rows=rows,cold_minimum8192_not_completed=any(x['completed_steps']<8192 for x in rows),
        interpretation='Early own-inner gains are small or negative, and bypass arms have not beaten the strong parent. This is pre-grace evidence; it does not authorize declaring the mechanism failed or stopping an entire class. The actual controller retains best_source and continues the declared cold observation.',
        optimizer_calls=0,outer_truth_read=False,new_candidate_qualified=False)
    target=ROOT/'ROOT_INITIAL_RECOVERY_PROGRESS.json';temp=target.with_suffix('.partial');temp.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(temp,target)
    print(json.dumps(dict(chains=len(rows),actual_points=state['completed_segments'],completed_steps=[x['completed_steps'] for x in rows],pre_grace=record['cold_minimum8192_not_completed'])))
if __name__=='__main__':main()
