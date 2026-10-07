"""Own-inner progress diagnosis; never reads outer truth or changes training."""
import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
RUN=ROOT/'orchestration/deep_run'
OLD=ROOT.parent/'bold_search_20261002/column_origin_v32/results'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    state=read(RUN/'STATE.json');controls={};rows=[]
    for fold in ('dev0','dev1','dev2'):
        refs=[]
        for cfg in ('T_actual_T2','T_magnitude_time','T_magnitude_dual'):
            p=OLD/('inner_'+cfg+'_'+fold)/'RESULT.json';r=read(p)
            refs.append(dict(config=cfg,score=r['metrics']['score'],source_result=str(p),source_result_sha256=sha(p)))
        controls[fold]=max(refs,key=lambda r:r['score'])
    for name,v in state['jobs'].items():
        if not v['curves']:continue
        result=Path(v['last_result']);r=read(result)
        assert r['sources']==v['base_job']['sources'] and r['data_sha256']==v['base_job']['data_sha256']
        assert r['completed_steps']==v['completed_steps']
        for filename,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:assert sha(result.parent/filename)==r[key]
        full=v['curves'];best=max(full,key=lambda c:c['selection']['score']);last=full[-1];fold=v['base_job']['fold']
        rows.append(dict(job=name,status=v['status'],completed_steps=v['completed_steps'],origin=v['base_job']['config']['origin'],
            best_completed_step=best['step'],best_inner=best['selection']['score'],last_inner=last['selection']['score'],last_FIT=last['training']['score'],
            delta_best_vs_actual_same_fold_strong=best['selection']['score']-controls[fold]['score'],
            checkpoints_read=len(full),last_result=str(result),last_result_sha256=sha(result),
            all_recorded_artifact_hashes=True,independent_full_trajectory_rebuild=False,
            worker_save_load_assertion=r.get('save_load_exact'),outer_metric_opened=False))
    report=dict(at=datetime.now(timezone.utc).isoformat(),completed_segments=state['completed_segments'],rows=rows,actual_controls=controls,
        interpretation=['The long-running direct row-only branches continue to make own-inner gains after 8192; a 320-step score was insufficient to diagnose their plateau.',
            'Induced-column/PC direct branches now have FIT scores around 98 while earlier inner peaks remain around 95; the additional budget reveals a substantial gap.',
            'Time residual best checkpoints have small mixed fold signals; this is no proof of matched outer or official improvement.'],
        training_continues_under_frozen_actual_feedback_controller=True,no_outer_reward=True,original_confirmation_used=False,
        official_gain_claimed=False,complete_submission_ready=False,development_folds_reused=True,
        noise_scope='Conditional parent-relative row-loss dispersion, not checkpoint-improvement or independent training noise calibration')
    write(ROOT/'ROOT_DEEP_PROGRESS_REVIEW.json',report)
    print(json.dumps(dict(rows=len(rows),segments=state['completed_segments'],ready_submission=False,
        best_inner_deltas={r['job']:r['delta_best_vs_actual_same_fold_strong'] for r in rows}),ensure_ascii=False))
if __name__=='__main__':main()
