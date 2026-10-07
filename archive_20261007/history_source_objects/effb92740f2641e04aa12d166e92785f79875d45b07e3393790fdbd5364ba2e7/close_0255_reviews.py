"""Root's review of completed cross-head and first frozen deep refits.

Reads actual evidence and saved inference; performs no optimizer updates.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import hashlib,json,pickle,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    now=datetime.now(timezone.utc).isoformat()
    cross=ROOT/'history_crossfit_repair'
    report=read(cross/'REPORT.json');audit=read(cross/'AUDIT_COMPLETED.json')
    assert audit['passed'] and audit['artifact_count']==12 and audit['actual_full64_rebuild_count']==3
    assert report['independent_metric_process'] and report['no_outer_refeedback_to_training']
    curves=[]
    for item in audit['artifacts']:
        out=Path(item['actual_path']);r=read(out/'RESULT.json')
        for name,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
            assert sha(out/name)==r[key],(r['id'],name)
        c=read(out/'CURVES.json')
        if r['stage']=='inner':
            best=max(c,key=lambda x:x['selection']['score'])
            moved=[x.get('representation_change_rms',0.) for x in c[1:]]
            risk_violations=sum(x.get('cross_fixed_head_loss_after',0.)>x.get('cross_fixed_head_loss_before',0.)+1e-12 for x in c if 'cross_fixed_head_loss_before' in x)
            assert risk_violations==0
            curves.append(dict(id=r['id'],actual_source_group=item['source_group'],RESULT_sha256=sha(out/'RESULT.json'),
                CURVES_sha256=sha(out/'CURVES.json'),points=len(c),selected_step=r['steps'],best_step=best['step'],
                first=c[0],best=best,last=c[-1],
                representation_change_min=min(moved),representation_change_max=max(moved),
                cross_fixed_head_risk_violations=risk_violations,
                selection_trajectory=[dict(step=x['step'],FIT=x['training']['score'],inner=x['selection']['score']) for x in c]))
    interpretation=dict(at=now,root_scientific_review_completed=True,actual_unique_jobs=12,
        all_source_hashes_saved_inference_and_metrics_audited=True,full_inner_64_trajectory_rebuilds=3,
        all_trajectories_rebuilt=False,report_sha256=sha(cross/'REPORT.json'),audit_sha256=sha(cross/'AUDIT_COMPLETED.json'),
        actual_inner_curves=curves,matched_outer_aggregates=report['aggregates'],
        actual_cross_minus_legacy=report['matched_representation_comparisons'],
        findings=[
            'The original stationarity error and later duplicate metadata keys were implementation/protocol failures, not evidence of model ineffectiveness.',
            'The repaired three complementary-head models complete 64 layers, change the function and satisfy their fixed-head risk check; all remain below the actual strong matched parent.',
            'Dev0/dev1 prefer early 12/6 layers while later FIT improves and inner degrades. The current recipe has no evidence supporting a mechanical 128-layer extension.',
            'Dev2 has a small advantage over the actual old RFR, yet still trails the strong parent by nearly three local points.',
            'Complementary heads exclude their evaluated rows, while the shared representation repeatedly sees both FIT roles. This is not end-to-end honesty.'
        ],candidate_promoted=False,new_competition_export=False,
        decision='Close this valid negative recipe; focus on the already selected deep continuation and inspect its actual training/deployment risk interface before a new mechanism.',
        development_folds_reused=True,outer_controller_reward=False,official_score_used_for_fit=False,
        original_confirmation_used=False,complete_old_trials_repeated=0)
    write(cross/'ROOT_CURVE_INTERPRETATION.json',interpretation)
    reviewed=read(cross/'reviewed_jobs.json');reviewed.update(root_scientific_review_completed=True,
        root_review_sha256=sha(cross/'ROOT_CURVE_INTERPRETATION.json'),candidate_promoted=False)
    write(cross/'reviewed_jobs.json',reviewed)

    blind=ROOT/'deep_transformer/blind_first180';gate=read(blind/'PRE_METRIC_GATE.json')
    outer=read(blind/'OUTER_REVIEW.json');jobs=read(blind/'PREPARED_OUTER_JOBS.json')['jobs']
    assert gate['passed'] and outer['outer_feedback_to_controller'] is False
    sys.path.insert(0,str(ROOT/'deep_transformer/snapshot'))
    import torch
    torch.set_num_threads(1)
    verified=[]
    for job in jobs:
        out=Path(job['out']);r=read(out/'RESULT.json');d=dict(np.load(job['data'],allow_pickle=False))
        assert sha(job['data'])==r['data_sha256']
        assert not any(k in d for k in ('query_y','selection_y','outer_y'))
        for name,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:
            assert sha(out/name)==r[key]
        for name,h in r['sources'].items():assert sha(Path(job['snapshot'])/name)==h
        model=pickle.loads((out/'model.pkl').read_bytes());saved=dict(np.load(out/'prediction.npz',allow_pickle=False))
        pred=model.predict(d['query_x'])
        assert np.array_equal(pred,saved['prediction'])
        assert np.array_equal(d['query_ids'],saved['query_ids'])
        c=read(out/'CURVES.json');assert c[-1]['step']==r['selected_steps']==job['target_steps']
        verified.append(dict(id=r['id'],RESULT_sha256=sha(out/'RESULT.json'),saved_inference_exact=True,
            query_targets_absent=True,steps=r['steps'],FIT_curve=c,source_hashes=r['sources']))
    mean=sum(x['delta_vs_actual_strong'] for x in outer['rows'])/3
    review=dict(at=now,root_scientific_review_completed=True,actual_blind_jobs=3,
        own_inner_graph_and_checkpoint_frozen_before_outer_truth=True,
        gate_sha256=sha(blind/'PRE_METRIC_GATE.json'),outer_review_sha256=sha(blind/'OUTER_REVIEW.json'),
        root_saved_inference_forward_exact=verified,actual_dual_metric_rows=outer['rows'],
        mean_delta_vs_historical_own_inner_strong=mean,
        findings=[
            'All three frozen winners trail their matched strong parent on reused outer development folds.',
            'FIT auxiliary energy collapses while the Time prediction risk provides no stable strong-parent benefit. This motivates a diagnostic, not a proven explanation.',
            'These outer results were obtained after the V2 four-direction selection and are never ingested by its allocation policy.'
        ],candidate_promoted=False,new_ZIP=False,
        all_training_trajectories_rebuilt=False,development_folds_reused=True,
        original_confirmation_used=False,official_gain_claimed=False,outer_reward=False)
    write(blind/'ROOT_CURVE_INTERPRETATION.json',review)
    write(blind/'reviewed_jobs.json',dict(root_scientific_review_completed=True,actual_jobs=3,
        source_results=[dict(id=x['id'],RESULT_sha256=x['RESULT_sha256']) for x in verified],
        root_review_sha256=sha(blind/'ROOT_CURVE_INTERPRETATION.json'),candidate_promoted=False))
    print(json.dumps(dict(crossfit_review_closed=True,crossfit_means=report['aggregates'],
        deep_blind_review_closed=True,deep_blind_mean_vs_strong=mean,new_ZIP=False),ensure_ascii=False))
if __name__=='__main__':main()
