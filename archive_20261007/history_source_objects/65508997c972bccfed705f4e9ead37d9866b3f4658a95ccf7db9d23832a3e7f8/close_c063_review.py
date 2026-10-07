"""Close root's audit of the actual recovered same-FIT C063 control."""
import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    out=ROOT/'baseline_recovery/matched_control';adir=out/'independent_audit'
    receipt=read(adir/'AUDIT_COMPLETED.json');audit=read(adir/'AUDIT_REVIEW.json')
    supplement=read(adir/'SUPPLEMENTARY_AUDIT_COMPLETED.json')
    assert receipt['passed'] and audit['passed'] and supplement['passed']
    assert sha(adir/'AUDIT_REVIEW.json')==receipt['review_sha256']==supplement['primary_review_sha256']
    assert receipt['teacher_artifacts']==156 and receipt['head_artifacts']==6
    assert all(x['saved_inference_exact'] for x in audit['teacher_artifacts']+audit['heads'])
    assert all(x['original_checkpoint_tensors_exact'] and x['original_normalization_exact'] for x in supplement['head_records'])
    assert all(x['warm_seed']==260975 for x in supplement['head_records'])
    records=audit['dual_metric_records'];outer=[x for x in records if x['stage']=='outer']
    summaries=[]
    for h in audit['heads']:
        c=h['training_curves'];assert len(c)==h['curve_points'] and h['epochs']>0
        summaries.append(dict(job=h['job'],stage=h['stage'],fold=h['fold'],selected_epochs=h['epochs'],
            curves_sha256=h['curves_sha256'],model_sha256=h['model_sha256'],
            first_FIT_expert_MAE=c[0]['training_expert_physical_mae'],last_FIT_expert_MAE=c[-1]['training_expert_physical_mae'],
            FIT_to_selection=[dict(epoch=x['epoch'],FIT_expert_MAE=x['training_expert_physical_mae'],
                composition_selection_MAE=x.get('internal_selection_composition_time_mae')) for x in c],
            actual_coupling_parameter_norm=h['coupling_parameter_l2']))
    review=dict(at=datetime.now(timezone.utc).isoformat(),root_scientific_review_completed=True,
        actual_completed_jobs=162,teacher_jobs=156,inner_heads=3,blind_heads=3,
        audit_receipt_sha256=sha(adir/'AUDIT_COMPLETED.json'),supplement_sha256=sha(adir/'SUPPLEMENTARY_AUDIT_COMPLETED.json'),
        source_report_sha256=sha(out/'REPORT.json'),actual_dual_metrics=records,head_curve_summary=summaries,
        mean_outer_delta_vs_actual_W07=sum(x['delta_vs_W07'] for x in outer)/3,
        mean_outer_delta_vs_actual_T2=sum(x['delta_vs_T2'] for x in outer)/3,
        findings=[
            'The recovered actual historical C063 equation and same-FIT control are now available. The former absence of this reference was an engineering gap in the research comparison.',
            'The historical C063 head improves its actual W07 parent on all three reused local outer folds, with a small mean gain. It is an existing algorithm control, not a new submitted breakthrough.',
            'The actual optimized loss is single-expert physical MAE, while selection and deployment use the final W07 composition. FIT expert improvement does not imply composition improvement.',
            'The tiny gate used qparent=true query labels and therefore selected epoch zero. This limitation is now covered by independent inference audits of all six actual nonzero heads.',
            'Preparation materialized a metrics-only outer truth file before the head freeze. Teacher/head learning inputs exclude it; metric gate precedes its scoring use. A stronger first-read-after-freeze claim would be inaccurate.'
        ],complete_858_protocol_reproduced=False,official_package_byteexact=False,
        no_optimization_trajectories_rebuilt=True,learning_path_labels_isolated=True,
        development_folds_reused=True,historical_recipe_reused=True,
        outer_reward=False,original_confirmation_used=False,official_score_gain_claimed=False,
        new_candidate_promoted=False,duplicate_training_trials=0,
        next_action='Inspect feasibility of a distinct lawful final-composition risk at this recovered origin; no hidden truth, seed sweep, outer epoch or mix selection.')
    write(out/'ROOT_CURVE_INTERPRETATION.json',review)
    write(out/'reviewed_jobs.json',dict(root_scientific_review_completed=True,independent_audit_completed=True,
        actual_jobs=162,root_review_sha256=sha(out/'ROOT_CURVE_INTERPRETATION.json'),
        historical_control_not_new_candidate=True,candidate_promoted=False))
    old=ROOT/'orchestration/deep_run'
    progress=read(ROOT/'ROOT_DEEP_PROGRESS_REVIEW.json');assert progress['completed_segments']==180
    write(old/'reviewed_jobs.json',dict(root_scientific_review_completed=True,actual_jobs=18,actual_continuation_segments=180,
        root_review_sha256=sha(ROOT/'ROOT_DEEP_PROGRESS_REVIEW.json'),
        terminal_audit_sha256=sha(ROOT/'orchestration_v2/DEEP_TERMINAL_AUDIT.json'),
        all_full_curves_read=True,all_optimization_trajectories_rebuilt=False,
        normal_finite_completion=True,parent_error_band_plateau_scope_error=True,
        replacement_run=str(ROOT/'orchestration/deep_v2_run'),candidate_promoted=False))
    print(json.dumps(dict(C063_control_root_closed=True,actual_jobs=162,
        mean_delta_W07=review['mean_outer_delta_vs_actual_W07'],mean_delta_T2=review['mean_outer_delta_vs_actual_T2'],
        old_deep_review_closed=True,new_candidate=False),ensure_ascii=False))
if __name__=='__main__':main()
