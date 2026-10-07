"""Record root's completed scientific review; no model training or selection."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent/'history_mechanism'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    audit=read(ROOT/'AUDIT_COMPLETED.json');outer=read(ROOT/'OUTER_REVIEW.json');reviewed=read(ROOT/'reviewed_jobs.json')
    assert audit['passed'] and audit['artifact_count']==18 and audit['full64_rebuild_count']==3
    assert outer['independent_metric_process'] and outer['outer_targets_never_worker_inputs'] and outer['no_outer_refeedback_to_training']
    grouped={}
    for r in outer['rows']:grouped.setdefault(r['config']['id'],[]).append(r)
    means={k:sum(r['delta_vs_actual_strong'] for r in rows)/len(rows) for k,rows in grouped.items()}
    assert all(v<0 for v in means.values())
    report=dict(at=datetime.now(timezone.utc).isoformat(),root_scientific_review_completed=True,
        actual_jobs=18,actual_inner=9,actual_blind_outer=9,training_failures=0,
        audit_receipt_sha256=sha(ROOT/'AUDIT_COMPLETED.json'),outer_review_sha256=sha(ROOT/'OUTER_REVIEW.json'),
        full_trajectory_rebuilds=3,all_trajectories_rebuilt=False,
        audit_representatives_chosen_after_aggregate=True,blind_scientific_preregistration=False,
        means_vs_same_fold_actual_strong=means,
        root_reads='All nine actual inner metrics/curves, all nine frozen outer dual metrics, audit evidence and matched control identities.',
        findings=['The learned representation improves its fixed representation control but remains far below lawful T2/forest parents.',
                  'FIT increases to 96.26-97.01 while own-inner remains 92.95-93.60; real parameter and representation changes rule out an inactive implementation.',
                  'The failure does not establish that all representation boosting methods are ineffective.'],
        decision='Do not promote or export this negative recipe. Change label-role supervision using complementary FIT heads, keeping initialization/capacity/budget controlled.',
        next_mechanism_directory=str(ROOT.parent/'history_crossfit'),next_mechanism_training_started=False,
        no_seed_or_ridge_sweep=True,outer_not_controller_reward=True,development_folds_reused=True,
        original_confirmation_used=False,official_gain_claimed=False)
    write(ROOT/'ROOT_CURVE_INTERPRETATION.json',report)
    reviewed.update(root_scientific_review_completed=True,independent_audit_completed=True,
        root_review_sha256=sha(ROOT/'ROOT_CURVE_INTERPRETATION.json'),candidate_promoted=False)
    write(ROOT/'reviewed_jobs.json',reviewed)
    print(json.dumps(dict(reviewed=True,jobs=18,means=means,new_submission=False),ensure_ascii=False))
if __name__=='__main__':main()
