"""Record Codex's first causal reading, rather than inventing an automatic proposer."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib
from controller import read,save
ROOT=Path(__file__).resolve().parent

def main():
    reviews=read(ROOT/'REVIEW_LEDGER.json',[]);reviewed=set(read(ROOT/'reviewed_jobs.json',[]))
    pairs=[('history_surface_dev0','empirical_orthogonal_hierarchical_surface',
            ['HIST_A0_AdditivePhysical_dev0','HIST_A1_OrthogonalOpen_dev0','HIST_A2_OrthogonalHierarchical_dev0'],
            'mechanism_depth','Surface interactions clearly move predictions and gating improves both targets against the open surface. Absolute W07 deficit and train/selection instability remain. Investigate pressure-coordinate redundancy and a true convex physical-target solver; do not repeat a seed or learning-rate sweep.'),
           ('attention_equilibrium_dev0','attention_equilibrium',
            ['MECH_A0_AttentionNoInference_dev0','MECH_A1_AttentionExactJointPC_dev0'],
            'diagnose','Exact inference is numerically active but overall performance is approximately the feedforward control on the first reused fold; Iron improves while Time worsens. Read trained coupling-cut and clamp diagnostics before attributing causality. No submission gain.'),
           ('pair_difference_dev0','paired_local_affine',
            ['MECH_B0_LocalAffinePointRisk_dev0','MECH_B1_LocalAffineTrueDifference_dev0'],
            'diagnose','Real fit-neighbor difference supervision slightly improves total control score on the first reused fold, while both remain substantially behind W07. Mechanism effect and backbone inadequacy must be separated; dev1 control is needed for the paired conclusion.')]
    for rid,family,keys,decision,reason in pairs:
        if any(x['review_id']==rid for x in reviews):continue
        if not all((ROOT/'results'/(k+'.json')).exists() for k in keys):continue
        rr=[read(ROOT/'results'/(k+'.json')) for k in keys]
        j=read(ROOT/'jobs'/(keys[-1]+'.json'))
        effect=rr[-1]['metrics']['score']-rr[0]['metrics']['score']
        r=dict(review_id=rid,created_at=datetime.now(timezone.utc).isoformat(),family=family,
            job_ids=keys,valid_evidence=True,evidence_scope='one reused local development fold, paired controls; preliminary',
            recipe_hash=j['recipe_hash'],source_hash=j['source_hash'],decision=decision,
            delta_vs_matched_parent=rr[-1]['score_delta_vs_same_local_parent'],delta_vs_mechanism_control=effect,
            seconds=sum(x['seconds'] for x in rr),causal_diagnosis=reason,
            metrics=[dict(job_id=x['job_id'],local=x['metrics'],train=x['train_metrics'],inner=x['selection_metrics'],epochs=x['selected_settings']['epochs']) for x in rr],
            no_official_scores_in_numeric_reward=True,proposer='Codex reading actual feedback',
            child_is_structural_not_automatic_param_rotation=True)
        save(ROOT/'reviews'/(rid+'.json'),r);reviews.append(r);reviewed.update(keys)
    save(ROOT/'REVIEW_LEDGER.json',reviews);save(ROOT/'reviewed_jobs.json',sorted(reviewed))
    print(json.dumps(dict(review_events=len(reviews),reviewed_jobs=len(reviewed)),ensure_ascii=False))
if __name__=='__main__':main()
