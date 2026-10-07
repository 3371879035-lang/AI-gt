"""Close only an immutable audited checkpoint cut; never alter training state."""
from pathlib import Path
import hashlib,json,sys
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'snapshot'))
from resource_gate import read,save

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=ROOT/'readonly_review/CHECKPOINT_AUDIT_20261002T222219470909Z.json'
    ip=ROOT/'readonly_review/CHECKPOINT_AUDIT_INDEX_20261002T222219470909Z.json'
    audit=read(ap);index=read(ip)
    assert audit['passed'] and sha(ap)==index['source_audit_sha256']
    assert audit['completed_points']==index['completed_points']==len(index['RESULT_index'])==143
    assert sha(audit['state_cutoff_path'])==audit['state_cutoff_sha256']
    points={};reviewed=[]
    for row in index['RESULT_index']:
        rp=Path(row['RESULT_path']);mp=Path(row['INNER_METRIC_path']);out=rp.parent
        assert sha(rp)==row['RESULT_sha256'] and sha(mp)==row['INNER_METRIC_sha256']
        r=read(rp);m=read(mp);cs=read(out/'CURVES.json');c=cs[-1]
        assert c['step']==r['completed_steps']==row['completed_steps']
        assert sha(out/'CURVES.json')==r['curves_sha256']
        key=(r['fold'],r['config']['origin'],r['config']['risk']);strong=m['strongest_registered_own_inner_control']
        v=dict(step=c['step'],FIT_score=c['training']['score'],inner_score=m['metrics']['score'],strong_score=strong['metrics']['score'],
            delta_strong=m['metrics']['score']-strong['metrics']['score'],effective_support=c['inference_effective_support'],
            key_SD=c['wholeFIT_key_SD'],FIT_episode_MAE=c['FIT_episode_MAE'],FIT_episode_RNC=c['FIT_episode_RNC'],floor_fraction=c['floor_fraction'],
            actual_parameter_sha256=c['actual_parameter_sha256'],RESULT_sha256=row['RESULT_sha256'],INNER_METRIC_sha256=row['INNER_METRIC_sha256'])
        points.setdefault(key,[]).append(v);reviewed.append(row)
    trajectories={};matched=[]
    for key,items in sorted(points.items()):
        items.sort(key=lambda x:x['step']);trajectories['|'.join(key)]=items
        print('|'.join(key),json.dumps([[v['step'],round(v['FIT_score'],6),round(v['inner_score'],6),round(v['effective_support'],2)] for v in items]))
    for fold in ('dev0','dev1','dev2'):
        for origin in ('time','absolute_time','dual'):
            l={v['step']:v for v in points[(fold,origin,'literal_mae')]};r={v['step']:v for v in points[(fold,origin,'rnc')]}
            for step in sorted(l.keys()&r.keys()):matched.append(dict(fold=fold,origin=origin,step=step,RNC_minus_literal_MAE=r[step]['inner_score']-l[step]['inner_score']))
    review=dict(schema='root_actual_completed_curves_fixed_cut_review_v1',captured_utc=datetime.now(timezone.utc).isoformat(),
        audit_sha256=sha(ap),index_sha256=sha(ip),cutoff_points=143,actual_chains=18,adjacent_checkpoint_byte_links=125,
        trajectories=trajectories,actual_same_step_matched_risks=matched,
        interpretation=[
            'Time residual early best is initial0 or640. The initial dev0 small delta is an untrained literal weighted residual, not learned representation gain.',
            'RNC genuinely changes feature geometry and local weights: effective whole-FIT support falls strongly while FIT risk and error fall; late residual own-inner score falls.',
            'Independent absolute Time and dual outputs improve far above their weak cold start but remain below actual same-fold strong parents; improvements over weak matched controls do not qualify a candidate.',
            'All audited chains are below8192 predeclared cold observation; this is a partial ongoing review, not convergence, whole-family failure, or evidence that more GPU compute fixes generalization.',
            'Continue only the frozen real-state policy. No change to graph, temperature, optimizer, seed or budget, and no outer feedback.'
        ],saved_forward_recomputed=0,optimizer_or_trajectory_rebuilt=0,metric_truth_reopened=False,outer_or_689_opened=False,
        development_folds_reused=True,noise_floor_calibrated=False,new_candidate_qualified=False,official_score_claimed=False,
        root_phase_scientific_review_completed=False)
    target=ROOT/'ROOT_CURVE_REVIEW_0628.json';save(target,review)
    old=read(ROOT/'reviewed_jobs.json')
    old.update(reviewed=reviewed,root_scientific_review_completed=False,reviewed_cutoff_points=143,
        independent_audit_path=str(ap),independent_audit_sha256=sha(ap),root_curve_review_path=str(target),root_curve_review_sha256=sha(target),
        reason='Fixed143 completed checkpoint cut reviewed; new ongoing later checkpoints excluded. Phase remains active.')
    save(ROOT/'reviewed_jobs.json',old)
    print(json.dumps(dict(passed=True,root_closed_partial_points=143,source_review_sha256=sha(target),new_candidate=False),ensure_ascii=False))

if __name__=='__main__':main()
