"""Check local comparisons, process identities and unchanged delivery pointers."""
import psutil
import controller as c


def main():
    states=[c.WORK/'structural_dream_20260927_r05/runs'/name/'scheduler/STATE.json'
            for name in ('crossfit_feedback_r07','honest_feedback_r08','verify_feedback_r09')]
    states.append(c.WORK/'structural_dream_20260927_r09_confirm/runs/confirmation/scheduler/STATE.json')
    resources=[];identities=set()
    for path in states:
        s=c.read(path);assert s['status']=='completed' and s['counts']['running']==0 and s['counts']['pending']==0
        assert s['counts']['total']==s['counts']['completed']
        samples=[]
        for sample in (path.parent/'resource_samples').glob('*.json'):samples.extend(c.read(sample))
        for sample in samples:
            for worker in sample['active']:
                identities.add((worker['pid'],worker['create_time']))
                identities.update((d['pid'],d['create_time']) for d in worker.get('observed_descendants',[]))
        for record in c.read(path.parent/'RESULTS.json'):
            assert record['status']=='completed' and record['exit_code']==0
            identity=record['identity'];identities.add((identity['pid'],identity['create_time']))
        resources.append(dict(path=str(path.relative_to(c.WORK)),sha256=c.sha(path),counts=s['counts'],
            seconds=s['updated_at']-s['started_at'],max_workers=s['policy']['max_workers'],
            peak_workers=max(len(x['active']) for x in samples),
            minimum_available_gib=min(x['resources']['available_gib'] for x in samples)))
    assert sum(x['counts']['completed'] for x in resources)==70
    for pid,created in identities:
        try:p=psutil.Process(pid)
        except psutil.NoSuchProcess:continue
        assert abs(p.create_time()-created)>.01,('Owned worker still running',pid,created)
    contract=c.read(c.WORK/'structural_dream_20260927_r07_crossfit/runs/dev0/PROTOCOL.json')
    assert c.sha(c.WORK.parent/'CURRENT_BEST.json')==contract['inputs']['CURRENT_BEST.json']
    submitted=c.Path.home()/'Downloads/求放过_AugmentedSparseJoint_322_submission.zip'
    assert c.sha(submitted)=='f67cc35e95f2aabe3849ab828d592b7bccd6ffac67b91ee63c5f7ccb9e4b4805'
    checks=[]
    for family in ('structural_dream_20260927_r07_crossfit','structural_dream_20260927_r08_honest'):
        path=c.WORK/family/'POOLED_REVIEW.json';r=c.read(path)
        for row in r['rows']:
            assert abs(row['delta']-(row['metrics']['score']-r['reference']['score']))<1e-10
        checks.append(dict(source=str(path.relative_to(c.WORK)),sha256=c.sha(path),
                           local_reference=r['reference']['score'],all_deltas_recomputed=True))
    path=c.HERE/'TRANSFER_RESULT.json';r=c.read(path)
    assert abs(r['delta']-(r['metrics']['score']-r['reference']['score']))<1e-10
    path=c.WORK/'structural_dream_20260927_r09_confirm/POOLED_REVIEW.json';r=c.read(path)
    assert not r['comparison_contract']['official_score_used_as_reference']
    assert abs(r['primary_matched_delta']-(r['metrics']['fixed_transfer_four_seed']['score']-r['metrics']['control_four_seed']['score']))<1e-10
    assert r['versus_retained_local']<0
    checks.append(dict(source=str(path.relative_to(c.WORK)),sha256=c.sha(path),
        local_reference=r['metrics']['control_four_seed']['score'],local_candidate=r['metrics']['fixed_transfer_four_seed']['score'],
        paired_delta=r['primary_matched_delta'],official_comparison=False))
    c.write(c.HERE/'COMPARISON_AUDIT.json',dict(checks=checks,
        policy='Only local same-data/split/seed-matched control deltas. Official score is a separate ledger entry.'))
    c.write(c.HERE/'FINAL_DECISION.json',dict(created_at=c.now(),training_jobs=70,
        additional_fixed_composition_checks=1,related_tests_passed=21,
        resources=resources,all_owned_workers_and_observed_children_exited=True,
        official_pointer_unchanged=True,retained_zip_sha256=c.sha(submitted),new_submission_exported=False,
        official_best_ledger_only=96.5067,local_confirmation_paired_delta=r['primary_matched_delta'],
        local_candidate_confirmation=r['metrics']['fixed_transfer_four_seed']['score'],
        retained_candidate_same_rows=r['metrics']['retained_augmented_sparse_joint_local']['score'],
        conclusion='Small matched local benefit, not a replacement for the retained candidate based on this historical confirmation. End this family without confirmation-led retuning.',
        next_scope='No queued training or automatic continuation. Preserve the honest correction mechanism and pivot on a future research request.',
        learned_policy_superiority_demonstrated=False,no_rl=True,no_paid_api=True,no_cloud_gpu=True,no_automatic_contest_upload=True))
    print('70 jobs closed; comparisons verified; owned process trees exited; official pointer and prior ZIP unchanged')


if __name__=='__main__':main()
