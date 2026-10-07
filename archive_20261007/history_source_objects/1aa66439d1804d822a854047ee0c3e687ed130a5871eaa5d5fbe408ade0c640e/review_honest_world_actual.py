"""Root-recorded engineering gate and fixed head/zero pilot; no target loading."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, os, subprocess
import psutil
import controller
from freeze_batch import freeze

ROOT = Path(__file__).resolve().parent
CHILD = ROOT / 'line_parent_audit/tangent_audit/honest_world'
GATE = ROOT / 'reviews/HONEST_WORLD_TANGENT_ACTUAL_ROOT_REVIEW.json'
BATCH = 'B16_honest_world_head_calibration'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text('utf-8-sig'))

def put(p, v):
    controller.save(p, v)

def verify():
    independent = read(CHILD / 'review/HONEST_WORLD_ACTUAL_REVIEW.json')
    assert independent['status'] == 'ACTUAL_SOURCE_AND_RECORDED_EVIDENCE_REVIEW_PASS'
    assert not independent['blockers']
    for n, h in independent['hashes'].items():
        assert sha(CHILD / n) == h, n
    compact = read(CHILD / 'ACTUAL_COMPACT.json')
    for n, h in compact['source_and_report_sha256'].items():
        assert sha(CHILD / n) == h, n
    assert sha(CHILD / 'worker_template.py') == sha(ROOT / 'worker_template.py')
    for entry in read(CHILD / 'FREEZE_DEPENDENCIES.json')['snapshot_files']:
        assert sha(entry['origin']) == entry['sha256'], entry['name']
    arms = {a['arm']: a for a in compact['arms']}
    assert set(arms) == {'zero_world', 'head', 'body'}
    assert arms['head']['stage'] == 1 and arms['body']['stage'] == 0
    for arm, row in arms.items():
        assert row['same_cold_bitwise'] and row['fresh_cold_bitwise']
        assert row['independent_world_state'] and row['unchanged_Iron']
        cold = read(CHILD / 'actual' / arm / 'selected_refit_COLD_REPORT.json')
        assert sha(cold['model_path']) == row['model_sha256']
        assert sha(row['curves_path']) == row['curves_sha256']
    cert = independent['certificates']
    assert cert['total'] == 9 and cert['all_primal_dual_and_both_stationarity_bounds_pass']
    assert independent['internal_selection']['head_improvement'] > 0
    return compact, independent

def prepare():
    compact, independent = verify()
    now = controller.now()
    gate = dict(status='ROOT_READ_ACTUAL_ENGINEERING_APPROVED_HEAD_ZERO_PILOT', created_at=now,
        source_sha256=sha(CHILD / 'honest_world.py'),
        compact_sha256=sha(CHILD / 'ACTUAL_COMPACT.json'),
        independent_review_sha256=sha(CHILD / 'review/HONEST_WORLD_ACTUAL_REVIEW.json'),
        source_and_report_sha256=compact['source_and_report_sha256'],
        root_read=['actual_engineering.py', 'ACTUAL_REVIEW.md', 'ACTUAL_COMPACT.json',
                   'all_three_actual_curves_and_nine_certificates', 'independent_actual_review'],
        engineering=dict(actual_worker_arms=3, selection_fit_rows=1100, internal_rows=276,
            refit_rows=1376, outer_X_rows=689, outer_y_decoded=False,
            actual_certificates=9, same_and_fresh_process_cold_bitwise=3,
            head_stage1_actual_refit=True, main_and_solver_science_unchanged=True),
        internal_selection=independent['internal_selection'],
        zero_replay=independent['zero_replay'], resources=independent['resources'],
        formal_authorization=dict(batch=BATCH, arms=['zero_world', 'head'], folds=['dev0', 'dev1'],
            fixed_rank=32, fixed_direction_seed=261003, fixed_lambda_l2=.003,
            warm_manifest_count=13, actual_members_per_world=19,
            no_body_repeat=True, no_parameter_seed_or_tolerance_sweep=True,
            exact_control='WORLDJVP_M0_ZeroCommittee', matched_full_W07_separate=True),
        causal_findings=[
            'Changing derivative supervision to each teacher-excluded block gives head a tiny reused internal MAE change of0.001656363s; no outer or official benefit has been observed.',
            'BODY calibration truly lowers its held-block training objective, but internal MAE worsens0.184831511s; BODY recipe stops now, without formal repetition.',
            'HEAD chosen stage1 independently refits all three nonzero beta vectors. Its whole-current-fit committee MAE worsens, so own-block fit improvement cannot be presented as ensemble generalization.',
            'Nine unchanged-objective solver certificates and three actual cold-load checks establish engineering execution. They do not establish leaderboard gains.',
            'B12 static committee/shared semantic gating and in-fit tangent were actually completed. This pilot changes derivative supervision/serving boundaries, not a claim that committees or OOF had never been tried.',
            'Newzero differs from original B12 refit by7.947286e-7s: inherited1e-3 compatibility passes but strict1e-8 and bitwise fail. Its own cold-load is separately bitwise exact.',
            'Teacher size and self-exclusion change together; reused dev folds are not new holdouts. Training prediction after calibration is a fit diagnostic, not honest OOF.',
            'Only head plus its exact zero committee are authorized for twofold evaluation; internal engineering comparison is not policy numeric reward or a submission candidate.'
        ], new_candidate=False, outer_score_observed=False, official_reward_used=False,
        portable_competition_bundle=False, explicit_world_rows_local_only=True)
    put(GATE, gate)
    plan = read(ROOT / 'RESEARCH_PLAN.json')
    child = plan['latest_causal_followup']
    child.update(status='HONEST_WORLD_ACTUAL_ROOT_PASS_HEAD_ZERO_FORMAL_PILOT_AUTHORIZED',
        actual_child_worker='three_arms_complete_head1_body0',
        root_child_actual_review=str(GATE.relative_to(ROOT)),
        independent_child_actual_review='complete_zero_blockers',
        child_formal_freeze_authorized=True, formal_training_started=False,
        new_candidate=False, body_recipe='STOP_internal_negative_no_formal_repeat')
    plan['B16_boundary'] = 'Twofold head versus exactzero only, fixed32 physical directions and certified L2.003 LAD. Each complete19 teacher calibrates exclusively on its excluded block. Internal tiny positive licenses controlled pilot, not candidate or outer/official gain.'
    put(ROOT / 'RESEARCH_PLAN.json', plan)
    ledger = read(ROOT / 'REVIEW_LEDGER.json')
    key = 'honest_world_actual_engineering_root'
    if not any(x.get('review_id') == key for x in ledger):
        ledger.append(dict(review_id=key, reviewed_at=now, valid_evidence=False,
            family='per_teacher_excluded_physical_head_calibration',
            recipe_hash=gate['source_sha256'], policy_numeric_reward_eligible=False,
            engineering_evidence=True, decision='head_zero_controlled_pilot_body_recipe_stop',
            review=str(GATE.relative_to(ROOT)), new_candidate=False,
            official_reward_used=False, outer_score_observed=False))
        put(ROOT / 'REVIEW_LEDGER.json', ledger)
    settings = read(ROOT / 'SETTINGS.json')
    settings['worker_memory_estimates_gb']['honest_world.py'] = 1.4
    put(ROOT / 'SETTINGS.json', settings)
    line = (now + ' 最新覆盖：honest_world三臂实际engineering已root亲读source、所有selection/refit曲线和九cert；独立review0阻断、三个实际同进程/独立coldload逐位一致。HEAD内部5.04507050→5.04341414选1并独立refit；BODY→5.22990201选0，BODY配方STOP不重复。仅授权B16 HEAD+exactzero两fold固定recipe控制pilot，尚无outer/官方收益或新候选。原B12 refit兼容误差7.95e-7非strict1e-8/逐位；teacher-size/exclusion混杂，所有dev重复用。所有代理已完成此工程不重复唤醒。增加本模块1.4GiB资源profile，仅空闲精确核验后重载本controller，其他AI不碰。报告reviews/HONEST_WORLD_TANGENT_ACTUAL_ROOT_REVIEW.json。\n')
    p = ROOT / 'SUPERVISOR.txt'
    p.write_text(line + p.read_text('utf-8-sig'), 'utf-8')
    print(json.dumps(dict(status=gate['status'], formal_training_started=False), ensure_ascii=False))

def reload_idle():
    assert read(GATE)['status'] == 'ROOT_READ_ACTUAL_ENGINEERING_APPROVED_HEAD_ZERO_PILOT'
    snap = controller.snapshot()
    assert not snap['active'] and snap['counts']['queued'] == 0
    old = read(ROOT / 'controller.json')
    expected = [r'D:\python\python.exe', '-X', 'utf8', '-B', str(ROOT / 'runner.py'), 'daemon']
    assert [x.casefold() for x in old['cmdline']] == [x.casefold() for x in expected]
    assert psutil.virtual_memory().available / 2**30 >= 6.4
    usage = psutil.cpu_percent(.2) * psutil.cpu_count() / 100
    assert psutil.cpu_count() - usage >= 2
    old_was_alive = controller.owned_alive(old)
    if old_was_alive:
        proc = psutil.Process(old['pid'])
        assert abs(proc.create_time() - old['create_time']) < .5
        assert proc.exe().casefold() == expected[0].casefold()
        assert [x.casefold() for x in proc.cmdline()] == [x.casefold() for x in expected]
        proc.terminate()
        proc.wait(timeout=10)
    else:
        # A stale/reused PID must never be terminated. Restoration is allowed
        # only after proving the original controller process no longer exists.
        assert not psutil.pid_exists(old['pid'])
    assert not controller.owned_alive(old)
    assert read(ROOT / 'SETTINGS.json')['worker_memory_estimates_gb']['honest_world.py'] == 1.4
    log = ROOT / 'logs/controller_B16_reload.log'
    with log.open('ab') as handle:
        new = subprocess.Popen(expected, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=handle,
            stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    put(ROOT / 'reviews/B16_IDLE_CONTROLLER_RESOURCE_RELOAD.json', dict(time=controller.now(),
        reason='Apply conservative1.4GiB per honest-world worker including cold-process allowance',
        old_verified_identity=old, new_pid=new.pid, new_identity_pending_verification=True,
        old_was_alive_at_reload=old_was_alive,
        pending_before_reload=0, own_running_before_reload=0, foreign_processes_untouched=True,
        science_source_unchanged=True))
    print(json.dumps(dict(old_verified_pid=old['pid'], new_pid=new.pid, identity_pending=True)))

def freeze_pilot():
    verify()
    assert read(GATE)['status'] == 'ROOT_READ_ACTUAL_ENGINEERING_APPROVED_HEAD_ZERO_PILOT'
    assert controller.owned_alive(read(ROOT / 'controller.json'))
    reload = read(ROOT / 'reviews/B16_IDLE_CONTROLLER_RESOURCE_RELOAD.json')
    new = read(ROOT / 'controller.json')
    assert new['pid'] == reload['new_pid']
    reload.update(new_verified_identity=new, new_identity_pending_verification=False)
    put(ROOT / 'reviews/B16_IDLE_CONTROLLER_RESOURCE_RELOAD.json', reload)
    deps = read(CHILD / 'FREEZE_DEPENDENCIES.json')
    files = {r['name']: Path(r['origin']) for r in deps['snapshot_files']}
    arms = [('WORLDJVP_M0_ZeroCommittee', 'zero_world'), ('WORLDJVP_M1_HeldHead', 'head')]
    candidates = [dict(experiment_id=eid, module='honest_world.py',
        config=dict(arm=arm, rank=32, direction_seed=261003, lambda_l2=.003, required_expert_count=13),
        family='per_teacher_excluded_physical_head_calibration', requires_warm_experts=True,
        exact_control=None if i == 0 else arms[0][0], order=1600+i,
        estimated_seconds=60 if i == 0 else 700,
        research_parent='B12 epoch0 complete19 teacher committee and certified in-fit tangent STOP',
        causal_change='Calibrate each original teacher physical head derivative only on its own excluded block with separate32-coordinate beta; average three corrected outputs. Exactzero committee control; fixed solver, no body/rank/lambda sweep.')
        for i, (eid, arm) in enumerate(arms)]
    freeze(candidates, files, BATCH, 'structural_child')
    plan = read(ROOT / 'RESEARCH_PLAN.json')
    plan['latest_causal_followup'].update(status='B16_HEAD_ZERO_TWO_FOLD_FROZEN_QUEUED',
        formal_training_started='check_live_snapshot', frozen_batch=BATCH, new_candidate=False)
    put(ROOT / 'RESEARCH_PLAN.json', plan)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['prepare', 'reload_idle', 'freeze'])
    action = p.parse_args().action
    {'prepare': prepare, 'reload_idle': reload_idle, 'freeze': freeze_pilot}[action]()
