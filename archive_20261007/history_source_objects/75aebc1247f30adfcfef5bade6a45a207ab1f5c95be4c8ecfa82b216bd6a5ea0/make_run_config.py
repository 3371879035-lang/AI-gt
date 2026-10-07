"""Bind the actually frozen deep worker to the single overnight controller."""
from pathlib import Path
from controller import read,write,sha,ROOT

DEEP=ROOT.parent/'deep_transformer'


def main():
    session=read(DEEP/'SESSION.json');checks=read(DEEP/'TESTS.json');gate=read(DEEP/'ACTUAL_PREFIX_GATE.json')
    if not checks['passed'] or not gate['passed']:raise ValueError('Actual worker engineering gates missing')
    prepared=read(DEEP/'PREPARED_JOBS.json')['jobs']
    if len(prepared)!=18:raise ValueError('Expected registered 6 mechanisms x 3 folds')
    jobs=[]
    for item in prepared:
        job=dict(item);job['id']=job['id'].removesuffix('_320');job['job_id']=job['id']
        job.pop('target_steps',None);job.pop('out',None)
        jobs.append(job)
    config=dict(worker=str(Path(session['snapshot'])/'worker.py'),worker_session=str(DEEP/'SESSION.json'),
        engineering_gate_passed=True,engineering_tests_sha256=sha(DEEP/'TESTS.json'),
        actual_prefix_gate_sha256=sha(DEEP/'ACTUAL_PREFIX_GATE.json'),
        deadline_iso='2026-10-03T11:00:00+08:00',max_workers=11,minimum_free_gb=3.,start_below_cpu_percent=92.,
        policy_overrides=dict(cold_grace=8192,max_steps=32768,plateau_checkpoints=4),
        rungs=[r for r in session['rungs'] if r>=320],jobs=jobs,
        emit_scientific_deepening_requests=True,CPU_only=True,other_AI_protection=True,
        automatic_competition_upload=False,original_confirmation_reward=False,
        frozen_worker_session_sha256=sha(DEEP/'SESSION.json'),
        official_aggregate_metadata_only=True,new_architecture_claim=False,
        status='registered_actual_deepening_experiment_not_just_parameter_or_seed_sweep')
    write(ROOT/'RUN_CONFIG.json',config)
    print('Bound 18 actual jobs to single root-launched driver; long training not started')


if __name__=='__main__':main()
