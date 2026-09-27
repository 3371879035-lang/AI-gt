"""Frozen first-batch controller pilot; never a recursive-search superiority test."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run as research
from engine import FAMILIES, ISLANDS, NEURAL, fingerprint

HASH_SEED = 'massdream-fixed-roundrobin-pilot-26092651'


def allowed(recipe):
    """Shared prespecified CPU tier, independent of observed scores."""
    family = recipe['family']
    if family not in FAMILIES:
        return False
    if family == 'feature_attention':
        return (recipe['representation'] == 'standard' and recipe['width'] == 64
                and recipe['depth'] == 0 and recipe['epochs'] <= 240)
    if family in NEURAL:
        return recipe['epochs'] <= 240 and recipe['width'] <= 128 and recipe['depth'] <= 1
    return True


def choose_round_robin(population, main_jobs, count=6):
    """Select independently of every outcome; do not accept result records."""
    used = {fingerprint(j['recipe']) for j in main_jobs}
    jobs = []
    for i, island in enumerate(ISLANDS[:count]):
        candidates = [p for p in population if p['island'] == island
                      and not p.get('faithful_agent_founder', False)
                      and allowed(p['recipe']) and fingerprint(p['recipe']) not in used]
        if not candidates:
            raise ValueError(f'No admissible nonfounder in island {island}')
        chosen = min(candidates, key=lambda p: sha256(
            f'{HASH_SEED}:{island}:{fingerprint(p["recipe"])}'.encode()).hexdigest())
        fp = fingerprint(chosen['recipe'])
        used.add(fp)
        jobs.append(dict(id=f'benchmark_rr_{i}_{fp[:12]}', recipe=chosen['recipe'],
                         fingerprint=fp, island=island, seed=260926,
                         program_id=chosen['program_id'], depth=0,
                         lineage_id=f'benchmark_rr_{fp[:12]}', parent_id=None,
                         controller='frozen_round_robin_hash',
                         selection_reason='one nonfounder per island; fixed hash; no outcomes read'))
    return jobs


def plan(out, count=6):
    out = Path(out).resolve()
    if count not in (3, 6):
        raise ValueError('Pilot candidate budget must be 3 or 6, fixed before execution')
    pop_path, job_path = out/'round_00'/'POPULATION.json', out/'round_00'/'JOBS.json'
    population, main_jobs = research.read(pop_path), research.read(job_path)
    main_jobs = main_jobs[:count]
    if len(main_jobs) != count or [j['island'] for j in main_jobs] != list(ISLANDS[:count]):
        raise ValueError('Round-zero main jobs do not match prespecified island order')
    if not all(allowed(j['recipe']) for j in main_jobs):
        raise ValueError('Main jobs exceed shared CPU tier; do not compare unequal search spaces')
    if not all(j.get('faithful_agent_founder', False) for j in main_jobs):
        raise ValueError('Fixed founder baseline cannot be assumed identical to actual main jobs')
    founders = {p['fingerprint']: p for p in population if p.get('faithful_agent_founder', False)}
    for j in main_jobs:
        if fingerprint(j['recipe']) not in founders or j['seed'] != 260926:
            raise ValueError('Main/fixed founder recipe or seed mismatch')
    protocol = research.read(out/'PROTOCOL.json')
    tasks = [t for t in protocol['fold_tasks'] if t['fold'].startswith('dev')]
    if len(tasks) != 3:
        raise ValueError('Pilot requires exactly the three original development folds')
    source = research.read(out/'SOURCE_HASHES.json')
    if source != research.source_hashes():
        raise ValueError('Main training source changed after freeze')
    destination = out/'controller_pilot_v21'
    candidate_space = sorted({fingerprint(p['recipe']) for p in population if allowed(p['recipe'])})
    if not all(fingerprint(j['recipe']) in candidate_space for j in main_jobs):
        raise ValueError('Main jobs absent from shared candidate space')
    result = dict(created_at=research.now(), pilot='first_batch_only_no_recursive_advantage_claim',
        count_per_controller=count, candidate_fold_budget=count*len(tasks),
        matched_resource='candidate-fold evaluations, NOT component fits or CPU seconds',
        allowed_space_fingerprints=candidate_space, allowed_space_count=len(candidate_space),
        hash_seed=HASH_SEED, source_hashes=source, data_hashes=research.data_hashes(),
        population_sha256=research.sha(pop_path), main_jobs_sha256=research.sha(job_path),
        benchmark_source_sha256=research.sha(__file__), fold_tasks=tasks,
        main_jobs=main_jobs, fixed_jobs=main_jobs,
        round_robin_jobs=choose_round_robin(population, main_jobs, count),
        rules=dict(confirmation_used=False, competition_test_used=False,
                   outcome_based_control_selection=False,
                   fixed_reuse_requires_exact_recipe_seed_fold_source=True,
                   outcomes_do_not_change_future_control_choices=True),
        limitations=['One initial batch without prior trusted replay cannot establish recursive-controller superiority.',
                    'Shared training rows were used by earlier research; no independent performance estimate.',
                    'Different learners incur different component-fit counts and wall time.',
                    'A frozen founder baseline equals main round zero by construction; their agreement is not a win.'])
    frozen = destination/'PROTOCOL.json'
    if frozen.exists():
        old = research.read(frozen)
        result['created_at'] = old['created_at']
        if old != result:
            raise ValueError('Pilot protocol changed; do not overwrite a frozen comparison')
        return old
    research.write(frozen, result)
    return result


def describe(results, existing_ids, elapsed):
    done = [r for r in results if r['status'] == 'completed']
    new = [r for r in done if r['id'] not in existing_ids]
    cached = [r for r in done if r['id'] in existing_ids]
    keys = ('delta_score', 'delta_iron', 'delta_time')
    return dict(jobs=len(results), completed_jobs=len(done), failed_jobs=len(results)-len(done),
        completed_candidate_fold_evaluations=sum(len(r['folds']) for r in done),
        new_candidate_fold_evaluations=sum(len(r['folds']) for r in new),
        cached_candidate_fold_evaluations=sum(len(r['folds']) for r in cached),
        reported_model_fit_count=sum(f.get('learner', {}).get('fit_count', 0) for r in done for f in r['folds']),
        reported_teacher_fit_count=sum(f.get('learner', {}).get('teacher_fit_count', 0) for r in done for f in r['folds']),
        reported_teacher_component_fit_count=sum(f.get('learner', {}).get('teacher_component_fit_count', 0) for r in done for f in r['folds']),
        fit_count_scope='Reported successfully completed folds only; failed partial fits may not be fully measured.',
        accrued_recorded_job_seconds=sum(r['cost'] for r in results),
        new_recorded_job_seconds=sum(r['cost'] for r in results if r['id'] not in existing_ids),
        invocation_wall_seconds=elapsed,
        best_delta={k: max((r['outcome'][k] for r in done), default=None) for k in keys},
        best_over_preserved_champion={k: max([0.] + [r['outcome'][k] for r in done]) for k in keys},
        selected_candidate_ids=[r['id'] for r in results])


def execute(out, workers=3, count=6):
    if workers not in range(1, 5):
        raise ValueError('Workers must be 1..4')
    out = Path(out).resolve()
    frozen = plan(out, count)
    target = out/'controller_pilot_v21'
    tasks, source = frozen['fold_tasks'], frozen['source_hashes']
    # Verify cached fixed results through the same strict runner path. No new
    # baseline fit is silently launched when the main result is missing.
    if not all((out/'jobs'/j['id']/'result.json').exists() for j in frozen['fixed_jobs']):
        raise ValueError('Main first batch must complete before fixed results can be reused')
    start = time.perf_counter()
    fixed = []
    for j in frozen['fixed_jobs']:
        path=out/'jobs'/j['id']/'result.json'
        record=research.read(path)
        if record['recipe']!=j['recipe'] or record['seed']!=j['seed']:
            raise ValueError('Cached fixed recipe/seed mismatch')
        if record['fold_contract'] != [{k:t[k] for k in ('fold','train','valid')} for t in tasks]:
            raise ValueError('Cached fixed folds mismatch')
        if record['data_hashes']!=research.data_hashes():raise ValueError('Cached data mismatch')
        # Only controller/executor bookkeeping changed in v2.1. Require all
        # numerical learner and champion modules to be byte-identical for reuse.
        for name,digest in record['source_hashes'].items():
            if name.endswith('/learners.py') or 'v20y_final_20260926/' in name:
                if source[name]!=digest:raise ValueError('Numerical source changed: cannot reuse')
        for name,digest in record['prediction_hashes'].items():
            if research.sha(path.parent/name)!=digest:raise ValueError('Cached fixed predictions corrupted')
        fixed.append(record)
    fixed_summary = describe(fixed, {j['id'] for j in frozen['fixed_jobs']}, time.perf_counter()-start)
    research.write(target/'FIXED_RESULTS.json', fixed)
    rr_jobs = frozen['round_robin_jobs']
    cached = {j['id'] for j in rr_jobs if (target/'jobs'/j['id']/'result.json').exists()}
    start = time.perf_counter()
    rr = research.execute(rr_jobs, tasks, target, workers, source)
    rr_summary = describe(rr, cached, time.perf_counter()-start)
    research.write(target/'ROUND_ROBIN_RESULTS.json', rr)
    summary = dict(protocol_sha256=research.sha(target/'PROTOCOL.json'),
        benchmark_source_sha256=research.sha(__file__), completed_at=research.now(),
        main_first_batch=fixed_summary, fixed_founders=fixed_summary, round_robin=rr_summary,
        interpretation='Descriptive first-batch pilot only; main equals fixed founders. No recursive-search or equal-CPU efficiency conclusion.',
        logical_candidate_fold_budget_per_controller=frozen['candidate_fold_budget'],
        same_folds_and_candidate_space=True, independent_test=False,
        confirmation_or_official_score_claim=False)
    research.write(target/'SUMMARY.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--count', type=int, choices=(3, 6), default=6)
    parser.add_argument('--execute', action='store_true', help='Run real controls; omitted only freezes the plan')
    args = parser.parse_args()
    result = execute(args.out, args.workers, args.count) if args.execute else plan(args.out, args.count)
    print('PILOT', 'executed' if args.execute else 'plan frozen',
          result.get('interpretation', result.get('pilot')), flush=True)


if __name__ == '__main__':
    main()
