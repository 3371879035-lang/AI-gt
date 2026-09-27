"""Bounded, authenticated research-agent handoffs; never launches training."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def now():
    return datetime.now(timezone.utc).isoformat()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def timestamp(value):
    require(isinstance(value, str), 'Timestamp required')
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    require(result.tzinfo is not None, 'Timezone required')
    return result


def boundary(data):
    require(data.get('official_score') is None and not any(data.get(k, False) for k in
        ('confirmation_used', 'uses_confirmation', 'test_labels_used')), 'Illegal feedback evidence')


def absolute(value):
    path = Path(value)
    require(path.is_absolute(), 'Absolute path required')
    return path.resolve()


def source_path(value):
    path = Path(value)
    return (path if path.is_absolute() else REPO / path).resolve()


def expected_paths(decision):
    runs = [absolute(p) for p in decision.get('run_dirs', [])]
    paths = [absolute(p) for p in decision.get('feedback_paths', [])]
    require(runs and paths and len(set(runs)) == len(runs) and len(set(paths)) == len(paths),
            'Unique run_dirs and feedback_paths required')
    require(set(paths) == {run / 'FEEDBACK.json' for run in runs}, 'Feedback paths must match declared runs')
    return paths


def start(folder, max_batches=2):
    require(type(max_batches) is int and 1 <= max_batches <= 2, 'Bounded two-batch trial only')
    folder = Path(folder)
    write_new(folder / 'CYCLE.json', dict(created_at=now(), max_batches=max_batches,
        actor='active research agent', automatic_code_generation=False, official_reward=False))
    write_new(folder / 'CYCLE_BINDING.json', dict(cycle_sha256=sha(folder / 'CYCLE.json')))


def check_feedback(path, proposal):
    """Authenticate the full selected batch, including references and predictions."""
    path = absolute(path)
    require(path in expected_paths(proposal['decision']), 'Unbound generation feedback path')
    hashes = {}
    def checked(target, expected=None):
        target = Path(target).resolve()
        value = sha(target)
        require(expected is None or value == expected, 'Bound artifact changed: ' + str(target))
        hashes[str(target)] = value
        return read(target)
    feedback = checked(path)
    boundary(feedback)
    require(feedback.get('status') == 'completed', 'Feedback incomplete')
    created = timestamp(feedback.get('created_at'))
    require(timestamp(proposal['created_at']) < created <= timestamp(now()), 'Old/future feedback timestamp')
    run = path.parent
    batch = checked(run / 'BATCH.json', feedback.get('batch_sha256'))
    protocol = checked(run / 'PROTOCOL.json', feedback.get('protocol_sha256'))
    selected = checked(run / 'SELECTED_JOBS.json', feedback.get('selection_sha256'))
    plan_path = absolute(feedback['plan_path'])
    plan = checked(plan_path, feedback.get('plan_sha256'))
    require(all(isinstance(feedback.get(k), str) and len(feedback[k]) == 64 for k in
        ('batch_sha256', 'protocol_sha256', 'selection_sha256', 'plan_sha256')), 'Required artifact hashes missing')
    boundary(batch); boundary(protocol)
    require(batch.get('evidence_group') and batch['evidence_group'] == protocol.get('evidence_group') == feedback.get('evidence_group'),
            'Feedback context differs from frozen batch')
    require(selected.get('batch_sha256') == feedback['batch_sha256'] and
            selected.get('plan_sha256') == feedback['plan_sha256'], 'Selection batch/plan binding differs')
    for mapping in (batch.get('source_hashes'), protocol.get('inputs')):
        require(isinstance(mapping, dict) and mapping, 'Frozen source/input hashes required')
        for source, digest in mapping.items():
            target = source_path(source)
            require(sha(target) == digest, 'Frozen source/input changed')
            hashes[str(target)] = digest
    jobs = {job['id']: job for job in batch['jobs']}
    require(len(jobs) == len(batch['jobs']), 'Duplicate batch job')
    ids = selected.get('job_ids')
    require(isinstance(ids, list) and ids and len(set(ids)) == len(ids) and set(ids) <= set(jobs), 'Invalid selection IDs')
    planned = [row['frozen_job_id'] for part in plan.get('plans', []) for row in part.get('job_provenance', [])
               if source_path(row['batch_path']) == run / 'BATCH.json']
    require(len(planned) == len(set(planned)) and set(planned) == set(ids), 'Selection differs from actual plan')
    refs = {ident for ident, job in jobs.items() if job.get('kind') == 'reference'}
    require(refs and refs <= set(ids), 'Selected references missing')
    rows = feedback.get('rows', [])
    require(len({row['id'] for row in rows}) == len(rows) and {row['id'] for row in rows} == set(ids) - refs,
            'Feedback rows differ from selected candidate/control IDs')
    for row in rows:
        boundary(row)
        require(row.get('status') == 'completed', 'Candidate feedback incomplete')
    for ident in ids:
        job = jobs[ident]
        require((run / 'jobs' / ident).resolve().parent == run / 'jobs', 'Unsafe job ID')
        result_path = run / 'jobs' / ident / 'result.json'
        result = checked(result_path)
        boundary(result)
        require(result.get('status') == 'completed' and result.get('id') == ident and
                result.get('proposal') == job and result.get('evidence_group') == batch['evidence_group'],
                'Result differs from completed frozen selected job')
        completed = timestamp(result.get('completed_at'))
        require(timestamp(job['frozen_at']) <= completed and timestamp(proposal['created_at']) <= completed <= created,
                'Result outside generation chronology')
        prediction = result_path.parent / 'prediction.npz'
        digest = sha(prediction)
        require(digest == result.get('prediction_sha256'), 'Prediction changed')
        hashes[str(prediction)] = digest
    for target, digest in hashes.items():
        require(sha(target) == digest, 'Evidence changed during verification')
    return hashes


def validate(folder):
    folder = Path(folder)
    contract = read(folder / 'CYCLE.json')
    digest = sha(folder / 'CYCLE.json')
    require(read(folder / 'CYCLE_BINDING.json').get('cycle_sha256') == digest, 'Cycle contract changed')
    require(type(contract.get('max_batches')) is int and 1 <= contract['max_batches'] <= 2, 'Invalid cycle budget')
    paths = sorted(folder.glob('PROPOSAL_*.json'))
    require(len(paths) <= contract['max_batches'], 'Cycle budget exceeded')
    previous = None
    seen_paths = set()
    for index, path in enumerate(paths, 1):
        proposal = read(path)
        require(path.name == f"PROPOSAL_{index:02d}_{proposal['name']}.json", 'Generation sequence differs')
        require(proposal['cycle_sha256'] == digest, 'Proposal cycle binding changed')
        bound = set(expected_paths(proposal['decision']))
        require(not bound & seen_paths, 'Feedback reused across generations')
        seen_paths.update(bound)
        require(timestamp(contract['created_at']) <= timestamp(proposal['created_at']), 'Proposal predates cycle')
        if previous is None:
            require(not proposal['feedback_hashes'] and proposal.get('previous_observation_sha256') is None,
                    'First proposal has unexpected preceding feedback')
        else:
            require(previous.exists() and proposal.get('previous_observation_sha256') == sha(previous),
                    'Previous observation binding changed')
            require(proposal['feedback_hashes'] == read(previous)['feedback_hashes'], 'Previous feedback binding differs')
            require(timestamp(read(previous)['created_at']) <= timestamp(proposal['created_at']),
                    'Proposal predates preceding observation')
        observation_path = folder / ('OBSERVED_' + proposal['name'] + '.json')
        if observation_path.exists():
            observation = read(observation_path)
            require(observation['proposal_sha256'] == sha(path) and observation.get('cycle_sha256') == digest,
                    'Observation proposal/cycle binding changed')
            require(timestamp(proposal['created_at']) < timestamp(observation['created_at']), 'Observation predates proposal')
            expected = {str(p): sha(p) for p in bound}
            require(observation['feedback_hashes'] == expected, 'Observed feedback changed')
            verified = {}
            for p in bound:
                verified.update(check_feedback(p, proposal))
            require(observation.get('artifact_sha256') == verified, 'Observed artifacts changed')
        previous = observation_path
    return contract, paths


def propose(folder, name, decision, feedback_hashes):
    folder = Path(folder)
    contract, prior = validate(folder)
    require(len(prior) < contract['max_batches'], 'Research cycle budget exhausted')
    require(isinstance(name, str) and name.isidentifier() and all(read(p)['name'] != name for p in prior),
            'Invalid/duplicate generation')
    require(decision.get('question') and decision.get('operations'), 'Mechanism question and edits required')
    paths = expected_paths(decision)
    require(not any(p.exists() for p in paths), 'Preexisting generation feedback rejected')
    used = {p for old in prior for p in expected_paths(read(old)['decision'])}
    require(not used.intersection(paths), 'Generation feedback path reused')
    previous_sha = None
    if prior:
        previous = folder / ('OBSERVED_' + read(prior[-1])['name'] + '.json')
        require(previous.exists(), 'Previous generation has no completed feedback review')
        require(feedback_hashes == read(previous)['feedback_hashes'], 'Next generation must consume exact preceding feedback')
        previous_sha = sha(previous)
    else:
        require(not feedback_hashes, 'First generation history belongs in authenticated request')
    write_new(folder / f'PROPOSAL_{len(prior)+1:02d}_{name}.json', dict(name=name, created_at=now(),
        decision=decision, feedback_hashes=feedback_hashes, previous_observation_sha256=previous_sha,
        cycle_sha256=sha(folder / 'CYCLE.json')))


def observe(folder, name, feedback_paths, review):
    folder = Path(folder)
    _, proposals = validate(folder)
    matches = [path for path in proposals if read(path)['name'] == name]
    require(len(matches) == 1 and matches[0] == proposals[-1], 'Unknown/nonlatest generation')
    require(review.get('findings') and review.get('next_question'), 'Read feedback and state next decision')
    proposal = read(matches[0])
    paths = [absolute(p) for p in feedback_paths]
    require(len(set(paths)) == len(paths) and set(paths) == set(expected_paths(proposal['decision'])),
            'Feedback differs from predeclared generation paths')
    artifacts = {}
    for path in paths:
        artifacts.update(check_feedback(path, proposal))
    hashes = {str(path): sha(path) for path in paths}
    write_new(folder / ('OBSERVED_' + name + '.json'), dict(created_at=now(), feedback_hashes=hashes,
        artifact_sha256=artifacts, review=review, proposal_sha256=sha(matches[0]),
        cycle_sha256=sha(folder / 'CYCLE.json'), next_action='agent reviews evidence before writing new source'))
    return hashes
