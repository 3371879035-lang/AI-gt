"""Reviewed-family dispatch adapter. No subprocess, data, result, or model API access.

The caller owns resource admission and worker execution. Call tick repeatedly,
submit only returned job_ids, and preserve the selected batch until review.
"""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import os
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path, default=None):
    try:
        return json.loads(Path(path).read_text('utf-8-sig'))
    except FileNotFoundError:
        return default

def save(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(HERE):
        raise ValueError('Adapter writes only parallel_next')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', 'utf-8')
    os.replace(temporary, path)

def own(root, path, folder):
    target = Path(path).resolve()
    if not target.is_relative_to(root / folder):
        raise ValueError('Foreign or escaped ' + folder)
    return target

def load_contract(root):
    path = root / 'model_dream/replay.py'
    spec = importlib.util.spec_from_file_location('dream_restricted_contract', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def observed_prefix(ledger):
    """Whitelisted reviewed aggregates; inner and outer metrics never combine."""
    output = []
    for index, row in enumerate(ledger):
        ident = row.get('event_id', row.get('review_id', 'review_' + str(index)))
        outer = 'mean_delta_vs_matched_parent' in row or 'delta_vs_matched_parent' in row
        if row.get('metric_scope') not in (None, 'local_outer_matched_parent'):
            outer = False
        scope = row.get('metric_scope', 'local_outer_matched_parent' if outer else row.get('metric', 'review_only'))
        feedback = {'valid': bool(row.get('evidence_valid', row.get('valid_evidence', False))),
                    'verdict': row.get('decision'), 'diagnosis': row.get('diagnosis', row.get('causal_diagnosis')),
                    'metric_scope': scope,
                    'parent_delta': row.get('mean_delta_vs_matched_parent', row.get('delta_vs_matched_parent')) if outer else None,
                    'control_delta': row.get('mean_delta_vs_exact_control', row.get('delta_vs_mechanism_control')) if outer else None}
        output.append({'id': ident, 'family': row.get('family'), 'feedback': feedback})
    return output

def catalog(root, ledger, states):
    """Return complete frozen proposal batches and failures, reading no results."""
    groups = {}
    for path in sorted((root / 'jobs').glob('*.json')):
        job = read(path)
        key = (job['proposal_path'], job['proposal_sha256'])
        groups.setdefault(key, []).append(job)
    batches, blocked = {}, []
    reviewed = {b['job'] for row in ledger for b in row.get('result_bindings', [])}
    for ordinal, ((proposal_path, proposal_sha), jobs) in enumerate(groups.items()):
        ident = 'proposal_' + proposal_sha[:20]
        try:
            proposal_file = own(root, proposal_path, 'proposals')
            if sha(proposal_file) != proposal_sha:
                raise ValueError('Frozen proposal changed')
            proposal = read(proposal_file)
            if proposal['status'] != 'ROOT_APPROVED_FROZEN_BATCH' or proposal.get('official_scores_for_fit'):
                raise ValueError('Root frozen gate absent or forbidden feedback')
            gate = own(root, proposal['root_review_path'], 'reviews')
            if sha(gate) != proposal['root_review_sha256'] or read(gate)['status'] != 'ROOT_SOURCE_TESTS_REAL_SMOKE_APPROVED':
                raise ValueError('Engineering review missing or changed')
            review_source = read(gate).get('source_files', {})
            if not review_source or any(proposal['source_files'].get(name) != bound for name, bound in review_source.items()):
                raise ValueError('Frozen source differs from root engineering review')
            candidates = proposal['candidates']
            families = {c['family'] for c in candidates}
            if len(families) != 1:
                raise ValueError('Proposal mixes causal families')
            folds = proposal.get('expected_folds')
            if not folds:
                # Legacy completed fixture only: derive contract from bound root review.
                matches = [row for row in ledger if {b['job'] for b in row.get('result_bindings', [])} == {j['job_id'] for j in jobs}]
                if len(matches) != 1 or not set(j['job_id'] for j in jobs) <= reviewed:
                    raise ValueError('Explicit expected_folds required for unreviewed proposals')
                folds = matches[0]['expected_folds']
            expected = {(c['experiment_id'], fold) for c in candidates for fold in folds}
            if len(expected) != len(candidates) * len(folds) or len(jobs) != len(expected) or {(j['experiment_id'], j['fold']) for j in jobs} != expected:
                raise ValueError('Missing/duplicate exact-control or fold job')
            controls = {c['experiment_id'] for c in candidates}
            if any(c.get('exact_control') not in controls for c in candidates):
                raise ValueError('Exact control not in whole proposal')
            for job in jobs:
                if 'job_seed' in proposal and job.get('seed') != proposal['job_seed']:
                    raise ValueError('Wrong proposal job seed')
                candidate = next(c for c in candidates if c['experiment_id'] == job['experiment_id'])
                if any(job.get(k) != v for k, v in candidate.items()):
                    raise ValueError('Job differs from frozen candidate')
                if Path(job['root']).resolve() != root or job['source_hash'] != proposal['source_hash'] or job['source_files'] != proposal['source_files']:
                    raise ValueError('Job source binding mismatch')
                source = own(root, job['source_directory'], 'snapshots')
                for name, expected_sha in job['source_files'].items():
                    target = own(source, source / name, '.')
                    if sha(target) != expected_sha:
                        raise ValueError('Frozen source changed')
            if hashlib.sha256(json.dumps(proposal['source_files'], sort_keys=True).encode()).hexdigest() != proposal['source_hash']:
                raise ValueError('Source aggregate hash mismatch')
            job_ids = sorted(j['job_id'] for j in jobs)
            statuses = {j: states.get(j, {'status': 'queued'})['status'] for j in job_ids}
            review_matches = [row for row in ledger if {b['job'] for b in row.get('result_bindings', [])} == set(job_ids)]
            if review_matches:
                if len(review_matches) != 1 or len(review_matches[0].get('result_bindings', [])) != len(job_ids) or any(b.get('source_hash') != proposal['source_hash'] for b in review_matches[0].get('result_bindings', [])):
                    raise ValueError('Review source binding mismatch or ambiguous root review')
                phase = 'reviewed'
            elif any(s in ('failed', 'cancelled') for s in statuses.values()):
                phase = 'execution_attention'
            elif all(s == 'completed' for s in statuses.values()):
                phase = 'await_root_review'
            elif any(s == 'running' for s in statuses.values()):
                phase = 'active'
            else:
                phase = 'queued'
            hypotheses = proposal.get('hypotheses') or [read(gate).get('causal_change', '')]
            if not any(hypotheses) and phase == 'reviewed':
                hypotheses = [read(gate).get('controls', '')]
            if not any(hypotheses):
                raise ValueError('Root causal hypothesis missing')
            parent = proposal.get('dream_parent_event', 'root')
            meta = {'id': ident, 'family': next(iter(families)), 'parent': parent,
                    'depth': proposal.get('dream_depth', 1), 'ordinal': proposal.get('dream_ordinal', int(proposal_sha[:12], 16)),
                    'hypotheses': hypotheses, 'source_hashes': [proposal['source_hash']],
                    'proposal_sha256': proposal_sha, 'root_review_sha256': proposal['root_review_sha256'],
                    'expected_folds': list(folds), 'exact_controls': sorted({c['exact_control'] for c in candidates}),
                    'job_ids': job_ids, 'job_contract_sha256': digest(jobs)}
            batches[ident] = {'meta': meta, 'phase': phase, 'statuses': statuses}
        except (ValueError, KeyError, TypeError, OSError) as exc:
            blocked.append({'id': ident, 'reason': str(exc), 'scientific_rejection': False})
    return batches, blocked

class Adapter:
    """Durable model selection across independent families; caller admits resources.

    No workers/results are read or launched. State is private to parallel_next.
    Pending exact controls/folds never expose numeric feedback.
    """
    def __init__(self, root, policy_path, expected_policy_sha256, state_name='STATE_V2.json'):
        self.root = Path(root).resolve()
        self.policy = Path(policy_path).resolve()
        self.policy_sha = expected_policy_sha256
        self.state_path = HERE / state_name
        if not self.state_path.resolve().is_relative_to(HERE):
            raise ValueError('Foreign adapter state')

    def tick(self, statuses, remaining_attempts, observed_ledger_count=None, external_pending_families=None):
        if sha(self.policy) != self.policy_sha:
            raise ValueError('Policy source changed; explicit model/root review required')
        if not isinstance(remaining_attempts, int) or isinstance(remaining_attempts, bool) or remaining_attempts < 0:
            raise ValueError('Invalid remaining family attempt budget')
        ledger = read(self.root / 'REVIEW_LEDGER.json', [])
        count = len(ledger) if observed_ledger_count is None else observed_ledger_count
        if not isinstance(count, int) or isinstance(count, bool) or count < 0 or count > len(ledger):
            raise ValueError('Invalid observed ledger prefix')
        ledger = ledger[:count]
        state = read(self.state_path, {'selected': {}, 'trace': [], 'ledger_hashes': []})
        hashes = [digest(row) for row in ledger]
        previous = state.get('ledger_hashes', [])
        if hashes[:len(previous)] != previous:
            raise ValueError('Observed ledger rewritten or prefix regressed')
        batches, blocked = catalog(self.root, ledger, statuses)
        selected = state.get('selected', {})
        if not isinstance(selected, dict):
            raise ValueError('V2 requires its own state; no implicit V1 migration')
        def finish(response):
            state['ledger_hashes'] = hashes
            state['last_response'] = response
            save(self.state_path, state)
            return copy.deepcopy(response)
        for ident, meta in list(selected.items()):
            batch = batches.get(ident)
            if batch is None or batch['meta'] != meta:
                return finish({'status': 'source_or_contract_attention', 'job_ids': [], 'blocked': blocked})
            if batch['phase'] == 'reviewed':
                del selected[ident]
        pending = [b for b in batches.values() if b['phase'] in ('active', 'await_root_review', 'execution_attention') or b['meta']['id'] in selected]
        active_families = {b['meta']['family'] for b in pending} | set(external_pending_families or [])
        pending_ids = {b['meta']['id'] for b in pending}
        # Only full exact bound root-reviewed aggregates enter the model prefix.
        completed_sets = {frozenset(b['meta']['job_ids']) for b in batches.values() if b['phase'] == 'reviewed'}
        safe_ledger = [row for row in ledger if row.get('result_bindings') and frozenset(v['job'] for v in row['result_bindings']) in completed_sets]
        prefix = observed_prefix(safe_ledger)
        for row in prefix:
            row['feedback'].update(family_complete=True, root_reviewed=True)
        observed = {'root'} | {row['id'] for row in prefix}
        eligible = []
        for b in batches.values():
            meta = b['meta']
            if b['phase'] == 'queued' and meta['id'] not in selected and meta['family'] not in active_families and meta['parent'] in observed and meta['parent'] not in pending_ids:
                eligible.append(dict(meta, source_gate_passed=True, independent_of_active=True))
        observation = {'prefix': prefix, 'eligible': eligible, 'remaining_attempts': remaining_attempts,
                       'active_families': sorted(active_families)}
        contract = load_contract(self.root)
        action = contract.invoke(contract.load_policy(self.policy), observation)
        if not isinstance(action, dict) or not isinstance(action.get('stop'), bool):
            raise ValueError('Invalid policy action')
        ids = action.get('select', [])
        if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids) or len(ids) != len(set(ids)):
            raise ValueError('Invalid selected family list')
        allowed = {e['id']: e for e in eligible}
        if action['stop'] and ids:
            raise ValueError('Stop cannot dispatch')
        if not set(ids) <= set(allowed) or len(ids) > remaining_attempts:
            raise ValueError('Policy selects ineligible families or exceeds family budget')
        if len({allowed[i]['family'] for i in ids}) != len(ids):
            raise ValueError('Same-family pending child or ancestor cannot run concurrently')
        state['trace'].append({'time': datetime.now(timezone.utc).isoformat(), 'policy_sha256': self.policy_sha,
                               'policy_source': self.policy.read_text('utf-8'), 'contract_sha256': sha(self.root / 'model_dream/replay.py'),
                               'observation': observation, 'input_sha256': digest(observation), 'action': action,
                               'eligible_contract_sha256': digest(eligible)})
        for ident in ids:
            selected[ident] = batches[ident]['meta']
        state['selected'] = selected
        jobs = sorted({j for ident in selected for j, status in batches[ident]['statuses'].items()
                       if status == 'queued' and batches[ident]['phase'] != 'execution_attention'})
        phases = {ident: batches[ident]['phase'] for ident in selected}
        response = {'status': 'model_review_required' if action['stop'] else ('dispatch_selected_families' if jobs else 'await_family_progress'),
                    'selected': sorted(selected), 'job_ids': jobs, 'family_phases': phases,
                    'contracts': [selected[i] for i in sorted(selected)], 'action': action, 'blocked': blocked,
                    'scientific_rejection': False}
        if action['stop']:
            response['proposer_instruction'] = 'Review durable decision and openly review a policy revision; no static override. Previously selected work remains authorized.'
        return finish(response)
