"""Fail-closed experiment boundaries. Pure metadata; never reads labels/models."""
from __future__ import annotations
import hashlib
import json
import math


class BoundaryError(ValueError):
    pass


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def rows(values, role):
    values = list(values)
    if not values or any(type(v) is not int or v < 0 for v in values):
        raise BoundaryError(f'{role}: nonempty nonnegative integer rows required')
    if len(set(values)) != len(values):
        raise BoundaryError(f'{role}: duplicate rows')
    return set(values)


def row_hash(values):
    return canonical_hash(sorted(rows(values, 'row hash')))


def stage_boundary(stage):
    """Audit all label ancestors, not merely the direct teacher's holdout."""
    fit = rows(stage['fit_ids'], 'fit')
    query = rows(stage['query_ids'], 'query')
    if fit & query:
        raise BoundaryError('fit/query overlap')
    if rows(stage['normalizer_fit_ids'], 'normalizer') != fit:
        raise BoundaryError('normalizer must fit on exactly this stage FIT')
    if stage.get('worker_target_ids') is not None:
        if rows(stage['worker_target_ids'], 'worker targets') != fit:
            raise BoundaryError('query labels physically present in training capsule')
    teacher_nodes = stage.get('teacher_nodes', {})
    evidence = {}
    visiting = set()

    def visit(name):
        if name in visiting:
            raise BoundaryError('teacher dependency cycle')
        if name in evidence:
            return evidence[name]
        if name not in teacher_nodes:
            raise BoundaryError('missing teacher ancestor ' + name)
        visiting.add(name)
        node = teacher_nodes[name]
        seen = set()
        for key in ('fit_label_ids', 'calibration_label_ids', 'selection_label_ids'):
            seq = node.get(key, [])
            if seq:
                seen |= rows(seq, name + '/' + key)
        for ancestor in node.get('ancestors', []):
            seen |= visit(ancestor)
        if not seen <= fit:
            raise BoundaryError(name + ': ancestor used labels outside current FIT')
        visiting.remove(name)
        evidence[name] = seen
        return seen

    for use in stage.get('teacher_uses', []):
        output_rows = rows(use['output_ids'], 'teacher outputs')
        if not output_rows <= fit | query:
            raise BoundaryError('teacher outputs outside experiment rows')
        seen = visit(use['teacher'])
        if seen & query:
            raise BoundaryError('teacher indirectly saw current query labels')
        if use.get('row_excluded') and seen & output_rows:
            raise BoundaryError('claimed row exclusion does not hold')
    for name in teacher_nodes:
        visit(name)
    return {'status': 'METADATA_BOUNDARY_PASS', 'fit_hash': row_hash(fit),
            'query_hash': row_hash(query), 'teacher_count': len(evidence),
            'physical_capsule_attested': stage.get('worker_target_ids') is not None,
            'claim': 'Declared lineage verified; source and actual capsule hashes still required'}


MATCHED_KEYS = ('data_hash', 'fit_hash', 'query_hash', 'fold', 'units',
                'metric', 'parent_recipe_hash', 'parent_stage_hash')


def matched_comparison(control, treatment):
    for key in MATCHED_KEYS:
        if key not in control or key not in treatment or control[key] != treatment[key]:
            raise BoundaryError('unmatched comparison: ' + key)
    if control['units'] != {'Iron': 'ton', 'Time': 'minute'}:
        raise BoundaryError('native target units required')
    if control['metric'] not in ('MAE', 'WMAPE'):
        raise BoundaryError('unsupported or mixed metric')
    return {'status': 'MATCHED_COMPARISON_PASS', 'scope': 'LOCAL_ONLY'}


def service_graph(training_graph, serving_graph):
    """Graphs describe functions/recipes; fitted values and FIT size may change."""
    keys = ('source_graph_hash', 'member_roles', 'decoder', 'calibration_recipe',
            'input_fields', 'trained_targets', 'units')
    for key in keys:
        if key not in training_graph or training_graph[key] != serving_graph.get(key):
            raise BoundaryError('training/serving function mismatch: ' + key)
    if serving_graph.get('query_block_alignment', False):
        raise BoundaryError('query-dependent block alignment is not this frozen graph')
    return canonical_hash({k: serving_graph[k] for k in keys})


def classify_result(record):
    """An implementation error or untrained target never becomes science reward."""
    if record.get('implementation_error'):
        return 'IMPLEMENTATION_INVALID'
    if record.get('actual_fit_calls', 0) == 0:
        return 'NOT_RUN_RESOURCE_OR_SOURCE_ONLY'
    if not record.get('complete', False):
        return 'PARTIAL_NOT_FAMILY_REWARD'
    target = record['target']
    if target not in record.get('trained_targets', []):
        return 'TARGET_NOT_TRAINED'
    if not record.get('boundary_pass') or not record.get('matched_comparison_pass'):
        return 'COMPARISON_INVALID'
    value = record.get('delta_vs_parent')
    if type(value) not in (float, int) or not math.isfinite(value):
        raise BoundaryError('finite measured delta required')
    return 'VALID_LOCAL_GAIN' if value < 0 else 'VALID_LOCAL_NEGATIVE'


def submission_identity(zip_sha256, csv_sha256, graph_hash, receipt):
    for value in (zip_sha256, csv_sha256, graph_hash):
        if len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise BoundaryError('full SHA256 required')
    if receipt.get('package_sha256') != zip_sha256:
        raise BoundaryError('receipt is not bound to this package; answer_sha is not a prediction hash')
    if receipt.get('source') not in ('user_reported', 'official_export'):
        raise BoundaryError('receipt provenance required')
    score = receipt.get('score')
    if type(score) not in (float, int) or not math.isfinite(score):
        raise BoundaryError('finite archived score required')
    return {'package_sha256': zip_sha256, 'csv_sha256': csv_sha256,
            'graph_hash': graph_hash, 'score': score,
            'source': receipt['source'], 'use': 'ARCHIVE_ONLY_NOT_FIT_OR_POLICY_REWARD'}
