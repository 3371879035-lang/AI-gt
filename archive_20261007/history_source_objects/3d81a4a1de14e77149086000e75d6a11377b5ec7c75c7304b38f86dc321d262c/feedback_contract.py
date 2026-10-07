"""A closed, scalar-only contract for COMPLETED own-inner feedback.

Labels, row arrays, embeddings, model outputs and arbitrary extra fields cannot
cross this boundary. Checkpoint strings/hashes are references, never opened.
"""
import math
import re
from pathlib import PurePosixPath, PureWindowsPath

POINT_REQUIRED = {'step', 'score', 'paired_se', 'checkpoint_reference', 'checkpoint_sha256'}
POINT_OPTIONAL = {'conditional_se', 'FIT_local_score', 'segment_terminal', 'receipt_sha256'}
RECEIPT_REQUIRED = {'schema', 'source_freeze_sha256', 'execution_valid', 'own_inner_only',
                    'chain', 'scope', 'points', 'completed_updates', 'elapsed_seconds',
                    'controller_elapsed_seconds', 'worker_receipt_sha256'}
RECEIPT_OPTIONAL = {'integration_fixture_only', 'source_historical_receipt_sha256',
                    'source_historical_freeze_sha256', 'no_new_execution_or_model_score_claimed',
                    'aggregate_generator_sha256'}


def finite_scalar(value, name, minimum=None, maximum=None):
    assert type(value) in [int, float] and math.isfinite(value), name + ' must be a finite scalar number'
    assert minimum is None or value >= minimum, name + ' is below allowed minimum'
    assert maximum is None or value <= maximum, name + ' is above allowed maximum'
    return value


def nonnegative_int(value, name):
    assert type(value) is int and value >= 0, name + ' must be a nonnegative integer'
    return value


def hash_reference(value, name):
    assert type(value) is str and re.fullmatch('[0-9a-f]{64}', value), name + ' must be a SHA256 reference'
    return value


def checkpoint_reference(value):
    assert type(value) is str and 0 < len(value) <= 2048 and not any(c in value for c in ['\x00', '\n', '\r'])
    assert PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute(), 'Checkpoint must be an absolute path reference'
    assert PurePosixPath(value.replace('\\', '/')).suffix.lower() in ['.pt', '.pth', '.ckpt', '.safetensors'], 'Checkpoint reference has an unexpected artifact type'
    return value


def validate_point(point, target, validate_terminal=True):
    assert type(point) is dict
    assert POINT_REQUIRED <= set(point), 'Feedback point omits required scalar/checkpoint fields'
    assert set(point) <= POINT_REQUIRED | POINT_OPTIONAL, 'Feedback point has extra fields'
    nonnegative_int(point['step'], 'point.step')
    assert point['step'] <= target
    finite_scalar(point['score'], 'point.score', maximum=100.0)
    finite_scalar(point['paired_se'], 'point.paired_se', minimum=0.0)
    checkpoint_reference(point['checkpoint_reference'])
    hash_reference(point['checkpoint_sha256'], 'point.checkpoint_sha256')
    if 'conditional_se' in point:
        finite_scalar(point['conditional_se'], 'point.conditional_se', minimum=0.0)
    if 'FIT_local_score' in point:
        finite_scalar(point['FIT_local_score'], 'point.FIT_local_score', maximum=100.0)
    if 'receipt_sha256' in point:
        hash_reference(point['receipt_sha256'], 'point.receipt_sha256')
    if 'segment_terminal' in point:
        assert type(point['segment_terminal']) is bool
        assert not validate_terminal or point['segment_terminal'] == (point['step'] == target)


def validate_completed_receipt(receipt, expected_freeze_sha256, protocol,
                               expected_chain=None, expected_scope=None, start=None):
    assert type(receipt) is dict
    assert RECEIPT_REQUIRED <= set(receipt), 'Completed receipt omits required identity/scalar fields'
    assert set(receipt) <= RECEIPT_REQUIRED | RECEIPT_OPTIONAL, 'Completed receipt has extra fields'
    assert receipt['schema'] == 'local_own_inner_feedback_receipt_v1'
    assert receipt['execution_valid'] is True and receipt['own_inner_only'] is True
    hash_reference(receipt['source_freeze_sha256'], 'source_freeze_sha256')
    assert receipt['source_freeze_sha256'] == expected_freeze_sha256, 'Receipt source freeze differs'
    hash_reference(receipt['worker_receipt_sha256'], 'worker_receipt_sha256')
    scope, chain = receipt['scope'], receipt['chain']
    assert type(scope) is str and re.fullmatch('repeat_f[012]_inner', scope), 'Receipt is outside registered own-inner scopes'
    assert type(chain) is str and re.fullmatch(re.escape(scope) + '_[A-Za-z0-9][A-Za-z0-9_]{0,127}', chain), 'Invalid own-inner chain identity'
    assert expected_chain is None or chain == expected_chain, 'Receipt chain differs'
    assert expected_scope is None or scope == expected_scope, 'Receipt scope differs'
    target = nonnegative_int(receipt['completed_updates'], 'completed_updates')
    assert target in protocol['segment_targets'], 'Receipt target outside frozen protocol'
    duration = finite_scalar(receipt['elapsed_seconds'], 'elapsed_seconds', minimum=0.0)
    assert duration > 0
    finite_scalar(receipt['controller_elapsed_seconds'], 'controller_elapsed_seconds', minimum=duration)
    for name in ['source_historical_receipt_sha256', 'source_historical_freeze_sha256', 'aggregate_generator_sha256']:
        if name in receipt:
            hash_reference(receipt[name], name)
    for name in ['integration_fixture_only', 'no_new_execution_or_model_score_claimed']:
        if name in receipt:
            assert type(receipt[name]) is bool
    assert type(receipt['points']) is list and 0 < len(receipt['points']) <= len(protocol['checkpoint_steps'])
    for point in receipt['points']:
        validate_point(point, target)
    steps = [p['step'] for p in receipt['points']]
    assert steps == sorted(set(steps)) and steps[-1] == target
    assert all(s in protocol['checkpoint_steps'] for s in steps), 'Point outside frozen checkpoint schedule'
    if start is not None:
        nonnegative_int(start, 'initial completed updates')
        assert target > start
        expected_steps = [s for s in protocol['checkpoint_steps'] if start < s <= target or (start == 0 and s == 0)]
        assert steps == expected_steps, 'Completed segment did not deliver its exact frozen checkpoint prefix'
    return receipt
