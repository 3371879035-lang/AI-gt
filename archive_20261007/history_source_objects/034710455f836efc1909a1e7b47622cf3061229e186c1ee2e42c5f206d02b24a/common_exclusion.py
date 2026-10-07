"""Proposal only: common-excluded physical HEAD tangent committee objective.

No loader or fitting entry point; no external/outer labels accepted. The three
teacher branches in each block MUST share the held exclusion. The old three
complementary teachers cannot satisfy this boundary.
"""
import torch


def validate_boundary(current_rows, outer_rows, held_rows, branches):
    current, outer, held = map(set, (current_rows, outer_rows, held_rows))
    if len(current) != len(current_rows) or len(held) != len(held_rows):
        raise ValueError('duplicate rows')
    if current & outer or not held or not held <= current or len(branches) != 3:
        raise ValueError('current/outer/held boundary')
    for branch in branches:
        # All target-dependent teacher operations must use this exact fit set.
        for key in ('teacher_fit_idx', 'preprocessing_fit_idx', 'shift_fit_idx'):
            rows = branch[key]
            if len(rows) != len(set(rows)) or set(rows) != current - held:
                raise ValueError('common exclusion: ' + key)
        if set(branch['teacher_hold_idx']) != held:
            raise ValueError('teacher held binding')
        if branch.get('query_labels_used', True):
            raise ValueError('teacher target leakage')
    return True


def physical_components(log_median, log_head_jvp, coefficients, fixed):
    """[row, branch, 19], [row, branch, 19, rank] -> physical mean/JVP.

    This is d(exp(log median))/dtheta, evaluated at frozen teacher parameters;
    beta changes physical tangent outputs additively, exactly as B16 does.
    Actual adapter must verify log_head_jvp against B16 physical member JVP.
    """
    if log_median.ndim != 3 or log_head_jvp.shape[:-1] != log_median.shape:
        raise ValueError('component shape')
    if log_median.shape[1:3] != (3, 19) or fixed.shape != log_median.shape[:2]:
        raise ValueError('three branches, full19')
    if coefficients.shape != (3, 19):
        raise ValueError('coefficient shape')
    values = log_median.exp() * coefficients.unsqueeze(0)
    anchor = fixed + values.sum(-1)
    tangent = (values.unsqueeze(-1) * log_head_jvp).sum(-2)
    return anchor, tangent


def serving_time(anchor, tangent, beta, rms, mean_time):
    if anchor.ndim != 2 or anchor.shape[1] != 3 or tangent.shape[:2] != anchor.shape:
        raise ValueError('serving shapes')
    if beta.shape != rms.shape or beta.shape != (3, tangent.shape[-1]) or (rms <= 0).any():
        raise ValueError('independent branch tangent coordinates')
    branch = anchor + mean_time * ((tangent / rms) * beta.unsqueeze(0)).sum(-1)
    result = branch.mean(1)
    if not torch.isfinite(result).all() or (branch <= 0).any():
        raise FloatingPointError('nonpositive physical serving')
    return result


def final_serving_risk(anchor, tangent, beta, rms, mean_time, held_time):
    prediction = serving_time(anchor, tangent, beta, rms, mean_time)
    if held_time.shape != prediction.shape or not torch.isfinite(held_time).all() or (held_time <= 0).any():
        raise ValueError('held labels')
    return (prediction - held_time).abs().sum() / held_time.sum()


def committee_design(tangent, rms, mean_time):
    """Exactly96 coordinates; physical output mean contributes factor1/3."""
    if tangent.shape[1:] != (3,32) or rms.shape != (3,32) or (rms <= 0).any():
        raise ValueError('rank32 per branch')
    return (mean_time * tangent / rms / 3).reshape(tangent.shape[0],96)


def normalized_lad_objective(anchor, tangent, beta, rms, mean_time, held_time, mode):
    """Same .003/3 sum||beta_w||² for joint and own contrast.

    own risk is mean of three branch WMAPEs; joint risk is WMAPE of output
    average. Both are normalized by the same C target sum and both penalties
    have identical coefficients for each branch. No 1/9 weakened joint penalty.
    """
    branch = anchor + mean_time*((tangent/rms)*beta.unsqueeze(0)).sum(-1)
    if mode == 'joint':
        risk = final_serving_risk(anchor,tangent,beta,rms,mean_time,held_time)
    elif mode == 'own':
        risk = (branch-held_time[:,None]).abs().sum()/held_time.sum()/3
    else:
        raise ValueError('joint/own only')
    return risk + .003/3 * beta.square().sum()
