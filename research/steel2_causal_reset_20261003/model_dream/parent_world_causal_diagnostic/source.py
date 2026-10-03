"""Pure caller-supplied descriptive Time diagnostics. No IO, fitting or outer API.

Provenance assertions validate metadata consistency, not how a cache was built.
No output is a correction, significance test, causal estimate or score.
"""
from dataclasses import dataclass
from math import isfinite, fsum
from statistics import median


@dataclass(frozen=True)
class Block:
    query_ids: tuple
    fit_ids: tuple
    time_predictions: tuple
    calibration_fit_ids: tuple


@dataclass(frozen=True)
class World:
    name: str
    recipe_hash: str
    blocks: tuple


def _ids(values):
    ids = tuple(values)
    if not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('Unique nonnegative integer row identities required')
    return ids


def _values(values, ids):
    if set(values) != set(ids):
        raise ValueError('Exact permitted row coverage required')
    out = {i: float(values[i]) for i in ids}
    if any(not isfinite(v) or v <= 0 for v in out.values()):
        raise ValueError('Finite positive physical Time required')
    return out


def _world(world, expected_name, queries, fit_universe, oof):
    if world.name != expected_name or not isinstance(world.recipe_hash, str) or len(world.recipe_hash) != 64:
        raise ValueError('Named hash-bound parent world required')
    if any(c not in '0123456789abcdef' for c in world.recipe_hash):
        raise ValueError('SHA256 format')
    if len(world.blocks) != (3 if oof else 1):
        raise ValueError('Expected three OOF blocks or one full-A query block')
    predictions, origin = {}, {}
    allowed_queries, allowed_fit = set(queries), set(fit_universe)
    for ordinal, block in enumerate(world.blocks):
        q, f, cal = _ids(block.query_ids), _ids(block.fit_ids), _ids(block.calibration_fit_ids)
        if not set(q) <= allowed_queries or not set(f) <= allowed_fit or set(q) & set(f):
            raise ValueError('Parent query exclusion / permitted universe violated')
        if set(cal) != set(f):
            raise ValueError('Calibration must use exactly this parent fit scope')
        expected_fit = allowed_fit - set(q) if oof else allowed_fit
        if set(f) != expected_fit:
            raise ValueError('OOF complement or full-A fit membership mismatch')
        if len(block.time_predictions) != len(q):
            raise ValueError('Prediction alignment mismatch')
        for row, value in zip(q, block.time_predictions):
            value = float(value)
            if row in predictions or not isfinite(value) or value <= 0:
                raise ValueError('Duplicate/nonfinite/nonpositive cached prediction')
            predictions[row] = value
            origin[row] = (ordinal, len(f), len(set(f) & set(queries)))
    if set(predictions) != allowed_queries:
        raise ValueError('Exact world query coverage required')
    if oof:
        sizes = [len(b.query_ids) for b in world.blocks]
        if max(sizes) - min(sizes) > 1:
            raise ValueError('Declared balanced three-fold OOF topology mismatch')
    return predictions, origin


def _mean(values):
    return fsum(values) / len(values)


def _distribution(values):
    return dict(n=len(values), mean=_mean(values), median=median(values),
                mean_abs=_mean([abs(v) for v in values]),
                min=min(values), max=max(values),
                positive_fraction=sum(v > 0 for v in values) / len(values),
                zero_fraction=sum(v == 0 for v in values) / len(values))


def _residual_summary(ids, y, p):
    return dict(target_time=_distribution([y[i] for i in ids]),
                residual_y_minus_parent=_distribution([y[i] - p[i] for i in ids]))


def _paired(ids, y, p_left, p_right):
    # r_right - r_left = p_left - p_right, exactly before rounding.
    delta = [p_left[i] - p_right[i] for i in ids]
    flips = sum((y[i] - p_left[i]) * (y[i] - p_right[i]) < 0 for i in ids)
    return dict(n=len(ids), residual_right_minus_left=_distribution(delta),
                residual_sign_flip_fraction=flips / len(ids),
                left=_residual_summary(ids, y, p_left), right=_residual_summary(ids, y, p_right),
                same_rows=True, labels_cancel_in_residual_difference=True,
                causal_effect_of_size=False)


def _decompose(a, b, y, pa, pb, group):
    """Exact symmetric composition/within decomposition on common group support.

    Descriptive arithmetic only. Group weights do not train or alter a predictor.
    """
    ga = {group[i] for i in a}; gb = {group[i] for i in b}; common = sorted(ga & gb)
    aa = [i for i in a if group[i] in common]; bb = [i for i in b if group[i] in common]
    result = dict(common_groups=common, excluded_A_rows=len(a)-len(aa),
                  excluded_B_rows=len(b)-len(bb), scope='common_feature_group_support_only')
    if not common:
        return {**result, 'decomposition': None}
    terms = []
    for g in common:
        ia = [i for i in aa if group[i] == g]; ib = [i for i in bb if group[i] == g]
        wa, wb = len(ia)/len(aa), len(ib)/len(bb)
        ma = _mean([y[i]-pa[i] for i in ia]); mb = _mean([y[i]-pb[i] for i in ib])
        terms.append(dict(group=g, A_rows=len(ia), B_rows=len(ib), A_weight=wa, B_weight=wb,
                          A_residual_mean=ma, B_residual_mean=mb,
                          within_term=(wa+wb)*(mb-ma)/2,
                          composition_term=(wb-wa)*(ma+mb)/2))
    gap = _mean([y[i]-pb[i] for i in bb]) - _mean([y[i]-pa[i] for i in aa])
    within = fsum(t['within_term'] for t in terms); composition = fsum(t['composition_term'] for t in terms)
    return {**result, 'decomposition': dict(raw_restricted_mean_gap=gap,
             within_feature_group_term=within, composition_term=composition,
             arithmetic_identity_error=abs(gap-within-composition), groups=terms,
             within_term_still_contains_parent_world_and_unobserved_composition=True)}


def diagnose(*, a_ids, b_ids, tr_ids, y_a, y_b, y_tr,
             selection_train_oof, selection_valid_full_a, train_oof,
             feature_groups, grouping_declaration):
    """Only A/B/TR permitted; y_tr is legal own-refit target scope, never VA.

    feature_groups is one predeclared X-only nominal grouping per TR row. Caller
    must substantiate its declaration. No bins, groups or thresholds are learned.
    """
    a, b, tr = _ids(a_ids), _ids(b_ids), _ids(tr_ids)
    if len(tr) > 4096 or set(a) & set(b) or set(a) | set(b) != set(tr):
        raise ValueError('A disjoint B and exact TR union, <=4096 rows required')
    ya, yb, yt = _values(y_a, a), _values(y_b, b), _values(y_tr, tr)
    if any(yt[i] != v for i, v in {**ya, **yb}.items()):
        raise ValueError('Same-row label inconsistency')
    pa, oa = _world(selection_train_oof, 'selection_train_oof', a, a, True)
    pb, ob = _world(selection_valid_full_a, 'selection_valid_full_a', b, a, False)
    pt, ot = _world(train_oof, 'train_oof', tr, tr, True)
    if len({w.recipe_hash for w in (selection_train_oof, selection_valid_full_a, train_oof)}) != 1:
        raise ValueError('Matched parent recipe required')
    if set(feature_groups) != set(tr) or any(not isinstance(v, str) or not v for v in feature_groups.values()):
        raise ValueError('Exact TR coverage by string feature groups required')
    if not isinstance(grouping_declaration, str) or not grouping_declaration.strip():
        raise ValueError('Caller must declare X-only predetermined group definition')
    if len(set(feature_groups.values())) > 64:
        raise ValueError('Too many predeclared groups for bounded diagnostic')
    groups = sorted(set(feature_groups.values()))
    bridges = {}
    for subset, ids, pl in [('A', a, pa), ('B', b, pb)]:
        details = {g: _paired([i for i in ids if feature_groups[i] == g], yt, pl, pt)
                   for g in groups if any(feature_groups[i] == g for i in ids)}
        # Each stratum fixes both observed OOF parent memberships by block pair.
        strata = {}
        for i in ids:
            key = f'{(oa if subset == "A" else ob)[i][0]}:{ot[i][0]}'
            strata.setdefault(key, []).append(i)
        bridges[subset] = dict(all_rows=_paired(ids, yt, pl, pt), by_feature_group=details,
                              by_parent_block_pair={k: _paired(v, yt, pl, pt) for k,v in strata.items()})
    return dict(status='DESCRIPTIVE_CALLER_SUPPLIED_ONLY', new_fits=0,
                grouping_declaration=grouping_declaration,
                recipe_hash=selection_train_oof.recipe_hash,
                stage_origins={w.name: [{'block':j, 'query_rows':len(z.query_ids), 'fit_rows':len(z.fit_ids),
                                        'fit_A_rows':len(set(z.fit_ids)&set(a)),
                                        'fit_B_rows':len(set(z.fit_ids)&set(b))}
                                       for j,z in enumerate(w.blocks)]
                               for w in (selection_train_oof, selection_valid_full_a, train_oof)},
                paired_world_bridges=bridges,
                cross_population_residual_gap=_decompose(a,b,yt,pa,pb,feature_groups),
                limitations=['No causal effect or p-value', 'OOF errors dependent through overlapping fit sets',
                             'Size, fit composition, learned preprocessing and fit-only calibration vary together',
                             'Reused development exposure remains', 'Caller metadata is not independent cache certification',
                             'No outer labels, outer prediction world, checkpoint, scoring or correction output'])
