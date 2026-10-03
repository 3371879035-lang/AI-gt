"""Stdlib search decisions over qualified metadata; never trains or reads labels.

Caller must supply the full effective scientific config, real training scope,
qualified measurements and independent consumed budget. Queue/monitor/critic
integration remains separate. Forecasts are ranked, never treated as results.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import sys
from typing import Any, Iterable, Mapping, Sequence


class PolicyInputError(ValueError):
    pass


def finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PolicyInputError(name + ' requires a genuine finite number')
    try:
        result = float(value)
    except (ValueError, OverflowError):
        raise PolicyInputError(name + ' is nonfinite') from None
    if not math.isfinite(result):
        raise PolicyInputError(name + ' is nonfinite')
    return result


def _names(values: Sequence[str], name: str) -> tuple[str, ...]:
    if not isinstance(values, (tuple, list)) or not values:
        raise PolicyInputError(name + ' requires an explicit nonempty sequence')
    if any(not isinstance(v, str) or not v for v in values) or len(set(values)) != len(values):
        raise PolicyInputError(name + ' requires unique nonempty strings')
    return tuple(values)


@dataclass(frozen=True)
class Objective:
    name: str
    direction: str
    unit: str
    required_trained_targets: tuple[str, ...]

    def __post_init__(self):
        if (not isinstance(self.name, str) or not self.name
                or not isinstance(self.unit, str) or not self.unit
                or self.direction not in ('minimize', 'maximize')):
            raise PolicyInputError('Explicit named objective/unit/minimize-or-maximize required')
        object.__setattr__(self, 'required_trained_targets',
                           _names(self.required_trained_targets, 'required trained targets'))

    def gain(self, value: float, reference: float) -> float:
        v, r = finite(value, 'observed value'), finite(reference, 'reference value')
        result = r - v if self.direction == 'minimize' else v - r
        return finite(result, 'gain')


def acquisition(mean: float, std: float, objective: Objective, beta: float) -> float:
    """Minimize uses minLCB; maximize uses maxUCB. No sign-inferred reward."""
    mu, sigma, b = finite(mean, 'forecast mean'), finite(std, 'forecast std'), finite(beta, 'beta')
    if sigma < 0 or b < 0:
        raise PolicyInputError('Forecast uncertainty and beta must be nonnegative')
    value = mu - b * sigma if objective.direction == 'minimize' else mu + b * sigma
    return finite(value, 'acquisition')


def _json_value(value: Any, path: str = 'full_config') -> Any:
    # Preserve ordered sequences, types and named feature identities. Do not
    # normalize Unicode, drop defaults/keys, collapse duplicates or stringify.
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        finite(value, path)
        return value
    if isinstance(value, float):
        finite(value, path)
        return value
    if isinstance(value, list):
        return [_json_value(v, path + '[]') for v in value]
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise PolicyInputError('Config object keys must be strings')
        return {k: _json_value(value[k], path + '.' + k) for k in sorted(value)}
    raise PolicyInputError(path + ' must be finite JSON data; no default=str fallback')


_COMMUTATIVE = frozenset(('product', 'sum', 'absolute_difference',
                          'squared_difference', 'euclidean_distance'))


def _edges(edges: Any, semantics: str) -> list[list[str]]:
    if not isinstance(edges, list):
        raise PolicyInputError('pair_edges must be an explicit topology list')
    normalized = []
    for edge in edges:
        if (not isinstance(edge, list) or len(edge) != 2
                or any(not isinstance(v, str) or not v for v in edge)):
            raise PolicyInputError('Each pair edge needs exactly two named endpoints')
        normalized.append(sorted(edge) if semantics == 'undirected' else list(edge))
    # Edge-list order is declared topology order, not execution order. Preserve
    # multiplicity: repeated pair modules can change a function.
    return sorted(normalized)


def canonical_genotype(recipe: Mapping[str, Any]) -> dict[str, Any]:
    """Identity for named topology + operation + ALL effective configuration.

    Schema explicitly declares pair_edges a topology multiset. Any sequential
    execution order belongs in full_config and is preserved. Only proven
    commutative operations allow undirected endpoint normalization; bivariate
    and attention branches must use directed endpoints unless modeled through
    a separately audited commutative operation. Caller instantiates the declared
    topology by named edges, rather than assigning semantics by list position.
    """
    if not isinstance(recipe, dict) or set(recipe) != {
            'operation', 'edge_semantics', 'pair_edges', 'full_config'}:
        raise PolicyInputError('Exact operation/edge_semantics/pair_edges/full_config schema required')
    operation, semantics = recipe['operation'], recipe['edge_semantics']
    if not isinstance(operation, str) or not operation or semantics not in ('directed', 'undirected'):
        raise PolicyInputError('Explicit operation and edge semantics required')
    if semantics == 'undirected' and operation not in _COMMUTATIVE:
        raise PolicyInputError('Unproven commutative operation cannot erase endpoint order')
    if not isinstance(recipe['full_config'], dict):
        raise PolicyInputError('Full effective configuration must be an object')
    config = _json_value(recipe['full_config'])
    edges = _edges(recipe['pair_edges'], semantics)
    if 'interaction_kind' in config and config['interaction_kind'] != operation:
        raise PolicyInputError('Declared operation disagrees with effective interaction_kind')
    if 'pair_names' in config:
        if config['pair_names'] is None:
            if edges:
                raise PolicyInputError('Nonempty topology contradicts effective pair_names=None')
        else:
            if _edges(config['pair_names'], semantics) != edges:
                raise PolicyInputError('Declared topology disagrees with effective pair_names')
            config['pair_names'] = copy.deepcopy(edges)
    return dict(schema='objective_search_genotype_v1', operation=operation,
                edge_semantics=semantics, pair_edges=edges, full_config=config)


def genotype_identity(recipe: Mapping[str, Any]) -> str:
    text = json.dumps(canonical_genotype(recipe), sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def rank_candidates(candidates: Sequence[Mapping[str, Any]], objective: Objective,
                    beta: float) -> list[dict[str, Any]]:
    if not candidates:
        raise PolicyInputError('Candidate metadata cannot be empty')
    ranked, identities = [], set()
    for item in candidates:
        if set(item) != {'recipe', 'mean', 'std'}:
            raise PolicyInputError('Candidate needs recipe/mean/std only')
        key = genotype_identity(item['recipe'])
        if key in identities:
            raise PolicyInputError('Duplicate exact genotype forecasts must be reconciled by caller')
        identities.add(key)
        ranked.append(dict(recipe_id=key, recipe=copy.deepcopy(item['recipe']),
                           acquisition=acquisition(item['mean'], item['std'], objective, beta),
                           forecast_mean=finite(item['mean'], 'mean'), forecast_std=finite(item['std'], 'std'),
                           forecast_only=True))
    ranked.sort(key=lambda r: ((r['acquisition'] if objective.direction == 'minimize'
                                else -r['acquisition']), r['recipe_id']))
    return ranked


@dataclass(frozen=True)
class Measurement:
    objective_name: str
    value: float
    unit: str
    evaluation_scope: str
    reference_id: str

    def __post_init__(self):
        if any(not isinstance(v, str) or not v for v in (
                self.objective_name, self.unit, self.evaluation_scope, self.reference_id)):
            raise PolicyInputError('Measurement needs exact objective/unit/scope/provenance strings')
        object.__setattr__(self, 'value', finite(self.value, 'measurement'))


@dataclass(frozen=True)
class Evidence:
    status: str
    trained_targets: tuple[str, ...]
    executed_training: bool
    qualified: bool
    measurement: Measurement | None

    def __post_init__(self):
        if self.status not in ('completed', 'implementation_failure', 'running',
                               'queued', 'resource_deferred', 'not_trained'):
            raise PolicyInputError('Unknown evidence status')
        if type(self.executed_training) is not bool or type(self.qualified) is not bool:
            raise PolicyInputError('Training/qualification receipts require actual booleans')
        if not isinstance(self.trained_targets, (tuple, list)):
            raise PolicyInputError('Explicit actual trained targets required')
        if self.trained_targets:
            object.__setattr__(self, 'trained_targets', _names(self.trained_targets, 'actual trained targets'))
        else:
            object.__setattr__(self, 'trained_targets', ())
        if self.measurement is not None and not isinstance(self.measurement, Measurement):
            raise PolicyInputError('Typed measurement required')


@dataclass(frozen=True)
class Budget:
    spent_units: int
    maximum_units: int
    budget_id: str
    unit: str = 'fit_calls'

    def __post_init__(self):
        if (type(self.spent_units) is not int or type(self.maximum_units) is not int
                or self.spent_units < 0 or self.maximum_units < 0
                or not isinstance(self.budget_id, str) or not self.budget_id
                or not isinstance(self.unit, str) or not self.unit):
            raise PolicyInputError('Explicit genuine nonnegative budget counters/id/unit required')

    @property
    def exhausted(self) -> bool:
        return self.spent_units >= self.maximum_units


@dataclass(frozen=True)
class RecipeDisable:
    recipe_id: str
    reason: str
    objective_name: str
    evaluation_scope: str

    def __post_init__(self):
        if (not isinstance(self.recipe_id, str) or len(self.recipe_id) != 64
                or any(c not in '0123456789abcdef' for c in self.recipe_id)):
            raise PolicyInputError('Disable identity must be the full exact genotype SHA256')


def is_recipe_disabled(recipe: Mapping[str, Any], disabled: Iterable[RecipeDisable]) -> bool:
    key = genotype_identity(recipe)
    entries = list(disabled)
    if any(not isinstance(entry, RecipeDisable) for entry in entries):
        raise PolicyInputError('Exact typed recipe disables only; family bans are unsupported')
    return any(entry.recipe_id == key for entry in entries)


def _reference_envelope(references: Mapping[str, Measurement], objective: Objective,
                        candidate: Measurement | None) -> Measurement:
    if not isinstance(references, dict) or not {'prior_best', 'strong_parent'}.issubset(references):
        raise PolicyInputError('Independent prior_best AND matched strong_parent references required')
    values = list(references.values())
    if any(not isinstance(m, Measurement) for m in values):
        raise PolicyInputError('Typed qualified reference measurements required')
    scope = values[0].evaluation_scope
    for m in values + ([] if candidate is None else [candidate]):
        if m.objective_name != objective.name or m.unit != objective.unit or m.evaluation_scope != scope:
            raise PolicyInputError('Objective/unit/evaluation scope mismatch; cannot compare')
    return sorted(values, key=lambda m: (m.value if objective.direction == 'minimize' else -m.value,
                                        m.reference_id))[0]


def continuation_decision(recipe: Mapping[str, Any], objective: Objective,
                          evidence: Evidence, references: Mapping[str, Measurement],
                          budget: Budget, *, minimum_gain: float = 0.0) -> dict[str, Any]:
    """Continuation needs qualified trained-target gain over strongest reference
    AND independent remaining budget. A failed implementation is not a negative
    science result. Stops disable an exact effective recipe, never a family.
    """
    key = genotype_identity(recipe)
    margin = finite(minimum_gain, 'predeclared minimum gain')
    if margin < 0:
        raise PolicyInputError('Gain margin cannot be negative')
    reference = _reference_envelope(references, objective, evidence.measurement)
    gain, scientific_negative, assessed = None, False, False
    if evidence.status == 'implementation_failure':
        action, outcome = 'HOLD_ENGINEERING_REPAIR', 'IMPLEMENTATION_FAILURE_NOT_SCIENCE'
    elif evidence.status in ('running', 'queued', 'resource_deferred'):
        action, outcome = 'WAIT_FOR_VALID_EVIDENCE', 'NOT_COMPLETED'
    elif (evidence.status == 'not_trained' or not evidence.executed_training
          or not set(objective.required_trained_targets).issubset(evidence.trained_targets)):
        action, outcome = 'HOLD_UNTRAINED_TARGET', 'TARGET_NOT_TRAINED_NOT_ASSESSED'
    elif not evidence.qualified:
        action, outcome = 'HOLD_UNQUALIFIED_EVIDENCE', 'INCOMPLETE_ENGINEERING_EVIDENCE'
    else:
        if evidence.status != 'completed' or evidence.measurement is None:
            raise PolicyInputError('Completed qualified target needs genuine measured result')
        assessed = True
        gain = objective.gain(evidence.measurement.value, reference.value)
        scientific_negative = gain <= margin
        action = 'STOP_RECIPE_NO_PRIOR_BEST_GAIN' if scientific_negative else 'CONTINUE_WITHIN_FIXED_BUDGET'
        outcome = 'NO_GAIN_OVER_STRONGEST_REFERENCE' if scientific_negative else 'QUALIFIED_GAIN'
    # An exhausted budget is independent of successful gain or any failure
    # classification. It never rewrites engineering/unknown outcomes as science.
    if budget.exhausted:
        action = 'STOP_BUDGET'
    disable = scientific_negative or budget.exhausted
    disabled = (RecipeDisable(key, 'BUDGET_EXHAUSTED' if budget.exhausted else
                              'NO_GAIN_OVER_STRONGEST_REFERENCE', objective.name,
                              reference.evaluation_scope) if disable else None)
    return dict(action=action, scientific_outcome=outcome, scientific_assessed=assessed,
                scientific_negative=scientific_negative, observed_gain=gain,
                reference=asdict(reference), minimum_gain=margin, recipe_id=key,
                disable_exact_recipe=disable, disable_family=False,
                disabled_recipe=None if disabled is None else asdict(disabled),
                budget=asdict(budget), budget_exhausted=budget.exhausted,
                continuation_allowed=(action == 'CONTINUE_WITHIN_FIXED_BUDGET'),
                actual_fit_dispatched=False)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('identity', 'rank', 'decide'))
    args = parser.parse_args(argv)
    payload = json.load(sys.stdin)
    if args.mode == 'identity':
        output = dict(recipe_id=genotype_identity(payload), canonical_genotype=canonical_genotype(payload))
    elif args.mode == 'rank':
        output = rank_candidates(payload['candidates'], Objective(**payload['objective']), payload['beta'])
    else:
        evidence = dict(payload['evidence'])
        if evidence.get('measurement') is not None:
            evidence['measurement'] = Measurement(**evidence['measurement'])
        output = continuation_decision(payload['recipe'], Objective(**payload['objective']),
                                       Evidence(**evidence),
                                       {k: Measurement(**v) for k, v in payload['references'].items()},
                                       Budget(**payload['budget']), minimum_gain=payload['minimum_gain'])
    json.dump(output, sys.stdout, ensure_ascii=False, allow_nan=False, indent=2)
    sys.stdout.write('\n')


if __name__ == '__main__':
    main()
