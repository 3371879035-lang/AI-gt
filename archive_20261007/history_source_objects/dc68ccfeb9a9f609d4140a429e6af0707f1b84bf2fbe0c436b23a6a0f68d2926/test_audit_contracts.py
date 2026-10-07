"""Independent light checks for allocation and saved-score evidence."""
import copy
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import engine
import run


def _program(island, family, i, imported=False):
    recipe = dict(family=family, target='raw', representation='standard', depth=0,
                  width=64, epochs=120, ridge=1., mix=(.15, .25, .5, 1., 1.5)[i % 5],
                  target_scope='time' if island == 'time_reboot' else 'iron' if island == 'exploitation' else 'both')
    return dict(program_id=f'p-{i}', island=island, recipe=recipe, fingerprint=engine.fingerprint(recipe),
                operations=[{'op':'IMPORT_AGENT_PROPOSAL'}] if imported else [], parent_id=None,
                depth=0, objective='delta_score', faithful_agent_founder=False)


def test_family_diversity_cap_preserves_feasible_history_teacher_slot():
    # A feasible assignment has local+residual in first two islands, leaving
    # the mandatory history teacher its second residual-family slot.
    population = [_program('exploitation', 'residual_mlp', 0, True),
                  _program('exploitation', 'local_ridge', 1),
                  _program('time_reboot', 'residual_mlp', 2, True),
                  _program('time_reboot', 'rff_ridge', 3),
                  _program('fresh_origin', 'resmlp', 4),
                  _program('representation', 'rff_ridge', 5),
                  _program('history_teacher', 'residual_mlp', 6),
                  _program('revival', 'resmlp', 7)]
    selected = engine.select_jobs(population, [], round_index=2, count=6)
    assert {p['island'] for p in selected} == set(engine.ISLANDS)
    assert max(sum(p['recipe']['family'] == family for p in selected) for family in engine.FAMILIES) <= 2


def test_saved_completed_development_scores_recompute_from_predictions():
    out = HERE / 'runs' / 'cpu_v2_01'
    if not (out / 'REAL_HISTORY.json').exists():
        import pytest
        pytest.skip('Run evidence not available in this checkout')
    data = run.read_train(run.CHAMPION / 'data')
    history = run.read(out / 'REAL_HISTORY.json')
    for node in history:
        if node['status'] != 'completed':
            continue
        ys, bases, mapped, raw = [], [], [], []
        for fold in node['folds']:
            name = fold['fold']
            baseline = np.load(out / 'baseline' / (name + '.npz'))
            prediction = np.load(out / 'jobs' / node['id'] / (name + '.npz'))
            np.testing.assert_array_equal(prediction['valid'], baseline['valid'])
            y = data.iloc[prediction['valid']][run.TARGETS].to_numpy(float)
            np.testing.assert_allclose(prediction['pred'], run.map_prediction(baseline['pred'], prediction['raw'], node['recipe']), rtol=0, atol=1e-12)
            score, metrics = run.delta(y, baseline['pred'], prediction['pred'])
            for k in score:
                np.testing.assert_allclose(score[k], fold['outcome'][k], atol=1e-12)
            ys.append(y); bases.append(baseline['pred']); mapped.append(prediction['pred']); raw.append(prediction['raw'])
        score, _ = run.delta(np.concatenate(ys), np.concatenate(bases), np.concatenate(mapped))
        raw_score, _ = run.delta(np.concatenate(ys), np.concatenate(bases), np.concatenate(raw))
        for k in score:
            np.testing.assert_allclose(score[k], node['outcome'][k], atol=1e-12)
            np.testing.assert_allclose(raw_score[k], node['raw_outcome'][k], atol=1e-12)
