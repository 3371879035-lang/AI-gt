"""Bind the four already-read direct hard/frozen Time pilots, without polling."""
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
from controller import save
from review_expert_complete import read, contrast
from review_interaction_gp_partial import digest

ROOT = Path(__file__).resolve().parent
IDS = ('E372_HardAffineAll_Time', 'E373_FrozenAffineAll_Time')
SOURCE = '7e4e3177fde82b0c96e711701e00d456d7e1f4e70655f91dac860eadbd2c5292'


def main():
    dest = ROOT / 'REVIEW_41A.json'
    if dest.exists():
        raise FileExistsError('Immutable partial review already exists')
    rows, lookup, jobs, controls = [], {}, [], []
    for eid in IDS:
        for fold in ('dev0', 'dev1'):
            v, c, a, row = read(eid, fold)
            assert v['source_hash'] == SOURCE
            assert not v['outer_labels_used_for_selection']
            assert not v['official_scores_used_for_fit_calibration_or_reward']
            assert digest(Path(v['model_path'])) == v['model_sha256']
            np.testing.assert_allclose(
                np.abs(a['pred'] - a['truth']).sum(0) / np.abs(a['truth']).sum(0),
                [v['metrics']['wmape_iron'], v['metrics']['wmape_time']],
                rtol=0, atol=1e-14)
            assert np.array_equal(a['pred'][:, 0], a['parent'][:, 0])
            settings = v['selected_settings']
            assert settings['origin'] == 'direct' and settings['target'] == 'time'
            chosen = [q for q in c['selection'] if q['epoch'] == settings['epochs']]
            assert len(chosen) == 1
            row.update(
                Iron_bitwise_equal=True,
                model_sha256=v['model_sha256'],
                query_minus_fit_Time_MAE=v['metrics']['mae'][1] - v['train_metrics']['mae'][1],
                selected_selection_trace=chosen[0],
                traces={s:dict(first=c[s][:2], last=c[s][-2:]) for s in ('selection', 'refit')})
            rows.append(row)
            lookup[eid, fold] = v, c, a
            jobs.append(v['job_id'])
    for fold in ('dev0', 'dev1'):
        v, c, a = lookup[IDS[0], fold]
        b, bc, ba = lookup[IDS[1], fold]
        ca, cb = v['config'].copy(), b['config'].copy()
        ca.pop('routing', None)
        cb.pop('routing', None)
        assert ca == cb
        assert c['selection'][0] == bc['selection'][0]
        assert c['refit'][0] == bc['refit'][0]
        controls.append(dict(arm=IDS[0], fold=fold, **contrast(v, b, a, ba)))
    assert all(row['delta'] < 0 for row in rows)
    save(dest, dict(
        time=datetime.now(timezone.utc).isoformat(), batch=41,
        status='PARTIAL: four direct all-field Time pilots read; other sixteen arms not judged here',
        observed=rows, exact_controls=controls,
        findings=[
            'Hard all-field Time loses same-fold lawful W07 by -1.035404/-0.970740 local points. Its frozen-routing controls lose -1.566750/-1.642246. Hard routing improves those weak controls +0.531345/+0.671507; this is not a W07 or official gain.',
            'Joint routing really changes 18/15 refit split features, with threshold mean motion 0.270391/0.221695; frozen controls retain their split features and thresholds. Hard paths retain exactly one leaf per tree and mass error zero. Valid mechanism activation does not establish accuracy.',
            'Hard all-field Time fits 4.155211/3.959017 seconds but queries 7.511543/6.987960 seconds. Fit-local CART/ridge initialization starts at about 8.07/8.09 seconds. Further inner-selected gradient training improves fit and the weak frozen control, while a large fit/query gap and inadequate representation remain. Evidence does not isolate a unique causal defect or establish that every tree architecture fails.',
            'Inner selected epochs are 82/76 for hard and 11/4 for frozen. Epoch zero already fits current fit labels; it is not an untrained model or W07 identity. Outer query labels are used only for this recorded evaluation, never selection or refit. Both arms preserve Iron exactly.',
            'Retire unchanged all-field direct Time depth/count/ridge/surrogate-temperature/seed rotation. Already-frozen schema, soft-branch, lawful OOF-residual and independent Iron arms have different mechanisms or origins; they retain their research opportunity and must be read from their own evidence rather than inferred from this partial review.',
            'No prediction-coding steps in this batch. Straight-through gradients are declared biased backward surrogates, not true derivatives of hard routing. Reused development folds and this limited custom architecture are not untouched worlds, full GRANDE, full Dream-RSI/RRSI, arbitrary model-written code, or a submission candidate.'
        ], LOCAL_ONLY=True, reused_dev=True, no_untouched_confirmation=True,
        official_scores_used=False, remaining_arms_outcomes_not_inferred=True))
    ledger = json.loads((ROOT / 'reviewed_jobs.json').read_text('utf8'))
    for jid in jobs:
        if jid not in ledger:
            ledger.append(jid)
    save(ROOT / 'reviewed_jobs.json', ledger)
    print(json.dumps(dict(newly_reviewed=len(jobs), reviewed=len(ledger), controls=controls)))


if __name__ == '__main__':
    main()
