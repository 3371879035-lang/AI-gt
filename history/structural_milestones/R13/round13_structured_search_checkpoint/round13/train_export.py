"""Rebuild the frozen round-13 predictor and export the 548 research predictions."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import sys, argparse, io, json, hashlib, time
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
sys.path.insert(0, str(WORK / 'round10'))
sys.path.insert(0, str(ROOT / 'generator'))
from env10 import BASE, FEATURES, load_data, Round8Regressor
from candidate10 import LatentOnlyRegressor
from mixed_generator_model import MixedGeneratorCorrection


def build_prior(rebuild=False):
    cached = WORK / 'round10/models/round10_latent_model.joblib'
    if cached.exists() and not rebuild:
        return joblib.load(cached), 'existing_R10_model'
    offset = np.load(BASE / 'round8/results/round8_final_oof.npz')['3fold_20261031_round8']
    train = load_data()
    X = train[FEATURES]
    y = train[['tap_iron', 'tap_time_len']].to_numpy()
    prior = LatentOnlyRegressor().fit(X, y, base=Round8Regressor().fit(X, y), inner_offset=offset)
    return prior, 'rebuilt_R8_and_R10_from_bundled_data'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predict-only', action='store_true')
    parser.add_argument('--rebuild-base', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/round13_research_predictions.csv')
    args = parser.parse_args()
    started = time.perf_counter()
    (ROOT / 'models').mkdir(exist_ok=True)
    (ROOT / 'results').mkdir(exist_ok=True)
    train, test = load_data(), load_data('test')
    X, Xt = train[FEATURES], test[FEATURES]
    y = train[['tap_iron', 'tap_time_len']].to_numpy()
    prior, base_source = build_prior(args.rebuild_base)
    model_path = ROOT / 'models/round13_correction.joblib'
    if args.predict_only:
        correction = joblib.load(model_path)
    else:
        context = pd.concat([X, Xt], ignore_index=True)
        correction = MixedGeneratorCorrection().fit(X, y, baseline=prior.base, context=context)
        buffer = io.BytesIO()
        joblib.dump(correction, buffer, compress=3)
        temporary = model_path.with_suffix('.tmp')
        temporary.write_bytes(buffer.getvalue())
        temporary.replace(model_path)
    prediction = correction.predict(Xt, prior=prior)
    frame = pd.DataFrame({
        'sample_id': test.sample_id.to_numpy(),
        'pred_tap_iron': prediction[:, 0],
        'pred_tap_time_len': prediction[:, 1],
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False, float_format='%.10f')
    report = {
        'training_rows': len(train), 'prediction_rows': len(frame),
        'columns': frame.columns.tolist(), 'base_source': base_source,
        'finite': bool(np.isfinite(prediction).all()),
        'nonnegative': bool((prediction >= 0).all()),
        'sample_ids_match_source_order': bool(np.array_equal(frame.sample_id, test.sample_id)),
        'sample_ids_unique': bool(frame.sample_id.is_unique),
        'context_rows': correction.context_rows,
        'sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
        'correction_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
        'seconds': time.perf_counter() - started,
        'iron_diagnostics': correction.iron.diagnostics,
        'time_diagnostics': correction.time.diagnostics,
        'config': json.loads((ROOT / 'generator/frozen_candidate.json').read_text()),
        'composition': 'R10 latent-only prior + mixed generator delta; R12 scale correction is replaced.',
        'official_score': None, 'submitted': False,
        'status': 'Research candidate; local 3-fold and 5-fold means remain below 96.45.',
    }
    if not args.predict_only:
        (ROOT / 'results/export_verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ('iron_diagnostics', 'time_diagnostics', 'config')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
