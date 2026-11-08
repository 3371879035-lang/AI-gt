"""Fit candidates before a separate process compares predictions."""
import runtime
from runtime import ROOT, X, Y, load_base
from history_stationarity import StationaryLogCubic
from pathlib import Path
import argparse
import json
import joblib
import numpy as np
import time


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=float, nargs=3, default=[1., 0., 1.])
    parser.add_argument('--anchor', type=float, default=.01)
    parser.add_argument('--config', type=Path, default=ROOT/'round17_rebuild_config.json')
    parser.add_argument('--log-only', action='store_true')
    parser.add_argument('--norm-power', type=float, default=2.)
    parser.add_argument('--orthogonal-gradient', action='store_true')
    args = parser.parse_args()
    from rng_state_recovery import training_only
    training_only()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text('utf-8'))['cubic']
    base = load_base()
    start = time.time()
    from joint_log_cubic import JointLogCubic
    q = (JointLogCubic(**config) if args.log_only else StationaryLogCubic(
        stationarity_weights=args.weights, anchor=args.anchor, norm_power=args.norm_power,
        orthogonal_gradient=args.orthogonal_gradient, **config)).fit(
        X, np.log(Y[:, 1]/base.predict(X)[:, 1]), base.base.time, base.base.iron)
    joblib.dump(q, args.output/'cubic.joblib', compress=3)
    result = dict(seconds=time.time()-start, configuration=config, diagnostics=q.diagnostics)
    (args.output/'training.json').write_text(json.dumps(result, indent=2), 'utf-8')
    print(json.dumps(result, indent=2), flush=True)
