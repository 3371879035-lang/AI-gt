"""Refit all three R17 modules on labels, retaining the original saved R16."""
import runtime
from runtime import ROOT, X, Y, CTX, load_base
from rebuilt_modules import RebuiltC17, GroupedLattice
from layout_curvature import LayoutCurvature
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
    parser.add_argument('--config', type=Path, default=ROOT/'round17_rebuild_config.json')
    args = parser.parse_args()
    config = json.loads(args.config.read_text('utf-8'))
    config['stationarity'] = dict(stationarity_weights=[3., 1., 1.], anchor=.01, norm_power=2.)
    start = time.time()
    model = RebuiltC17()
    model.base = load_base()
    model.time = model.base.base.time
    p = model.base.predict(X)
    p8 = model.base.base.base.r12.base.base.predict(X)
    model.group = GroupedLattice(**config['group']).fit(X, Y, CTX, model.time)
    curvature_config = dict(config['curvature']); curvature_config.pop('family')
    model.curvature = LayoutCurvature(**curvature_config).fit(
        X, Y, CTX, model.base.base.iron, p8, model.time)
    model.cubic = StationaryLogCubic(**config['cubic'], **config['stationarity']).fit(
        X, np.log(Y[:, 1]/p[:, 1]), model.time, model.base.base.iron)
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output/'model.joblib', compress=3)
    record = dict(training_rows=len(Y), saved_R16_used=True, R17_modules_refitted=3,
                  seconds=time.time()-start, configuration=config,
                  group=model.group.diagnostics, curvature=model.curvature.diagnostics,
                  cubic=model.cubic.diagnostics)
    (args.output/'training.json').write_text(json.dumps(record, indent=2), 'utf-8')
    print(json.dumps(dict(seconds=record['seconds'], cubic=record['cubic']), indent=2), flush=True)
