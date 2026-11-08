"""Fit R17 modules on training labels and save the model before inference.

The saved R16 is reused. Configuration selection previously used comparisons
with the historical prediction file; this is not a claim of independent
historical model selection. No CSV-recovered directions are loaded here.
"""
import runtime
from runtime import ROOT, X, Y, CTX, load_base
from rebuilt_modules import RebuiltC17
from pathlib import Path
import argparse
import json
import joblib
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'model_forward_only')
    args = parser.parse_args()
    config = json.loads((ROOT/'round17_rebuild_config.json').read_text('utf-8'))
    with threadpool_limits(1):
        model = RebuiltC17().fit(X, Y, CTX, load_base(), config)
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output/'model.joblib', compress=3)
    print(json.dumps(dict(training_rows=len(Y), saved_R16_used=True,
                         model_path=str(args.output/'model.joblib'),
                         cubic_optimizer=model.cubic.diagnostics), indent=2))


if __name__ == '__main__':
    main()
