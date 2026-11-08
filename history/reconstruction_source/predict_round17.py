"""Load a fitted model and predict; no historical result file is an input."""
import runtime
from runtime import ROOT, XT, TEST
from pathlib import Path
import argparse
import joblib
import pandas as pd
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, default=ROOT/'model_forward_only/model.joblib')
    parser.add_argument('--output', type=Path, default=ROOT/'model_forward_only/result.csv')
    args = parser.parse_args()
    with threadpool_limits(1):
        prediction = joblib.load(args.model).predict(XT)
    pd.DataFrame(dict(sample_id=TEST.sample_id.to_numpy(),
                      pred_tap_iron=prediction[:, 0],
                      pred_tap_time_len=prediction[:, 1])).to_csv(
        args.output, index=False, float_format='%.10f', lineterminator='\n')
    print(f'Saved {len(prediction)} predictions to {args.output}')


if __name__ == '__main__':
    main()
