"""Compare saved fitted candidates after their training processes have exited."""
import runtime
from runtime import ROOT, XT, TEST
from pathlib import Path
import argparse
import json
import joblib
import numpy as np
import pandas as pd


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('candidates', nargs='+', type=Path)
    args = parser.parse_args()
    model = joblib.load(ROOT/'model/model.joblib')
    predictions = []
    for directory in args.candidates:
        model.cubic = joblib.load(directory/'cubic.joblib')
        prediction = model.predict(XT)
        frame = pd.DataFrame(dict(sample_id=TEST.sample_id.to_numpy(),
                                 pred_tap_iron=prediction[:, 0], pred_tap_time_len=prediction[:, 1]))
        frame.to_csv(directory/'result.csv', index=False, float_format='%.10f', lineterminator='\n')
        predictions.append((directory, frame, model.cubic.diagnostics))
    gold = pd.read_csv(ROOT/'reference_c17.csv')
    assert gold.sample_id.tolist() == TEST.sample_id.tolist()
    truth = gold.iloc[:, 1:].to_numpy()
    for directory, frame, diagnostics in predictions:
        # Compare the actual ten-decimal saved output.
        frame = pd.read_csv(directory/'result.csv')
        delta = frame.iloc[:, 1:].to_numpy()-truth
        report = dict(candidate=str(directory), optimizer_success=diagnostics['success'],
            mean_abs_iron_tons=float(np.abs(delta[:, 0]).mean()),
            max_abs_iron_tons=float(np.abs(delta[:, 0]).max()),
            mean_abs_time_seconds=float(60*np.abs(delta[:, 1]).mean()),
            max_abs_time_seconds=float(60*np.abs(delta[:, 1]).max()),
            rms_time_seconds=float(60*np.sqrt(np.mean(delta[:, 1]**2))),
            equal_10dp=[sum(f'{v:.10f}'==f'{t:.10f}' for v,t in zip(frame.iloc[:, j+1], truth[:, j])) for j in range(2)])
        comparison = pd.DataFrame(dict(sample_id=gold.sample_id,
            original_iron=truth[:, 0], predicted_iron=frame.iloc[:, 1], iron_difference=delta[:, 0],
            original_time=truth[:, 1], predicted_time=frame.iloc[:, 2], time_difference=delta[:, 1]))
        comparison.to_csv(directory/'comparison.csv', index=False)
        (directory/'comparison.json').write_text(json.dumps(report, indent=2), 'utf-8')
        print(json.dumps(report), flush=True)
