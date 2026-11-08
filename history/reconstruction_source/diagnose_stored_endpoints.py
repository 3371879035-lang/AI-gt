"""Use recovered directions only to identify training configurations after fitting."""
import runtime
from runtime import X
from fast_trace_screen import geometry
from rng_state_recovery import verify
from pathlib import Path
import numpy as np
import json,joblib


if __name__=='__main__':
    root=Path('D:/AI钢铁/C17_rebuild');out=root/'endpoint_method_diagnosis_20261102'
    assert (out/'training_completed.json').exists()
    records=json.loads((out/'endpoint_configurations.json').read_text('utf-8'))
    states=np.load(out/'label_trained_endpoints.npz')
    # Reference directions are an offline comparison ruler. They are not
    # exported to the following configuration-only training replay.
    diagnostic=joblib.load(root/'csv_direction_recovery_20261102/model.joblib').cubic
    first=diagnostic.coordinates(X)@diagnostic.components[0][0]
    z,*_=geometry('native_response_time_iron')
    left,singular,right=np.linalg.svd(z,full_matrices=False)
    keep=singular>singular[0]*1e-12
    transform=singular[keep,None]*right[keep]
    target=left[:,keep].T@first
    span_error=float(np.max(np.abs(first-left[:,keep]@target)))
    target/=np.linalg.norm(target)
    predicted=states['vectors']@transform.T
    predicted/=np.linalg.norm(predicted,axis=1)[:,None]
    error=np.minimum(np.linalg.norm(predicted-target,axis=1),np.linalg.norm(predicted+target,axis=1))
    order=np.argsort(error)
    ranked=[dict(records[j],direction_distance=float(error[j]),
                 objective=float(states['objectives'][j]),iterations=int(states['iterations'][j])) for j in order]
    (out/'diagnostic_ranking.json').write_text(json.dumps(ranked[:256],indent=2),'utf-8')
    # Recompute exact matrix-gradient traces using labels, then export only
    # original algorithm settings and their resulting training trajectories.
    chosen=[verify(row) for row in ranked[:24]]
    (out/'completed.json').write_text(json.dumps(dict(exact_candidates=chosen,
        scope='CSV-derived endpoint used for method diagnosis, not optimization initialization or fitted weights'),indent=2),'utf-8')
    summary=dict(candidates=len(records),rank=len(target),
                 reference_projection_span_max_error=span_error,closest=ranked[:8])
    (out/'diagnostic_summary.json').write_text(json.dumps(summary,indent=2),'utf-8')
    print(json.dumps(summary,indent=2),flush=True)
