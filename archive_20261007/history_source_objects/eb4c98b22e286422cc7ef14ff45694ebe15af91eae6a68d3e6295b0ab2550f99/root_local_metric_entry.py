"""ROOT ONLY: score the fixed pair after root reads all six saved-state proofs.

This entry is prepared, never executed by the recovery subagent. It downloads
only own saved NPZ/FIT outputs, consumes the exact local f0 own-inner metric
packet locally, and never uploads truth or calls any model/optimizer.
"""
from __future__ import annotations
import argparse
import base64
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
sys.path.insert(0,str(TASK));sys.path.insert(0,str(HERE.parent/'cold_sam_v1'))
import runtime_common as c
from remote import run

def main():
    if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
    parser=argparse.ArgumentParser(description='Root-only fixed f0 scoring; no training or selection of best epoch')
    parser.add_argument('--root-review',required=True)
    parser.add_argument('--confirm-root-six-audit-review',required=True,action='store_true')
    parser.add_argument('--cache',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    review=Path(args.root_review).resolve();cache=Path(args.cache).resolve();output=Path(args.output).resolve()
    if not review.is_file() or not review.is_relative_to(TASK.parent):raise ValueError('Concrete root proof review must be in this authorized research task')
    if not cache.is_relative_to(HERE) or not output.is_relative_to(HERE):raise ValueError('Private scoring artifacts must stay in this owned recovery directory')
    if cache.exists() or output.exists():raise FileExistsError('Use new private scoring outputs, no metric overwrite')
    manifest=c.read(HERE/'FIXED_PAIRED_LOCAL_METRIC_INPUTS.json')
    if not manifest['all6_saved_audits_complete'] or manifest['scope']!='repeat_f0_inner' \
            or manifest['primary_step']!=1000 or manifest['secondary_step']!=500:
        raise ValueError('Fixed six-audit pairing is not ready')
    completion=c.read(HERE/'COMPLETED_DELIVERY.json')
    if completion['fixed_local_metric_inputs_sha256']!=c.sha(HERE/'FIXED_PAIRED_LOCAL_METRIC_INPUTS.json'):
        raise ValueError('Completed fixed input manifest changed')
    sources=[]
    for method,records in manifest['fixed_readouts'].items():
        if method not in ('rho0_doublepass','sam_rho005') or [r['step'] for r in records]!=[0,500,1000]:
            raise ValueError('Unexpected method/saved points')
        for r in records:
            for field,key,extension in [('prediction','prediction_sha256','npz'),('FIT_evaluation','FIT_evaluation_sha256','json')]:
                sources.append(dict(path=r[field],sha256=r[key],local=f'{method}_{r["step"]:06d}_{field}.{extension}'))
    script=f'''from pathlib import Path
import base64,hashlib,json
sources={sources!r}
result=[]
for record in sources:
 p=Path(record['path']);assert p.is_relative_to('/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1')
 b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==record['sha256']
 result.append(dict(local=record['local'],sha256=record['sha256'],base64=base64.b64encode(b).decode()))
print(json.dumps(result))
'''
    # Keep transported private predictions out of command output.
    with contextlib.redirect_stdout(io.StringIO()):
        payload=json.loads(run('/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -',script,timeout=30).decode('utf-8'))
    cache.mkdir()
    for record in payload:
        target=cache/record['local'];target.write_bytes(base64.b64decode(record['base64'],validate=True))
        if c.sha(target)!=record['sha256']:raise ValueError('Downloaded own output hash differs')
    import numpy as np
    scorer_path=TASK/'conditional_energy_v2/completed_curve_review.py'
    spec=importlib.util.spec_from_file_location('existing_frozen_pair_scorer',scorer_path)
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    truth_path=TASK/'metric_only/repeat_f0_inner.npz'
    with np.load(truth_path,allow_pickle=False) as truth:
        if set(truth.files)!={'query_ids','query_y'}:raise ValueError('Unexpected local f0 metric schema')
        ids=truth['query_ids'].copy();y=truth['query_y'].copy()
    if len(ids)!=368 or c.sha(truth_path) is None \
            or __import__('hashlib').sha256('\n'.join(str(v) for v in ids).encode()).hexdigest()!=manifest['query_IDs_sha256']:
        raise ValueError('Local truth is not the exact fixed query ID order')
    points={}
    for method,records in manifest['fixed_readouts'].items():
        points[method]=[]
        for r in records:
            path=cache/f'{method}_{r["step"]:06d}_prediction.npz'
            with np.load(path,allow_pickle=False) as pred:
                if set(pred.files)!={'ids','prediction'} or not np.array_equal(pred['ids'],ids):
                    raise ValueError('Saved prediction schema or query identity differs')
                prediction=pred['prediction'].copy()
            digest=__import__('hashlib').sha256(np.ascontiguousarray(prediction).tobytes()).hexdigest()
            if digest!=r['prediction_array_sha256']:raise ValueError('Saved audited prediction array differs')
            metric=scorer.dual_wmape(y,prediction)
            fit=c.read(cache/f'{method}_{r["step"]:06d}_FIT_evaluation.json')
            points[method].append(dict(step=r['step'],own_inner=metric,
                saved_FIT_wmape_by_target=fit['FIT_wmape_by_target'],
                saved_FIT_local_proxy_score=100-50*sum(fit['FIT_wmape_by_target']),
                prediction_sha256=r['prediction_sha256'],prediction_array_sha256=digest))
    paired=[]
    for left,right in zip(points['rho0_doublepass'],points['sam_rho005']):
        paired.append(dict(step=left['step'],SAM_minus_rho0_local_proxy_score=
            right['own_inner']['local_proxy_score']-left['own_inner']['local_proxy_score'],
            SAM_minus_rho0_wmape_by_target=(np.asarray(right['own_inner']['wmape_by_target'])-
                np.asarray(left['own_inner']['wmape_by_target'])).tolist()))
    p1000=paired[2]['SAM_minus_rho0_local_proxy_score'];p500=paired[1]['SAM_minus_rho0_local_proxy_score']
    stopped=p1000<=0 or p500<0
    result=dict(schema='ROOT_fixed_f0_SAM_local_metric_review_v1',status='local_only_fixed_endpoint_review',
        root_six_proof_review_path=str(review),root_six_proof_review_sha256=c.sha(review),
        entry_source_sha256=c.sha(__file__),existing_scorer_source_sha256=c.sha(scorer_path),
        fixed_manifest_sha256=c.sha(HERE/'FIXED_PAIRED_LOCAL_METRIC_INPUTS.json'),
        local_truth_sha256=c.sha(truth_path),truth_only_read_locally=True,truth_not_transferred=True,
        fixed_points=points,matched_pairs=paired,primary_step=1000,secondary_step=500,
        stop_fixed_protocol_by_prespecified_sign_rule=stopped,
        positive_both_is_weak_direction_only=not stopped,no_automatic_extension=True,
        repeated_own_inner_selection_bias=True,noise_not_calibrated=True,
        significance_convergence_or_official_gain_claimed=False,
        original_FIT_log_failure_cause_unknown=True,optimizer_updates=0,GPU_used=False)
    c.write(output,result)
    print(json.dumps(dict(output=str(output),paired=paired,stop_fixed_protocol=stopped,no_automatic_extension=True)))

if __name__=='__main__':main()
