"""Engineering retry of R25: same hypotheses, separately frozen repaired execution."""
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
sys.path.insert(0,str(HERE))
import trials_v2 as trials

def main():
    original=trials.read(HERE/'R25_SPEC.json')
    failures=[]
    for p in sorted((HERE/'runs/r25/jobs').glob('*/result.json')):
        r=trials.read(p)
        if r['status']!='failed':raise ValueError('Unexpected original outcome')
        failures.append(dict(path=str(p.relative_to(REPO)),sha256=trials.sha(p),
                             status=r['status'],error=r.get('error'),seconds=r['seconds']))
    if len(failures)!=6:raise ValueError('Original six engineering outcomes required')
    note=HERE/'R25_ENGINEERING_FAILURES.json'
    trials.write_new(note,dict(created_at=trials.now(),failures=failures,
      mechanism_evidence=False,policy_stall_evidence=False,
      causes=['PyTorch virtual module filenames misclassified as local source',
              'Combined train/evaluation query batching changes float32 baseline arithmetic'],
      repair='Narrow virtual-module exception; separate fixed-seed eval-only and train-only baseline fitting. Strict tolerance unchanged.'))
    proposal=trials.read(HERE/'R25_PROPOSAL.json')
    proposal.update(created_at=trials.now(),engineering_retry_of='r25',scientific_hypotheses_changed=False)
    proposal['feedback_inputs'][str(note.relative_to(REPO))]=trials.sha(note)
    pp=HERE/'R25B_PROPOSAL.json';trials.write_new(pp,proposal)
    decision=trials.read(HERE/'R25_POLICY_SELECTION.json')
    decision.update(engineering_retry_of='r25',note='Same scientific allocation; engineering failures do not update mechanism evidence or search policy.')
    po=HERE/'R25B_POLICY_SELECTION.json';trials.write_new(po,decision)
    selection=trials.read(HERE/'R25_SELECTION.json')
    selection.update(policy_output_path=str(po.relative_to(REPO)),policy_output_sha256=trials.sha(po))
    sp=HERE/'R25B_SELECTION.json';trials.write_new(sp,selection)
    for job in original['jobs']:
        job['module_path']=job['module_path'].replace('joint_residual.py','joint_residual_v2.py')
        job['source_paths']=[p.replace('joint_residual.py','joint_residual_v2.py') for p in job['source_paths']]
    original.update(id='r25b',output_dir=str((HERE/'runs/r25b').relative_to(REPO)),
      proposal_path=str(pp.relative_to(REPO)),selection_path=str(sp.relative_to(REPO)),prior_fit_jobs=6)
    spec=HERE/'R25B_SPEC.json';trials.write_new(spec,original)
    manifest=trials.freeze(spec)
    print(json.dumps(dict(run=manifest['spec']['output_dir'],selected=manifest['selected_job_ids'])))

if __name__=='__main__':main()
