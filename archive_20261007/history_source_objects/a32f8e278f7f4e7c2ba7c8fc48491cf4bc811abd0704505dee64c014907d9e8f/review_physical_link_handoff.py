"""Bind one future source hypothesis; no new implementation or training."""
from pathlib import Path
import json,hashlib
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
P=ROOT/'line_mechanism/constructive_polynomial/PHYSICAL_LINK_NEXT_PROPOSAL.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    r=json.loads(P.read_text('utf-8'))
    assert r['status']=='FUTURE_SOURCE_PROPOSAL_ONLY_NO_NEW_START' and not r['implementation_done']
    for e in r['source_bindings']:assert sha(e['path'])==e['sha256']
    for e in r['completed_evidence']:
        for name in ('result','job','curves'):assert sha(e[name+'_path'])==e[name+'_sha256']
        actual=json.loads(Path(e['result_path']).read_text('utf-8'))
        assert actual['train_metrics']['mae'][1]==e['fit_time_mae'] and actual['metrics']['mae'][1]==e['outer_time_mae']
    gate=dict(status='ROOT_READ_FUTURE_PHYSICAL_LINK_HYPOTHESIS_NO_IMPLEMENTATION_OR_TRAINING',
        time=datetime.now(timezone.utc).isoformat(),proposal_sha256=sha(P),
        limitations=['Bounded source-history audit, not proof all historical cells absent.',
          'Log/ratio/exp functions and log neural cascade are already covered; log transform not new.',
          'Same augmented raw/log inputs required in both new response-link arms; B17 raw reference is separate.',
          'Fixed 8/4/ridge controls; decoded physical MAE for graph progress; no gain assumed.',
          'No new training started from this proposal; authorization expires11.'],new_candidate=False)
    (ROOT/'reviews/PHYSICAL_LINK_HANDOFF_ROOT_REVIEW.json').write_text(json.dumps(gate,indent=2)+'\n','utf-8')
    p=ROOT/'RESEARCH_PLAN.json';plan=json.loads(p.read_text('utf-8'))
    plan['latest_causal_followup'].update(status='FINAL_HANDOFF_HYPOTHESIS_SOURCE_ONLY_NO_NEW_TRAINING',
        proposal_path=str(P),proposal_sha256=sha(P),hypothesis='Matched raw+log covariates, physical versus log-Time link in selected recursive quadratic DAG; not novelty of log itself')
    p.write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n','utf-8')
    print(json.dumps(dict(status=gate['status'],proposal=gate['proposal_sha256'])))
if __name__=='__main__':main()
