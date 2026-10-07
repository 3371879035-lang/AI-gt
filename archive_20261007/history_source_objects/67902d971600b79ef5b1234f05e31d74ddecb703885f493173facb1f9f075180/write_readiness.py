"""Aggregate causal rationale and prepared-state source binding only."""
import hashlib,json
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def main():
    s=read(ROOT/'SESSION.json');tests=read(ROOT/'TESTS.json');proto=read(ROOT/'PROTOCOL_TESTS.json');actual=read(ROOT/'ACTUAL_FIT_GATE.json')
    for n,h in s['sources'].items():
        if sha(ROOT/'snapshot'/n)!=h or sha(ROOT/n)!=h:raise ValueError('Prepared source changed')
    old=ROOT.parent/'history_mechanism';report=read(old/'REPORT.json')
    homology=[]
    for directory,name in [('role_origin_v36','role_model.py'),('disjoint_origin_v19','rule_model.py')]:
        base=Path('D:/AI+钢铁/research/bold_search_20261002')/directory;path=base/name
        if not path.exists():
            matches=list(base.glob('*model.py'));path=matches[0] if matches else None
        homology.append(dict(directory=str(base),source=str(path) if path else None,source_sha256=sha(path) if path else None))
    proposal=dict(created=datetime.now().astimezone().isoformat(),status='independently_prepared_frozen_not_started_by_subagent',
      cause_evidence=dict(previous_completed_phase=str(old),previous_REPORT_sha256=sha(old/'REPORT.json'),previous_independent_audit_sha256=sha(old/'AUDIT_COMPLETED.json'),
                          actual_legacy_absolute_aggregates=[a for a in report['aggregates'] if a['id']=='RFR_absolute'],
                          observation='All three completed legacy full-FIT-gradient lines showed large FIT/inner gaps and negative strong-parent outer differences. This motivates testing who estimates the current head, without changing width/ridge/seed/depth.'),
      hypothesis='Opposite-role fitted heads can give each row a different, row-excluding current-head functional gradient and change shared representation learning; no guaranteed improvement.',
      primary=[dict(title='Random Feature Representation Boosting',url='https://proceedings.mlr.press/v267/zozoulenko25a.html',role='functional feature-space gradient/ridge direction/line-search foundation'),
               dict(title='Functional Gradient Boosting based on Residual Network Perception',url='https://proceedings.mlr.press/v80/nitanda18a.html',role='sample-splitting motivation; theorem does not apply to repeatedly reused two roles')],
      homology_actual_sources=homology,
      homology_distinction='V36 has two separate role-only trained neural representations then frozen same/opposite-role head estimation. V19 has an A-generated rule dictionary and E-estimated absolute-loss coefficients. The new object is a shared recursive representation whose current partial functional gradient and convex directional risk use opposite-role heads.',
      mathematical_statement='Partial gradient with current convex head estimates frozen, not total derivative through head re-estimation. Frozen-head directional loss is convex and descends; re-estimated cross-risk is separately recorded and need not decrease.',
      role_isolation='Label-blind SHA256 real-ID split; each head and its target units use only its own role. Global FIT units weight the risk. All FIT labels can influence the shared representation; final deployment head uses fullFIT. Not end-to-end honesty or fresh-split generalization theorem.',
      finite_budget=dict(inner=6,blind_outer=6,mechanisms=2,three_development_folds=True,max_layers=64,width=64,random_features=128,seed=20261003,smooth_absolute_delta=.01,ridge=.0001,max_workers=1,one_thread_per_worker=True),
      source_sha256=s['sources'],controller_sha256=s['controller_sha256'],SESSION_sha256=sha(ROOT/'SESSION.json'),
      necessary_checks=dict(model_math_role=tests['checks_count'],protocol=proto['passed'],actual_FIT_short=actual['actual_FIT_short_checks']),
      limits=['Development/outer folds reused','Original689 confirmation remains absent','Official scores absent from fit/epoch/reward','No external data or pretrained weights','No GPU','No head label independence from representation history','Different selected depths are not pure same-depth causal contrasts','No new candidate ZIP or score claimed'],
      complete_export_interface='full_export.py requires source-bound completed own-inner depth, actual official FIT2754/query322 IDs, model source hashes, fixed-depth training, and two fresh-process deterministic CSV/ZIP inference.')
    write(ROOT/'PROPOSAL.json',proposal)
    write(ROOT/'READY.json',dict(prepared=True,source_and_snapshot_exact=True,not_launched_by_subagent=True,max_workers=1,CPU_start_at_most=92.,freeRAM_start_at_least_GiB=3.,
       model_sha256=s['sources']['rfr_model.py'],controller_sha256=s['controller_sha256'],session_sha256=sha(ROOT/'SESSION.json'),
       launch=[str(Path('D:/python/python.exe')),'-X','utf8','-B',str(ROOT/'controller.py'),'run'],
       root_controls_resources_and_start=True))
if __name__=='__main__':main()
