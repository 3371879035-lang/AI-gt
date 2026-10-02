from pathlib import Path
import json,sys
import numpy as np
root=Path(sys.argv[1]);reports=[]
here=Path(__file__).resolve().parent
session=json.loads((here/'SESSION.json').read_text())
arms=list(session['arms'])
for p in root.rglob('REPORT.json'):
    r=json.loads(p.read_text());r['artifact_path']=str(p.relative_to(root));reports.append(r)
by={};eligible=[]
for arm in arms:
    rows=[r for r in reports if r.get('arm')==arm and r.get('status')=='completed']
    if {r['fold'] for r in rows}!={'dev0','dev1'} or len(rows)!=2:
        by[arm]={'complete':False,'completed_folds':[r.get('fold') for r in rows]};continue
    def pooled(key):
        a=np.sum([r[key]['absolute_error_sum'] for r in rows],axis=0);b=np.sum([r[key]['label_sum'] for r in rows],axis=0)
        return float(max(0,100-50*np.sum(a/b)))
    cand,base=pooled('metrics'),pooled('parent_metrics')
    ok=all(r['delta']>0 and all(w.get('delta',r['delta'])>0 for w in r['workers']) for r in rows)
    by[arm]={'complete':True,'parent_score':base,'candidate_score':cand,'delta':cand-base,'fold_deltas':{r['fold']:r['delta'] for r in rows},'all_paired_seed_deltas_positive':ok}
    if ok:eligible.append(arm)
summary={'status':'completed' if len(reports)==2*len(arms) else 'incomplete','completed_reports':len(reports),'arms':by,'eligible_for_further_confirmation':eligible,'official_score_prediction':None,'new_submission_zip':False,'scope':'W07b-family nested proxy on reused historical development rows. Positive values are not independent generalization proof. An engineering failure is not a model-negative result.'}
(root/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
