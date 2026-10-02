"""Bind completed native boost outcomes to actual artifacts and controls."""
import json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent
def main():
    if (ROOT/'REVIEW_29.json').exists():raise FileExistsError('Immutable review exists')
    ids=('E319_IronOrderedTrendRMSE','E320_IronPlainTrendControl','E321_IronOrderedTrendMAE','E322_TimeOrderedTrend','E323_IronOOFOrderedResidual')
    observed=[];lookup={};jobs=[];controls=[]
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            v,c,a,row=read(eid,fold);t=1 if eid.startswith('E322') else 0;e=v['selected_settings']['epochs']
            if not np.array_equal(a['pred'][:,1-t],a['parent'][:,1-t]):raise ValueError('Other target changed')
            if v['same_checkpoint_steps']:raise ValueError('Native boost has no PC steps')
            row['unchanged_target_bitwise_parent']=True;row['stages']={s:dict(count=len(c[s]),first=c[s][0],selected=c[s][min(e,len(c[s])-1)],last=c[s][-1]) for s in ('selection','refit')}
            d=a['pred'][:,t]-a['parent'][:,t];row['motion']=dict(mean=float(d.mean()),absolute=float(abs(d).mean()),std=float(d.std()),maximum=float(abs(d).max()))
            observed.append(row);jobs.append(v['job_id']);lookup[eid,fold]=(v,a)
    for fold in ('dev0','dev1','dev2'):
        for base in ids[1:3]:
            v,a=lookup[ids[0],fold];b,ba=lookup[base,fold];controls.append(dict(fold=fold,experiment=ids[0],**contrast(v,b,a,ba)))
    save(ROOT/'REVIEW_29.json',dict(time=datetime.now(timezone.utc).isoformat(),batch=29,status='COMPLETE:15/15 actual native CPU outcomes',observed=observed,exact_controls=controls,findings=[
        'Ordered Iron logRMSE loses matched W07 -.259053/-.285084/-.246005. Actual fit MAE15.65/16.23/16.21 versus query23.11/23.15/22.40kg; selected507/512/511 prefixes. The trend-to-tree fit gain is real but W07 has lower query error.',
        'Ordered versus same-trend Plain is mixed +.011605/-.053014/+.034860; versus logMAE +.040859/-.016761/+.064703. Plain fits harder (11.44-12.00kg) without consistent query gain; logMAE is not the exact physical metric. These controls do not prove Ordered useless or an unbiased composite.',
        'Time ordered trend also loses -.299464/-.285503/-.235294, actual fit4.30-4.39/query5.25-5.61s. Iron is unchanged, so this is not an Iron gain.',
        'Physical Iron OOF residual selects0/4/271 with deltas0/-.001497/-.050139; inner best on dev2 does not transfer to outer. No reliable candidate. No iteration/depth/rate/seed continuation of this recipe.',
        'Next change: preserve lawful current-fit learned W07 representations but replace each expert output learning with anchored physical LAD convex readout adaptation, compared with identical-basis squared-risk adaptation and frozen thirteen-expert subset. Independent per-expert heads and fixed median/mean aggregation isolate representation/risk/readout. OOF residual origin tests supervised corrections separately. This differs from prior globally pooled linear Gaussian evidence, local RBF posterior, and whole-network phase/SAM tuning.'
    ],LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,full_Dream_RSI_RRSI=False))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for j in jobs:
        if j not in ledger:ledger.append(j)
    save(ROOT/'reviewed_jobs.json',ledger);print(json.dumps(dict(reviewed=len(ledger),new=len(jobs),exact_controls=controls)))
if __name__=='__main__':main()
