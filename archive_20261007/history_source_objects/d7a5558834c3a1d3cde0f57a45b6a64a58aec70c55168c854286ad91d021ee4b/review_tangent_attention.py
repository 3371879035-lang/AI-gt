"""Finish batch38 without changing its earlier chronological MLP review."""
from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent

def main():
    out=ROOT/'REVIEW_38B.json'
    if out.exists():raise FileExistsError('Immutable review exists')
    rows=[];pairs=[];ids=[];lookup={}
    for eid in ['E359_TangentSpecialized_Attention','E360_TangentAttention_TaskOnly']:
        for f in ['dev0','dev1']:
            v,c,a,row=read(eid,f)
            assert np.allclose(np.abs(a['pred']-a['truth']).sum(0)/np.abs(a['truth']).sum(0),[v['metrics']['wmape_iron'],v['metrics']['wmape_time']],rtol=0,atol=1e-14)
            assert np.array_equal(a['pred'][:,0],a['parent'][:,0]) and v['outer_labels_used_for_selection'] is False
            row['Iron_bitwise_equal']=True
            row['query_minus_fit_Time_MAE']=v['metrics']['mae'][1]-v['train_metrics']['mae'][1]
            row['trace']={s:dict(first=c[s][:2],last=c[s][-3:]) for s in ['selection','refit']}
            rows.append(row);ids.append(v['job_id']);lookup[eid,f]=(v,c,a)
    for f in ['dev0','dev1']:
        v,c,a=lookup['E359_TangentSpecialized_Attention',f];b,bc,ba=lookup['E360_TangentAttention_TaskOnly',f]
        assert c['selection'][0]==bc['selection'][0] and c['refit'][0]==bc['refit'][0]
        pairs.append(dict(fold=f,**contrast(v,b,a,ba),
            selected_epochs=[v['selected_settings']['epochs'],b['selected_settings']['epochs']],
            initial_fit_attribution=c['refit'][0]['fit_attribution'],
            selected_fit_attribution=c['refit'][-1]['chosen_checkpoint_fit_attribution'],
            control_selected_fit_attribution=bc['refit'][-1]['chosen_checkpoint_fit_attribution']))
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),batch=38,
        status='COMPLETE with REVIEW_38A: remaining four Attention results read',observed=rows,exact_controls=pairs,
        findings=[
            'Specialized Attention loses task-only -1.813957/-1.799987 points and W07 -2.480071/-2.567839. Task-only Attention itself loses W07 -.666114/-.767852. No batch38 arm is a champion candidate.',
            'Specialized Attention chooses epoch2 on both folds: fit TimeMAE11.016/11.235s remains near initial fit-local ridge11.022/11.238s, with query11.246/11.049s. This is predominantly a task-learning failure, not good fit with overfit query.',
            'Refit Jacobian L1 .568/.552 to .073/.075 byepoch2 while headnorm stays.016/.017. Later inner curves still near11s, L1 about.018/.019 and cosine about.063. The zero-initialized task head initially prevents task gradients reaching encoder, while attribution penalty immediately updates encoder. Rapid sensitivity suppression versus task-only learned gradients2.439/2.525 supports a startup imbalance/collapse hypothesis; it is an inference, not a proved exclusive cause or an implementation-invalid run.',
            'Task-only Attention fits4.825/4.251s with query6.557/6.472s, distinct from the specialized collapse. Do not reject all Attention, chase the failed attribution weights/seeds, or present smaller Jacobians as learning new useful structure.',
            'Next different mechanism learns whole-field presence under physical task risk. Remove attribution/reconstruction gradients on the encoder and the ungated ridge bypass; expose stochastic structural choices to ordinary task learning. Learnable hard-concrete presence, frozen stochastic and fully-open controls isolate structural deletion/noise on MLP and Attention. Actual gates/fit/query must validate; no PC or L0 superiority claim before results.'
        ],LOCAL_ONLY=True,reused_dev=True,no_untouched_confirmation=True,official_scores_used=False))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in ids:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger);print(json.dumps(dict(newly_reviewed=len(ids),reviewed=len(ledger),controls=pairs)))

if __name__=='__main__':main()
