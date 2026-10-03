"""Read-only recorded-prefix budget replay; no counterfactual score claim."""
from pathlib import Path
import hashlib,json
from research_policy import continuation
ROOT=Path(__file__).resolve().parent
SOURCE=Path(r'D:\AI+钢铁\research\overnight_breakthrough_20261003\rank_geometry_recovery_v1\STATE.json')
def main():
    source_bytes=SOURCE.read_bytes();state=json.loads(source_bytes)
    records=[];dispatches=0;stopped=[]
    for i,e in enumerate(state['events']):
        if e.get('event')!='actual_geometry_rung_started': continue
        dispatches+=1;d=e['decision']
        if d.get('reason')=='uncertain_gain_one_finite_rung':
            row=dict(completed_steps=d['target_steps'],last_vs_prior_incumbent=d.get('vs_prior_best'))
            # Applied only where the historic decision had already passed its
            # observation grace; do not reinterpret unseen training outcomes.
            new=continuation(row,0)
            record=dict(event_index=i,job=e['job'],historic_reason=d['reason'],new_action=new,
                        known_prior_best_band=d.get('vs_prior_best'))
            records.append(record)
            if new=='stop_below_best': stopped.append(record)
    result=dict(status='RECORDED_PREFIX_RULE_REPLAY',source=str(SOURCE),source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        historic_dispatches=dispatches,historic_uncertain_continuations=len(records),
        known_below_best_continuations_rejected=len(stopped),
        no_model_training=True,no_label_or_prediction_arrays_read=True,
        limitation='Only actions on the observed prefix. Eliminating a real earlier dispatch changes later observations; no claim of score improvement, actual saved runtime, or policy superiority.',
        private_action_details=stopped)
    (ROOT/'reviews/EXTERNAL_BUDGET_REPLAY.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='private_action_details'},ensure_ascii=False))
if __name__=='__main__':main()
