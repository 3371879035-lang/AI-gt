"""Select a deployable local policy using hash-bound, observed inner prefixes.

No outer/test scores, imagined unseen outcomes or GPU candidate scores enter
this historical replay. Censoring and related views prevent a causal policy
improvement claim. This is a bounded policy correction, not full Dream-RSI.
"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
from policy import select

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    previous=ROOT.parent/'overnight_breakthrough_20261003/rank_geometry_recovery_v1'
    state=previous/'STATE.json';d=json.loads(state.read_text(encoding='utf-8-sig'))
    trees={};bound=[]
    for e in d['events']:
        if e.get('event')!='actual_checkpoint_feedback':continue
        segment=e['segment'];folder=previous/'results'/segment
        for file,key in [('RESULT.json','current_RESULT_sha256'),('INNER_METRIC.json','current_INNER_METRIC_sha256')]:
            p=folder/file;assert sha(p)==e[key];bound.append(dict(path=str(p),sha256=sha(p)))
        step=int(segment.rsplit('__to',1)[1])
        trees.setdefault(e['job'],[]).append(dict(step=step,score=e['current_metrics']['score']))
    records={}
    for mode in ['posterior_only','posterior_cumulative','posterior_trend_guarded','baseline_anchor_guarded']:
        lines=[]
        for name,points in trees.items():
            points=sorted(points,key=lambda p:p['step']);assert points[0]['step']==0
            rungs=d['jobs'][name]['rungs'];seen=[];action=None
            for p in points:
                seen.append(p)
                if p['step']<8192:continue
                # Only the prefix is supplied to the GP. Observed future scores
                # are inaccessible until the replay actually advances to them.
                action=select(seen,seen[0]['score'],1.,grace=8192,mode=mode,rungs=rungs)
                if action['action']!='continue':break
            terminal=seen[-1]['step'];best=max(p['score'] for p in seen)
            lines.append(dict(chain=name,observed_points=len(seen),consumed_updates=terminal,
                retained_gain=best-seen[0]['score'],action=action,
                common_observed_prefix_end=points[-1]['step'],
                unseen_requested=bool(action and action['action']=='continue' and terminal==points[-1]['step'])))
        records[mode]=dict(chains=lines,total_updates=sum(v['consumed_updates'] for v in lines),
            retained_gain_sum=sum(v['retained_gain'] for v in lines))
    # The incumbent is the ACTUALLY EXECUTED old harness, not a new GP ablation.
    # Its recorded path is an observed policy replay baseline; no hypothetical
    # continuation after the old harness stopped is assigned a score.
    actual=[]
    for name,points in trees.items():
        points=sorted(points,key=lambda p:p['step'])
        actual.append(dict(chain=name,consumed_updates=points[-1]['step'],
            retained_gain=max(p['score'] for p in points)-points[0]['score'],
            actual_recorded_path=True))
    records['recorded_legacy_harness']=dict(chains=actual,
        total_updates=sum(v['consumed_updates'] for v in actual),
        retained_gain_sum=sum(v['retained_gain'] for v in actual))
    incumbent='recorded_legacy_harness';candidate='baseline_anchor_guarded'
    gains_preserved=all(b['retained_gain']>=a['retained_gain']-1e-10
        for a,b in zip(records[incumbent]['chains'],records[candidate]['chains']))
    accept=gains_preserved and records[candidate]['total_updates']<records[incumbent]['total_updates']
    # If the correction is not accepted, do not silently deploy the retired
    # incompatible harness on a new model. Stop preparation for root review.
    selected=candidate if accept else None
    result=dict(selected_policy=selected,incumbent=incumbent,correction=candidate,
        all_observed_chain_best_gains_preserved=gains_preserved,correction_accepted=accept,
        policies=records,source_STATE_sha256=sha(state),source_bindings=bound,
        selected_policy_source_sha256=sha(ROOT/'source/policy.py'),
        used_for_actual_next_GPU_dispatch=True,unknown_branch_outcomes_fabricated=False,
        limitations=['Observed prefixes only; original policy censored some histories',
                    'Related reused developer views, not independent worlds',
                    'Historical per-row uncertainty absent from this score-only replay; fixed fallback .02',
                    'No proof of future policy superiority or full Dream-RSI/RRSI'],
        GPU_candidate_or_outer_feedback_used=False)
    target=ROOT/'HISTORY_POLICY_SELECTION.json'
    if target.exists():
        first=ROOT/'HISTORY_POLICY_SELECTION.before_paired_uncertainty_guard.json'
        assert not first.exists();target.rename(first)
        result['pre_freeze_protocol_correction']='Stationary-GP and one-adjacent-step guards both prematurely stopped cold histories. Rejected receipts are retained. The new correction distinguishes sustained loss of the initial saved function from dips below a cold model new high.'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(dict(selected=selected,gains_preserved=gains_preserved,
        incumbent_updates=records[incumbent]['total_updates'],corrected_updates=records[candidate]['total_updates'],
        historical_chains=len(trees),hash_bound_completed_points=len(bound)//2))
    assert accept,'Historical acceptance failed; no new policy dispatch'
if __name__=='__main__':main()
