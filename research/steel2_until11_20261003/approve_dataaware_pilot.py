"""Approve the source-reviewed independent graph, preserving unknown benefit."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text('utf-8'))
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n','utf-8')

def main():
    p=ROOT/'reviews/B13_DATAAWARE_ROOT_ENGINEERING_REVIEW.json';r=read(p)
    assert r['module_sha256']=='a14bfd6d5581ec394a51491bda12e514ae0108455cde49c71cfb08695cb960f0'
    assert r['root_read_actual_new_and_historical_source'] and r['root_read_actual_worker_selection_refit_curves']
    r['status']='ROOT_APPROVED_FIXED_BUDGET_INDEPENDENT_GRAPH_NOT_YET_FROZEN'
    r['independent_source_review']=dict(agent='dataaware_independent_review',model='gpt-6.1-sol',
        mode='bounded read-only source review; no additional tests or training',blocking_findings=0,
        confirmed=['Selection uses internal targets; outer targets are absent in cold refit',
        'Fresh current-fit prep/target stats/initialization/optimizer with original256-clock selected stopping',
        'Target-specific RNG reset keeps Time independent of Iron trajectory length',
        'Identical graph/capacity/regularizers/random encoder and scale draws; dense initializer is the causal intervention',
        'Unclipped physical WMAPE training and declared current-fit range clipping in selection/serve',
        'Serialization retains serving states and uses eval-mode dropout'])
    r['formal_pilot_rationale']='Test the complete independent regularized feature-learning graph at its one predeclared256-cycle budget. This is not another TD-S run or a seed/lr/width search. The two-step smoke only establishes execution; full-budget fit and matched-parent generalization are unknown.'
    put(p,r)
    plan=read(ROOT/'RESEARCH_PLAN.json')
    plan['B13_boundary']=r['formal_pilot_rationale']+' Two independent target heads/networks/checkpoints, no parent prediction inputs. neutral/dataaware exact controls differ only dense initialization. No claim of complete RealMLP or Dream-RSI/RRSI reproduction.'
    plan['current_structural_depth']='All84 prior formal jobs reviewed, no new candidate. Independent data-aware complete graph passed root/source/7tests/4actual worker smoke/independent cold-load review; formal4 paired two-fold jobs are being frozen, full-budget effect unknown.'
    plan['latest_causal_followup']=dict(status='INDEPENDENT_DATAAWARE_COMPLETE_GRAPH_ROOT_APPROVED_FREEZE_NEXT',
        formal_training_started=False,root_review='reviews/B13_DATAAWARE_ROOT_ENGINEERING_REVIEW.json',
        modules=['dataaware_median_mlp.py'],prior_failed_recipes_retired=True,
        gpu_handoff='gpu_handoff/GPU_HANDOFF.md',gpu_execution=False)
    put(ROOT/'RESEARCH_PLAN.json',plan)
    print({'status':r['status'],'blocking_findings':0,'full_budget_benefit_unknown':True})

if __name__=='__main__':main()
