"""Source/history aggregate evidence assembly; no model, label or GPU import."""
import hashlib
import argparse
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
GPU=HERE.parent
BOLD=GPU.parent/'bold_search_20261002'
OVERNIGHT=GPU.parent/'overnight_breakthrough_20261003'
CLOUD=Path('C:/Users/huani/Desktop/AI+钢铁云/02_研究工程/cloud_steel_high_upside_20261001')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def reference(p):return {'path':str(p),'sha256':sha(p)}
def write(p,v):
    with Path(p).open('x',encoding='utf-8') as f:
        f.write(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--capsules',default='private_capsules_v1')
    parser.add_argument('--suffix',default='');args=parser.parse_args()
    closed=GPU/'conditional_energy_v2/reviews/ROOT_CONDITIONAL_ENERGY_BATCH_CLOSED.json'
    curves=read(closed)['nine_complete_curves']
    prepared=read(HERE/args.capsules/'PREPARED.json')
    source_files=['source/__init__.py','source/packet_contract.py','source/model.py','source/engine.py',
                  'research_worker.py','cuda_contract_gate.py']
    source_hashes={p:sha(HERE/p) for p in source_files}
    ev={
      'schema':'model_dream_evidence_and_selection_v1','status':'implemented_CPU_checked_preparing_root_review',
      'research_updates':0,'GPU_engineering_updates':0,'remote_launch_performed':False,
      'primary_sources':[
        {'paper':'https://proceedings.iclr.cc/paper_files/paper/2025/file/ecd294194d5155432aab533f7ce0f6fe-Paper-Conference.pdf',
         'author_repository':'https://github.com/LAMDA-Tabular/TALENT',
         'actual_author_code_read':'https://raw.githubusercontent.com/LAMDA-Tabular/TALENT/main/TALENT/model/models/modernNCA.py',
         'code_lines':'20-55 architecture; 60-104 literal regression/SNS/Euclidean rule',
         'meaning':'Author-guided cold MLP/PLR/BN metric start, not local performance evidence or exact benchmark reproduction'},
        {'paper':'https://arxiv.org/abs/2410.24210','author_repository':'https://github.com/yandex-research/tabm',
         'actual_author_code_read':'https://raw.githubusercontent.com/yandex-research/tabm/main/tabm.py',
         'meaning':'Known efficient member ensemble; preserve established direction, not claim novelty'},
        {'paper':'https://arxiv.org/abs/2002.07971','author_repository':'https://github.com/sbadirli/GrowNet',
         'meaning':'Rejected as a new direction because actual local GrowNet stagewise/corrective source and training already exist'},
        {'paper':'https://proceedings.mlr.press/v306/gorishniy26a.html','author_repository':'https://github.com/yandex-research/tabpack',
         'meaning':'Not adopted: sampled architecture/optimizer hyperparameter selection is beyond this fixed mechanism contrast'}],
      'historical_diagnosis':{
        'complete_nine_curves':reference(closed),
        'actual_curves':[{'scope':c['scope'],'arm':c['arm'],'best_completed_step':c['best_completed_step'],
                         'curves':c['curves']} for c in curves],
        'matched_T2_foundation':reference(GPU/'matched_controls_v2/ROOT_COLD_T2_FOUNDATION_REVIEW.json'),
        'T2_same_FIT_local_scores':{'repeat_f0_inner':96.39732220299224,'repeat_f1_inner':96.43890061252463,'repeat_f2_inner':96.47696497532968},
        'same_FIT_W07_C063_strong_baseline_rebuilt':False,
        'overnight_delivery':reference(OVERNIGHT/'DELIVERY_1100_REPORT.txt'),
        'budget_failure_review':reference(OVERNIGHT/'POSTMORTEM_BUDGET_AND_GENERALIZATION_20261003.txt'),
        'cloud_8k_terminal':reference(CLOUD/'table_episode_learner_20261002/sealed_readout_8000_20261002/RESULT_BRIEF.md'),
        'cloud_RealMLP_terminal':reference(CLOUD/'realmlp_optimized_20261002/REPORT.md'),
        'observations':['All nine cold 20k chains have best completed own-inner at500 while late FIT reaches99.35-99.85.',
          'Old RNC/literal-MAE/role transfer actually trained deeply; cannot attribute everything to shallow training.',
          'Cloud episodic multi-column recovered4k-to6k then flattened8k; existing6k signal was already followed.',
          'RealMLP fixed author recipe nearly interpolates FIT yet loses matched controls; no blanket neural-family claim.',
          'Historical scheduler repeatedly continued uncertain paths long after retained-best deterioration; real policy consumption is required.'],
        'unproven':['Unique causal root cause','All Transformer/neural families fail','Irreducible noise floor',
                    'GPU itself causes a score gain','Official leaderboard superiority']},
      'homology_audit':[
        {'source':reference(BOLD/'retrieval_origin_v29/retrieval_model.py'),
         'training_receipt':reference(BOLD/'retrieval_origin_v29/REPORT.json'),
         'equation':'head(predictor(h_i + sum_j softmax(-||k_i-k_j||^2)*(label(y_j)+difference(k_i-k_j))))',
         'distinction':'Top32 learned-label/head residual/direct prediction already trained. Removing top-k alone is not novelty.'},
        {'source':reference(BOLD/'whole_support_origin_v35/whole_model.py'),
         'training_receipt':reference(BOLD/'whole_support_origin_v35/REPORT.json'),
         'equation':'w=(Phi^T Phi+n lambda I)^-1 Phi^T y; deleted_i=(fitted_i-h_ii*y_i)/(1-h_ii)',
         'distinction':'Differentiable full support/deleted regression head already trained; deletion does not remove encoder-label exposure.'},
        {'source':reference(BOLD/'role_origin_v36/role_model.py'),
         'training_receipt':reference(BOLD/'role_origin_v36/REPORT.json'),
         'equation':'Two random disjoint source/estimator roles; train source only on own labels then fit opposite-role ridge and average branches',
         'distinction':'Generic disjoint roles/label isolation not new.'},
        {'source':reference(OVERNIGHT/'rank_geometry_recovery_v1/snapshot/adapter.py'),
         'model':reference(OVERNIGHT/'rank_geometry_recovery_v1/snapshot/model.py'),
         'training_receipt':reference(OVERNIGHT/'DELIVERY_1100_REPORT.txt'),
         'equation':'literal_yhat=sum softmax(label-free learned-key similarity)*literal_FIT_y; disjoint sampled q/s; MAE or RNC',
         'distinction':'Literal convex support decoding, random support and MAE are historically trained. NCA is an author-guided cold new start, not a new architecture class.'},
        {'source':reference(BOLD/'rfm_model.py'),'training_receipt':reference(BOLD/'REPORT.json'),
         'equation':'kernel-ridge coefficients with analytic average-gradient outer-product metric recursion',
         'distinction':'Learned global metric/kernel family exists; no claim that learned distance itself is new.'},
        {'source':reference(BOLD/'tabm_model.py'),'training_receipt':reference(BOLD/'REPORT.json'),
         'equation':'Shared W with per-member input/output modulation; loss for every member before averaging',
         'positive_actual_signal':{'pooled_delta_vs_own_control':1.055876142294925,'pooled_delta_vs_T2':-.40701429542489126},
         'distinction':'Existing direction retained, not renamed new method.'}],
      'selection':{
        'methods':['nca_full','nca_sns50','tabm_mini_deepen'],
        'scopes':['repeat_f0_inner','repeat_f1_inner','repeat_f2_inner'],
        'NCA_equation':'p_ij=softmax_j(-||phi_theta(x_i)-phi_theta(x_j)||_2) over candidates with ALL identical IDs masked; yhat_i=sum_j p_ij*y_j; L=mean_it |yhat_it-y_it|/mean_FIT(y_t)',
        'NCA_support_rule':'full: all1468 FIT; SNS: independent uniform floor(n/2) then union the128 query minibatch. Effective candidate fraction is >=50%, not exactly50%; self candidates masked.',
        'paired_initial_state':'Model, empty optimizer, row/support RNG, CPU/CUDA RNG and FIT preprocessing identical; method/protocol metadata intentionally different.',
        'normalization_control':'Both NCA arms encode whole-FIT once/update. BatchNorm feature population held fixed; distance/label exposure and cost differ.',
        'author_adaptation_differences':['Physical normalized MAE replaces published regression MSE.',
           'One whole-FIT encoder pass holds BatchNorm population common instead of separate query/candidate encoder calls.',
           'All self-ID aliases excluded, unlike relying solely on a diagonal after concatenating candidate batches.',
           'Fixed small128/256 two-block PLR-lite config; no author HPO or benchmark/data download.'],
        'mini_equation':'Two independent target MiniEnsemble heads; mean of16 individual physical normalized MAEs; average predictions only at inference.',
        'reason_to_keep_mini':'Actual positive proper-member-loss versus plain/body/loss-of-mean controls while still below incumbent.',
        'mini_receipt':reference(CLOUD/'tabm_mini/REPORT.md'),
        'not_same_active_capacity':True,'NCA_parameters':155096,'Mini_parameters':92080,
        'precision':'FP32 learnable encoders; FP64 physical labels/softmax and risk accumulation; no numerical solver.',
        'convex_label_range':'NCA output lies in legal FIT physical-label convex hull; evaluate only FIT/own-inner, make no test-truth inference.',
        'no_seed_lr_context_sweep':True},
      'engineering':{
        'local_v1':reference(HERE/'LOCAL_MODEL_CONTRACT_v1.json'),
        'local_v2':reference(HERE/'LOCAL_MODEL_CONTRACT_v2.json'),
        'cumulative_local_AdamW_updates':30,'cumulative_local_backward_calls':32,
        'local_data':'Discarded24-row algebra/isolation fixtures; no synthetic prior or research continuation.',
        'CUDA_gate_source':reference(HERE/'cuda_contract_gate.py'),
        'CUDA_gate_planned_actual_AdamW_updates':9,'CUDA_gate_planned_backward_calls':9,
        'CUDA_gate_executed':False,'fresh_decoder_audit_updates':0},
      'worker_source_hashes':source_hashes,'prepared_capsules':prepared,
      'future_schedule':{'protocol':{'initialization':'cold','minimum_updates':6000,'segment_targets':[6000,12000,20000],
                                     'checkpoint_steps':[0,500,2000,6000,12000,20000]},
        'chains':9,'minimum_total_updates':54000,'maximum_total_update_budget':180000,
        'proposed_max_workers':3,'threads_each':2,'root_finalize_after_measured_CUDA_gate':True,
        'feedback':'Only local metric_only own-inner aggregate completed receipts; no500 early admission, no future metrics.',
        'retention':'Retain all frozen checkpoints; continue only from latest complete terminal state, never selected best.',
        'policy':'Actually consume current DEPLOYABLE_DECISION/dispatch_adapter/scheduler_hook; branch requests need a new source review and freeze.',
        'confirmation':'Repeated inner is exploratory, no automatic outer/original689/testtruth/full-fit/submission.'}}
    evidence_path=HERE/('STUDY_EVIDENCE'+args.suffix+'.json')
    draft_path=HERE/('FUTURE_MANIFEST_DRAFT'+args.suffix+'.json')
    write(evidence_path,ev)
    draft={'schema':'future_freeze_v1','study_schema':'model_dream_source_freeze_v1','status':'preparing',
           'research_authorized':False,'source_freeze_is_new':True,'protocol':ev['future_schedule']['protocol'],
           'max_workers':3,'total_update_budget':180000,'worker_source_hashes':source_hashes,
           'parent_freeze_sha256':prepared['parent_freeze_sha256'],'study_evidence_sha256':sha(evidence_path),
           'capsules':{r['scope']:{'manifest_sha256':r['manifest_sha256'],'packet_sha256':r['packet_sha256']} for r in prepared['capsules']},
           'methods':ev['selection']['methods'],'root_review_required':True,'CUDA_gate_required':True,
           'policy_decision_path':str(GPU/'policy_evolution_v1/DEPLOYABLE_DECISION.json'),
           'policy_decision_sha256':sha(GPU/'policy_evolution_v1/DEPLOYABLE_DECISION.json'),
           'initial_jobs':{},'continuation_templates':{},'gates':{},'local_metric_bindings_sha256':None}
    write(draft_path,draft)

if __name__=='__main__':main()
