"""Write source-bound mechanism and artifact references, without training."""
from pathlib import Path
import json,time
from common import read,write,sha
from recovery_model import configs
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
def artifact(p):
    r=read(p/'RESULT.json')
    fields=dict(result=str(p/'RESULT.json'),result_sha256=sha(p/'RESULT.json'),prediction=str(p/'prediction.npz'),prediction_sha256=sha(p/'prediction.npz'),curves=str(p/'CURVES.json'),curves_sha256=sha(p/'CURVES.json'))
    for n in ('checkpoint.pkl','model.pkl','model.joblib'):
        if (p/n).exists():fields[n.replace('.','_')]=str(p/n);fields[n.replace('.','_')+'_sha256']=sha(p/n)
    fields['source_hashes']=r.get('sources',r.get('source_hashes',{}));return fields
def main():
    cc=configs();refs=[];historical={}
    old=read(BASE/'history_crossfit/SESSION.json')
    for fold in ('dev0','dev1','dev2'):
        p=BASE/'orchestration/deep_run/results'/f'inner_D_time_row_only_{fold}__to14336'
        refs.append(dict(fold=fold,config=cc[0],actual_control_config=read(p/'RESULT.json')['config'],declared_control='absolute_Time_support_label_query_bypass_disabled',source_scope='Exact actual original source, no new control training',max_completed_steps=14336,**artifact(p)))
        inner=old['historical'][fold]['controls_inner']
        historical[fold]=dict(T2=inner['T_actual_T2'],forest_time=inner['T_magnitude_time'],forest_dual=inner['T_magnitude_dual'],C063=artifact(BASE/'baseline_recovery/matched_control/artifacts'/f'{fold}_C063_seed261001_inner'))
    gram=dict(schema='representation_recovery_four_arm_cpu_v1',new_configs=cc[1:],all_four_configs=cc,control_refs=refs,historical=historical,seed=20261002,source_base=BASE/'deep_transformer/snapshot')
    gram['source_base']=str(gram['source_base']);write(ROOT/'GRAMMAR.json',gram)
    write(ROOT/'MECHANISM_PROPOSAL.json',dict(schema='representation_recovery_causal_interface_v1',based_on_diagnostic=str(BASE/'mechanism_diagnostic/DIAGNOSTIC.json'),diagnostic_sha256=sha(BASE/'mechanism_diagnostic/DIAGNOSTIC.json'),
        mathematical_contract=dict(q_input='concat(FIT-standardized official21 continuous fields, official-category onehot)',branch='Linear(raw21+category,64) → GELU → Linear(64,1), zero final weight and bias',raw_output='original_row_only_ICL_output + branch_if_enabled',Time_output='lawful query parentTime + FITmeanTime * raw_output',support_absolute='(trueTime-FITmedianTime)/FITmeanTime',support_residual='(trueTime-lawful_row_excluded_FITparentTime)/FITmeanTime',training='original mean absolute normalized FITquery residual error + .01 original input reconstruction',factorial_arms=[dict(query_bypass=c['query_bypass'],support_residual=c['support_residual'],id=c['id']) for c in cc]),
        causal_scope=dict(main_Net_first_original_seed_tensor_exact=True,all_arms_new_branch_same_allocation_initialization=True,inactive_branch_not_equal_active_capacity=True,old_complete_trajectory_control_reused_no_retraining=True,parent_artifacts_unchanged=True,teacher_roles='Own FIT OOF parent is row-excluding but teachers depend on other episode FIT labels; not end-to-end episode honesty. Actual real query/outer rows remain absent from every memory/teacher FIT.',query_labels='Physical worker capsule has only fit_x,fit_y,fit_ids,query_x,query_ids. Controller external metric reads own-inner truth after artifact gate.',dev_reused=True,original689_reward=False,outer_reward=False,official_reward=False),
        primary_sources=[dict(title='Deep Residual Learning for Image Recognition',url='https://arxiv.org/abs/1512.03385',use='Known bypass/residual connectivity principle only; proposed branch is not an identity ResNet block and no guarantee transfers.'),dict(title='TabICL author repository',url='https://github.com/soda-inria/tabicl',use='Author context architecture reference. Actual local runtime is a disclosed scratch-trained adaptation, no external weights/data.')],
        homology=dict(searched_task_directories=['bold_search_20261002','afternoon_dream_20261001','evening_dream_20261001','overnight_breakthrough_20261003'],patterns=['query skip','query bypass','raw skip','input bypass','residual support','support residual'],known_similar=['early context_dream support residual weighted readout','posterior/local/episodic residual labels','warmT2 hidden and field function-preserving expansions','existing direct MLP inputs and T2 residual heads'],distinction='Not a new general algorithm. Controlled repair of a measured collapsed sample readout and mismatched support/query label interface in this exact deep row-only implementation. Existing residual label and inputskip concepts are acknowledged.',all_history_first_claimed=False),
        budget=dict(one_seed=20261002,context96=True,FIT_query32=True,AdamW_lr=.001,weight_decay=.0001,grad_clip=2,auxiliary_weight=.01,rungs=cc[0]['checkpoints'],minimum_observation_steps=8192,maximum_steps=32768,guarantee_sufficient_training=False,allocation='External actual checkpoint-loss delta, not candidate-vs-T2 band interpreted as plateau. Effective late negative result permits stop; no parameter/seed sweep.',max_own_workers=9,shared_task_worker_limit=14,CPU_start_limit_percent=92,free_RAM_start_min_GiB=3,priority='BelowNormal Hidden',threads_per_worker=1,deadline_Beijing='2026-10-03T11:00:00+08:00'),
        implementation_status='source_and_necessary_tests_prepared; no new deep training has been launched',test_receipt=str(ROOT/'TESTS.json'),test_receipt_sha256=sha(ROOT/'TESTS.json')))
    print('GRAMMAR and mechanism proposal prepared',flush=True)
if __name__=='__main__':main()
