"""Summarize only saved receipts and audited forward diagnostics, without labels."""
from pathlib import Path
import json,hashlib
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def need(x,msg):
    if not x:raise ValueError(msg)
def main():
    audit=read(P/'AUDIT_COMPLETED.json');st=read(P/'CAPTURED_STATE.json');s=read(R/'SESSION.json');pair=read(P/'PAIRED_CURVE_REVIEW.json')
    need(audit['passed'] and audit['captured_state_sha256']==sha(P/'CAPTURED_STATE.json'),'Actual audited final STATE cut')
    need(all(x['status']=='stop' for x in st['jobs'].values()),'Normally completed all nine chains')
    by={(x['family'],x['role']):x for x in audit['endpoint_records']}
    control_gates=[]
    for ref in s['control_refs']:
        for name in ('result','prediction','curves','checkpoint_pkl','model_pkl'):
            need(sha(ref[name])==ref[name+'_sha256'],'Actual old trajectory control '+name)
        result=read(ref['result']);need(result['sources']==ref['source_hashes'],'Old control actual source dictionary')
        phase=Path(ref['result']).parents[2];cs=read(phase/'SESSION.json')
        need(cs['sources']==result['sources'],'Old control frozen source session')
        for n,h in cs['sources'].items():need(sha(Path(cs['snapshot'])/n)==h,'Old control frozen source bytes')
        curves=read(ref['curves']);need(curves[-1]['step']==ref['max_completed_steps']==14336,'Only actual existing old budget')
        control_gates.append(dict(fold=ref['fold'],kind='absolute_support_no_bypass',result_sha256=ref['result_sha256'],curves_sha256=ref['curves_sha256'],max_completed_steps=14336,saved_artifact_and_sources_exact=True))
    chains=[];bound={}
    for family,row in st['jobs'].items():
        latest=by[(family,'latest')];best=by[(family,'external_best')];metric=read(row['best_metric_receipt'])
        need(sha(row['best_metric_receipt'])==row['best_metric_sha256'],'External best metric receipt')
        result=read(row['last_result']);curves=read(Path(row['last_result']).parent/'CURVES.json')
        fold=result['fold'];d=np.load(s['plans'][fold]['blind_inner'],allow_pickle=False)
        comparisons=metric['matched_actual_controls']
        # External saved metric packets expose control identities but do not
        # require opening their query-truth packet for this source/ID gate.
        ep=read(R/'metric_jobs'/(result['id']+'.json')) if (R/'metric_jobs'/(result['id']+'.json')).exists() else None
        if ep is None:
            candidates=list((R/'metric_jobs').glob(result['id']+'*')) if (R/'metric_jobs').exists() else []
            if candidates:ep=read(candidates[0])
        if ep is None:
            # The session itself stores the same actual registered controls.
            controls=s['historical_same_fold_own_inner_controls'][fold]
        else:controls=ep['controls']
        for name,control in controls.items():
            key=(fold,name)
            if key in bound:continue
            need(sha(control['result'])==control['result_sha256'] and sha(control['prediction'])==control['prediction_sha256'],'Actual stronger control digest')
            cr=read(control['result']);need(cr['stage']=='inner' and cr['fold']==fold,'Actual stronger samefold stage')
            cs=read(Path(control['result']).parents[2]/'SESSION.json');src=cr['source_hashes'] if name=='C063' else cr['sources']
            need(src==cs['sources'],'Actual stronger source binding')
            for n,h in cs['sources'].items():need(sha(Path(cs['snapshot'])/n)==h,'Actual stronger source byte digest')
            pred=np.load(control['prediction'],allow_pickle=False);need(np.array_equal(pred['query_ids'],d['query_ids']),'Actual stronger control query IDs')
            bound[key]=dict(fold=fold,kind=name,result_sha256=control['result_sha256'],prediction_sha256=control['prediction_sha256'],source_hashes=src,IDs_exact=True,sources_exact=True)
        chain=dict(family=family,fold=fold,config=result['config'],completed_steps=row['completed_steps'],best_steps=row['best_steps'],status=row['status'],
            latest_FIT=latest['FIT_metrics'],latest_own_inner=latest['external_own_inner_metrics'],best_FIT=best['FIT_metrics'],best_own_inner=best['external_own_inner_metrics'],
            selected_vs_actual_controls={x['kind']:x['candidate_combined_delta'] for x in comparisons},strong=metric['strongest_registered_own_inner_control'],
            last_decision=row['last_decision'],full_checkpoint_curve_summary=[dict(step=x['step'],FIT=x['training'],own_inner=read(R/'results'/(family+'__to'+str(x['step']))/'INNER_METRIC.json')['metrics'],auxiliary=x['auxiliary'],context_entropy=x['context_entropy']) for x in curves],
            latest_query_diagnostics={k:latest[k] for k in ('query_normalized_correction','query_main_one_panel','query_bypass','support_label_one_panel_permutation_effect','FIT_minus_own_inner_combined_score','gradient_event_summary')},
            selected_query_diagnostics={k:best[k] for k in ('query_normalized_correction','support_label_one_panel_permutation_effect','FIT_target_residual')},
            best_source_result=row['best_source_result'],best_source_RESULT_sha256=row['best_source_RESULT_sha256'],best_metric_sha256=row['best_metric_sha256'])
        chains.append(chain)
    residual=[x for x in chains if x['config']['support_residual'] and not x['config']['query_bypass']]
    residual.sort(key=lambda x:x['fold']);g=[x['strong']['candidate_combined_delta'] for x in residual]
    bypass=[x for x in chains if x['config']['query_bypass']]
    facts=[
        'All nine finite chains normally completed: eight stopped on actual confidence-qualified adjacent/prior-best decline, dev2 residual/no-bypass completed the predeclared32768 cap. This does not prove that every model is optimally trained.',
        'Six bypass chains now produce nonconstant query corrections and improve complete chunk-excluded FIT evaluation, but none beats its own initial T2 checkpoint in own-inner selection. The intervention recovered input discrimination while validation error deteriorated.',
        'At each latest bypass endpoint the one-panel ICL main component remains nearly constant, whereas the independent raw readout provides nearly all query variation. Stored gradients are nonzero, and the bypass output has real numerical movement. Disabled branches do not have equal active capacity.',
        'Residual-label/no-bypass selected checkpoints are4096/2560/10240, with small own-inner deltas against actual strongest controls. Their correction standard deviations are orders below FIT residual variation; the observed improvement is largely a nearconstant offset, not demonstrated sample-specific in-context prediction.',
        'Residual/no-bypass dev1 finally becomes nonconstant at24576 and complete FIT improves, but own-inner falls. dev2 remains nearconstant through32768. Therefore the bottleneck is not uniformly explained by CPU undertraining, nor does this establish an irreducible noise floor.',
        'The reverse-support-label diagnostic is a fixed one-panel forward ablation, not an optimizer step or a selected candidate. Its tiny effects on almost all checkpoints diagnose weak dependence on that panel association; one permutation does not prove independence under every label intervention.',
        'Support residual alignment is a valid supervision change, not a correction to an invalid old unit formula. Samecheckpoint factorial comparisons are mixed; two bestfold positives do not establish that aligned support labels cause a stable benefit.',
        'Auxiliary raw-feature reconstruction is small on most endpoints, but its3-to32-to3 reconstruction success is distinct from learning conditional Time residuals. The dev1 no-bypass late auxiliary value and gradients rise as it begins genuine function variation; this is a diagnostic correlation, not proof of a cause.',
        'Strong controls differ by fold: forest_dual/dev0, forest_time/dev1, T2/dev2. C063 is also an actual registered samefold source/recipe control. Comparisons retain real Iron differences and do not replace strong dual performance by a Time-only weak ancestor.',
        'Development folds and checkpoint selection were repeatedly used; paired row bootstrap intervals are conditional on these realized predictions and exclude neither training randomness nor selection optimism. All three selected strongest-parent intervals include zero.',
        'The old absolute-label/off control is reused only for its real checkpoints through14336. No later absolute/off trajectory or full-historical novelty claim is invented.',
        'No outer truth, original689, official score, hidden labels, GPU, new training, optimizer updates or candidate ZIP were used in this read-only review.'
    ]
    review=dict(status='final_read_only_root_review_ready',audit_sha256=sha(P/'AUDIT_COMPLETED.json'),captured_state_sha256=audit['captured_state_sha256'],SESSION_sha256=audit['SESSION_sha256'],source_hashes=s['sources'],
        completed_segments=110,actual_new_optimization_chains=9,total_actual_completed_updates=sum(x['completed_steps'] for x in chains),
        engineering_audit_scope=dict(all110artifact_receipts=True,full_resume_prefixes=101,latest_and_externalbest_saved_forward_exact=18,complete_optimization_trajectory_rebuilt=False),
        historical_absolute_off_controls_rehashed=control_gates,strong_actual_samefold_control_gates=list(bound.values()),
        factorial_table_sha256=sha(P/'PAIRED_CURVE_REVIEW.json'),actual_samecheckpoint_factorial_comparisons=len(pair['paired_completed_checkpoint_metrics']),factorial_table_scope='Earlier partial state table, but all133 samecheckpoint comparisons remain immutable; final chain endpoint summaries are supplied separately here',
        uniform_residual_no_bypass_selected_strong_deltas=g,uniform_residual_no_bypass_mean_selected_strong_delta=float(np.mean(g)),selection_sources=residual,
        chains=chains,interpretation=facts,new_submission_candidate=False,blind_confirmation_needed=True,outer_truth_opened=False,own_inner_truth_packet_opened=False,
        original_confirmation_used=False,official_reward_used=False,optimizer_updates=0,frozen_sources_mutated=False,audit_metadata_repair=read(P/'AUDIT_METADATA_REPAIR.json'))
    write(P/'FINAL_CAUSAL_REVIEW.json',review)
    next_proposal=dict(status='targeted_risk_proposal_only_not_implemented',reason='The direct bypass recovers variation but overfits; embedded support labels have negligible association effect and the best remaining inner signal is nearconstant',
        mechanism='FIT-only matched-vs-permuted support-association contrastive risk for the same row-only model, without raw-output bypass',
        objective='L_correct = mean|f_theta(Q,S,r_S)-r_Q|; L_wrong = mean|f_theta(Q,S,r_perm(S))-r_Q|; L = L_correct + beta*relu(margin + L_correct - L_wrong)',
        objective_limits=['Both branches read only official FIT-query residual targets in the same lawful episode; no counterfactual hidden truth or invented test label is supplied',
            'Incorrect-support labels are a FIT-only association intervention, not a new official label and not a synthetic prior dataset','Permutations must derange actual support associations and preserve whole-support paired permutation invariance',
            'The objective can be gamed by harming the wrong branch and need not improve correct predictions; correct-only primary risk and matched extra-FIT-exposure control are mandatory','No proof that support should improve this table; in noisy memory the new risk can harm the useful label-free pathway',
            'Current lawful OOF teacher targets remain not end-to-end episode label-independent; real outer/query IDs absent from all teachers and memory',
            'Beta and margin must be declared once from FIT-scale interpretation, not picked from outer or official results; no implementation or hyperparameter choice made here'],
        mandatory_controls=['actual residual-label/no-bypass ordinary risk completed source as strong samegraph control','ordinary risk with two forward passes and identical FIT exposures/optimizer updates','contrastive risk same allocation/initialization/episode IDs','actual samefold C063/forest/T2 strongest own-inner controls'],
        mathematical_and_isolation_gates=['Finite objective/gradient and zero-margin boundary','Correct and wrong support IDs remain disjoint from FIT-query IDs','Aligned support pair permutation invariance and wrong-label permutation effect','Correct/extra-exposure-control trajectory source/hash binding','No query truth packet in worker; metric external','Checkpoint model/optimizer/RNG latest-source resume exactly preserved','No optimizer call or packet mutation during diagnostic'],
        narrow_homology=dict(search_scope=['overnight_breakthrough_20261003','bold_search_20261002','evening_dream_20261001'],known_predecessors=['Evening joint-row V18 tests support permutation invariance and label effect, plus prior query-weighted residual value aggregation','V29 learned support retrieval controls','V13 feature completion pretraining'],
            evidence='Narrow source/proposal/review search found label-effect tests and feature-only independence but no matched-versus-permuted-support margin objective. This is not an exhaustive novelty proof; read historical objective bodies before implementation.',
            not_claimed='Not a new general contrastive algorithm, full Dream-RSI/RRSI, TabPFN, or complete pretrained foundation model'),
        no_training_or_freeze_performed=True,earliest_action='Root reviews current almost-constant selected candidate and independent blind confirmation scope first; no implementation/start delegated by this receipt',
        avoid=['More steps/width/seed/lr sweeps on failed bypass','Raw output scaling or per-row correction','Official leaderboard score as fit/reward','Reusing actual outer truth to pick a graph or margin'])
    write(P/'CONTEXT_ASSOCIATION_RISK_PROPOSAL.json',next_proposal)
    repair=read(P/'AUDIT_METADATA_REPAIR.json');repair.update(final_repaired_audit_passed=True,completed_audit_sha256=sha(P/'AUDIT_COMPLETED.json'),old_failed_evidence_retained=True);write(P/'AUDIT_METADATA_REPAIR.json',repair)
    print(json.dumps(dict(review_sha256=sha(P/'FINAL_CAUSAL_REVIEW.json'),proposal_sha256=sha(P/'CONTEXT_ASSOCIATION_RISK_PROPOSAL.json'),counts=110,strong_deltas=g,mean=float(np.mean(g)),strong_control_gates=len(bound)),ensure_ascii=False))
if __name__=='__main__':main()
