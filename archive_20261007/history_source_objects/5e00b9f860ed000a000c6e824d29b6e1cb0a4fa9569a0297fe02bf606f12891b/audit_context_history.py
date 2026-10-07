"""Read-only cross-workspace support-context coverage audit; no model imports."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json

HERE=Path(__file__).resolve().parent
STEEL2=HERE.parent.parent
OLD=STEEL2.parent/'20261002_until22'
STEEL=Path('D:/AI+钢铁/research')
EVENING=STEEL/'evening_dream_20261001'
V18=EVENING/'joint_row_context_v18'
WHOLE=STEEL/'bold_search_20261002/whole_support_origin_v35'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def binding(p):return dict(path=str(p),sha256=sha(p))
def save(p,v):(HERE/p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n','utf-8')

def old_results(prefixes):
    records=[]
    for prefix in prefixes:
        for p in sorted((OLD/'results').glob(prefix+'*.json')):
            r=read(p)
            records.append(dict(job_id=r['job_id'],status=r.get('status'),fold=r['fold'],
                module=r['module'],source_hash=r['source_hash'],result=binding(p),
                score=r['metrics']['score'],delta_vs_own_W07=r['score_delta_vs_same_local_parent'],
                selected_settings=r['selected_settings']))
    return records

def main():
    sources=[OLD/p for p in ('retrieval_models.py','model_common.py','context_attention.py','context_training.py',
        'pair_context.py','pair_training.py','masked_context.py','denoising_training.py')]
    sources += [STEEL/'context_dream_20261001/context_model.py',V18/'joint_row_model.py',
        V18/'local_context_model.py',EVENING/'joint_row_verification_v18/joint_row_model.py',
        EVENING/'joint_row_verification_v18/support_adaptation_model.py',WHOLE/'axial_model.py',WHOLE/'whole_model.py']
    # Actual sources, not prose-only proposals, bind the critical context paths.
    row_source=(V18/'joint_row_model.py').read_text('utf-8-sig')
    axial_source=(WHOLE/'axial_model.py').read_text('utf-8-sig')
    assert 'nn.TransformerEncoderLayer' in row_source and 'self.label(slots' in row_source
    assert "row_program']=='query_only'" in row_source and 'target' in row_source
    assert 'self.memory_target[s]' in axial_source and 'Self/query support label' in axial_source
    assert 'self.label(label)' in axial_source and 'self.tokens(qz,qcat)' in axial_source
    v18session=read(V18/'SESSION.json');v18_expected=v18session['sources']['joint_row_model.py']
    assert sha(V18/'joint_row_model.py')==v18_expected
    assert sha(V18/'snapshots/frozen/joint_row_model.py')==v18_expected
    inner=read(EVENING/'JOINT_ROW_INNER_REVIEW.json');outer=read(EVENING/'JOINT_ROW_OUTER_REVIEW.json')
    assert len(inner['metrics'])==24 and len(outer['results'])==21
    actual_inner=[]
    for item in inner['metrics']:
        p=V18/'results'/item['id']/'RESULT.json';r=read(p)
        nonzero=[c for c in r['curves'] if c['step']>0]
        assert nonzero and max(c['step'] for c in nonzero)==300
        actual_inner.append(dict(id=item['id'],graph=item['graph'],result=binding(p),
            actual_training_budget_reached=300,selected_steps=r['selected_steps'],mix=r['mix'],
            first_trained_curve=nonzero[0],last_trained_curve=nonzero[-1],
            delta_vs_own_T2=item['score_delta_vs_same_nested_T2'],
            delta_vs_stronger_inner_history=item['score_delta_vs_same_inner_stronger_history']))
    feedback=read(WHOLE/'FEEDBACK_REVIEW.json');wholeouter=read(WHOLE/'OUTER_REVIEW.json')
    axial_evidence=[]
    whole_evidence=[]
    for item in feedback['evidence']:
        if not item['id'].startswith(('inner_A_direct_','outer_A_direct_','inner_W_direct_','outer_W_direct_')):continue
        if not any(s in item['id'] for s in ('alternating_thinking','deleted_risk','fixed_features','fit_risk')):continue
        p=WHOLE/'results'/item['id']/'RESULT.json';r=read(p)
        assert sha(p)==item['result_sha256']
        expected=r['sources']['axial_model.py' if '_A_' in item['id'] else 'whole_model.py']
        source=WHOLE/('axial_model.py' if '_A_' in item['id'] else 'whole_model.py')
        assert sha(source)==expected
        record=dict(id=item['id'],stage=r['stage'],config=r['config'],selected_steps=r['steps'],result=binding(p),
            source_sha256=expected,model_sha256=r['model_sha256'],prediction_sha256=r['prediction_sha256'],
            saved_inference_exact=item['saved_inference_exact'],full_trajectory_rebuilt=item['full_trajectory_rebuilt'],
            metrics=item['recomputed_metrics'],outer_query_labels_physically_absent=r.get('outer_query_labels_physically_absent'),
            curve=binding(p.parent/'CURVES.json'))
        (axial_evidence if '_A_' in item['id'] else whole_evidence).append(record)
    source_bindings=[binding(p) for p in sources]
    # The audit stops here: no new representation is proposed merely because
    # the current until11 directory did not contain these older complete lines.
    report=dict(time=datetime.now(timezone.utc).isoformat(),status='STOP_PROPOSAL_REQUESTED_CONTEXT_MECHANISMS_ALREADY_COVERED',
        source_bindings=source_bindings,old_retrieval_and_context_results=old_results(['E204_','E205_','E206_','E218_','E219_','E220_','E221_','E222_','E223_','E224_','E225_','E226_','E227_','E228_']),
        v18=dict(source_sha256=v18_expected,session=binding(V18/'SESSION.json'),proposal=binding(EVENING/'JOINT_ROW_PROPOSAL.json'),
            inner_review=binding(EVENING/'JOINT_ROW_INNER_REVIEW.json'),outer_review=binding(EVENING/'JOINT_ROW_OUTER_REVIEW.json'),
            inner_graphs_completed=24,actual_inner_training=actual_inner,outer_results=outer['results'],
            outer_mean_deltas=outer['mean_deltas'],inner_direct_Time_all_selected_epoch0=all(r['selected_steps']==0 for r in actual_inner if r['graph']['target']=='time'),
            selected_zero_not_unrun=True),
        axial_direct=dict(source=binding(WHOLE/'axial_model.py'),feedback_review=binding(WHOLE/'FEEDBACK_REVIEW.json'),
            source_and_results_bound=True,evidence=axial_evidence,
            mechanism='Actual raw22 numeric/nominal feature tokens, two known target channels for direct origin, missing query-label slot, two alternating field/row blocks, support-support label-conditioned states, fixed thinking-latent tokens, fully disjoint official-fit query/support episodes. Complete dual-target prediction from fit median plus learned normalized values. Same feature-only and alternating variants exist; no parent required in direct predictor.'),
        whole_fit_support=dict(source=binding(WHOLE/'whole_model.py'),evidence=whole_evidence,
            outer_review=binding(WHOLE/'OUTER_REVIEW.json'),outer_aggregates=wholeouter['aggregates'],
            mechanism='Full current-FIT learned basis plus differentiable ridge head fit to actual current-fit labels; full-support direct/dual/residual origins, fitted versus conditional head-deleted risk, PC and fixed-feature controls.',
            limitation='Conditional head deletion removes the direct head self influence only; the learned global representation has seen supervised fit labels. Source declares this is not independent end-to-end leave-one-out validation. It is not mislabeled as an honest episodic context experiment.'),
        coverage=[
            'Feature-only learned metric, nonself support-label convex averaging, target-specific learned temperatures: completed ModernNCA-inspired controls.',
            'Query-relative support-label pair values, arbitrary pair MLP correction, pooled and per-relation fit supervision, direct and residual target origins: completed context/pair controls.',
            'Fit-only input masking prelearning followed by frozen/adapted labeled context: completed masked controls, not unrun.',
            'Support-label embeddings in support attention keys/values, support-support self attention and gated feature query: earlier context_dream source, not new TabR invention.',
            'Two-block symmetric unknown query/known support Transformer program, equal-state query-only versus joint topology, actual disjoint fit episodes, direct Time as well as residual origin: V18 trained all24 to300steps before internal fallback.',
            'Full raw22 feature/row alternating support-label-conditioned representation, dual-target direct predictive model, disjoint official fit episodes, missing query labels, feature-only controls: axial direct completed inner and outer actual models.',
            'Whole-support label-conditioned differentiable estimation and representation training, fixed-feature/fit/deleted risk and direct/dual origins: completed whole-support models.'],
        decision=dict(new_causal_independent_opportunity_identified=False,new_predictive_source_created=False,
            new_proposal_or_freeze_created=False,new_engineering_model_tests_run=False,new_worker_training_smoke_run=False,
            reason='The strongest tempting reset, support-label-conditioned support-support representations and genuine supervised fit episodes with full direct prediction, already exists in the actual axial/V18 histories. Changing to this workspace API, adding dual targets to pair values, reusing warm features, changing support count or renaming it TabR/PC is not a sufficiently new mechanism. Stop rather than consume more pilot budget.',
            claim_limit='This is a source/result audit of the requested candidate mechanisms, not an exhaustive theorem that no possible contextual algorithm can improve. Older negative local scores do not establish an intrinsic noise floor.'),
        execution=dict(read_only_history=True,writes_only_current_context_reset=True,formal_queue_created=False,
            daemon_started=False,training_started=False,old_models_imported_or_executed=False,query_labels_used_for_fit=False,
            B09_sources_modified=False,subagents_created=False,external_data_or_weights=False),
        metric_scope='Older T2, paired/multi-fit and W07 controls belong to their own source-specific partitions; their deltas are not numerically compared to current until11 B09 as if exact controls. All remain LOCAL ONLY, reused development data.')
    save('CONTEXT_HISTORY_AUDIT.json',report)
    save('NO_NEW_PROPOSAL.json',dict(status=report['status'],decision=report['decision'],execution=report['execution'],
        audit_path=str(HERE/'CONTEXT_HISTORY_AUDIT.json'),audit_sha256=sha(HERE/'CONTEXT_HISTORY_AUDIT.json')))
    print(json.dumps(dict(status=report['status'],v18_inner=24,v18_outer=21,axial_bound_results=len(axial_evidence),
        whole_bound_results=len(whole_evidence),old_context_results=len(report['old_retrieval_and_context_results']),training_started=False)))

if __name__=='__main__':main()
