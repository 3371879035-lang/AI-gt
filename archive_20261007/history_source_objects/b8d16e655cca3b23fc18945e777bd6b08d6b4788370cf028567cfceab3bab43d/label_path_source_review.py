"""Bounded source/algebra review; no project imports or data/model loading."""
from pathlib import Path
import ast, datetime, hashlib, json, os, sys

BASE=Path(__file__).resolve().parents[1]
NAMES=('association_model.py','recovery_model.py','deep_model.py','column_runtime.py')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def at(name,first,last=None):
    return dict(source=name,line_start=first,line_end=first if last is None else last)

def main():
    destination=Path(__file__).resolve().parent
    driver=destination/'LABEL_PATH_SOURCE_DRIVER.json'
    if driver.exists():raise ValueError('Preserve existing independent driver evidence')
    # First action of the audit process records its own identity and source.
    save(driver,dict(pid=os.getpid(),python=sys.executable,argv=sys.argv,
        source_path=str(Path(__file__).resolve()),source_sha256=sha(__file__),
        before_source_or_data_read=True,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    if Path(sys.executable).resolve()!=Path('D:/python/python.exe').resolve() or not sys.flags.utf8_mode or not sys.dont_write_bytecode:
        raise ValueError('Only authorized UTF8/no-bytecode interpreter')
    session_path=BASE/'SESSION.json'
    session=json.loads(session_path.read_text(encoding='utf-8-sig'))
    snapshot=Path(session['snapshot']).resolve()
    if snapshot!=BASE/'snapshot':raise ValueError('Review only this task frozen snapshot')
    sources={};trees={}
    for name in NAMES:
        path=snapshot/name;actual=sha(path)
        if actual!=session['sources'][name]:raise ValueError('Frozen source hash changed: '+name)
        source=path.read_text(encoding='utf-8-sig');trees[name]=ast.parse(source)
        sources[name]=dict(path=str(path),sha256=actual,line_count=len(source.splitlines()))
    association=trees['association_model.py']
    constants={}
    for node in association.body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('BETA','MARGIN'):
            constants[node.targets[0].id]=ast.literal_eval(node.value)
    configs=next(node for node in association.body if isinstance(node,ast.FunctionDef) and node.name=='configs')
    dictionary=next(node for node in ast.walk(configs) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='dict')
    config={keyword.arg:ast.literal_eval(keyword.value) for keyword in dictionary.keywords
        if keyword.arg in ('mechanism','origin','auxiliary_weight','context_size','query_batch','evaluation_panels','query_bypass','support_residual','max_steps')}
    facts=[
        dict(id='effective_support_target',claim='Both episode query targets and support labels are the same lawful own-FIT OOF Time residual divided by the FIT mean Time. Recovery overwrites the transient absolute-centered labels from deep initialization.',
            evidence=[at('deep_model.py',32,40),at('recovery_model.py',53,55),at('association_model.py',65,71)]),
        dict(id='label_dtype_and_width',claim='The effective label is float32 with one output column; no residual-standard-deviation or label-RMS standardization is applied.',
            evidence=[at('column_runtime.py',10),at('deep_model.py',33,41),at('recovery_model.py',54)]),
        dict(id='two_label_embeddings',claim='A learned Linear(1,32) label embedding is broadcast into all 22 support feature cells before row compression. A separate learned Linear(1,64) label embedding is added after compression.',
            evidence=[at('column_runtime.py',69),at('column_runtime.py',96,100)]),
        dict(id='detached_labels_still_input',claim='sy.detach() makes FIT labels constants in the autograd graph; it does not disable their forward values or gradients to column_label/icl_label weights. Autograd on sy itself would report no path through these detach calls, so finite input perturbation is needed for label sensitivity.',
            evidence=[at('column_runtime.py',97,100)]),
        dict(id='row_only_column_route',claim='The actual row_only mechanism skips the two Column inducing/broadcast modules. Their existence and allocated parameters do not mean that they mediate this label path.',
            evidence=[at('association_model.py',147),at('recovery_model.py',43),at('column_runtime.py',98,99)]),
        dict(id='layernorm_sequence',claim='Support feature compression uses two attention/FF blocks and row LayerNorm(32). After the second label injection, both ICL blocks normalize support keys and values with LayerNorm(64), and the final scalar head begins with another LayerNorm(64).',
            evidence=[at('column_runtime.py',35,52),at('column_runtime.py',71,74),at('column_runtime.py',90,106)]),
        dict(id='query_feature_residual_routes',claim='Even with query_bypass=False, the base query tokens, row compression and residual query states remain active. Every attention block returns query + out(attended values) followed by an FF residual, so disabling the extra raw-query MLP does not force dependence on support labels.',
            evidence=[at('recovery_model.py',27,38),at('column_runtime.py',52),at('column_runtime.py',96,104)]),
        dict(id='no_scalar_label_readout',claim='The output is a learned MLP readout of the query representation. There is no explicit attention-weighted sum of scalar support residual labels, and no guaranteed lower bound on output sensitivity to those labels.',
            evidence=[at('column_runtime.py',73,74),at('column_runtime.py',100,106)]),
        dict(id='feature_reconstruction_is_label_free',claim='The feature reconstruction auxiliary is computed inside tokens before support labels are injected; it compares decoder(feature tokens) to standardized grouped raw features. For row_only, pc=False, so predictive-coding token updates are also skipped.',
            evidence=[at('column_runtime.py',78,89),at('column_runtime.py',95,97),at('column_runtime.py',106),at('association_model.py',72,73)]),
        dict(id='correct_branch_inference_and_panel_mean',claim='Training evaluates correct and deranged labels on the same query/support features. Inherited raw_query inference evaluates only the supplied correct FIT labels, averages two deterministic support-panel outputs, then applies one physical decode; wrong forward output is not blended into prediction.',
            evidence=[at('association_model.py',62,83),at('column_runtime.py',128,142),at('column_runtime.py',149,152),at('deep_model.py',41,42)]),
        dict(id='physical_decode_scale',claim='For origin=time, prediction keeps the parent Iron and sets Time=max(parentTime + meanFITTime*normalized_output, 1e-6). There is no fixed small deployment member coefficient or second parent blend in these four modules.',
            evidence=[at('column_runtime.py',120,125)]),
        dict(id='hinge_tradeoff',claim='Experimental loss is correct-MAE + .01*feature-aux + .1*relu(.001 + correct-MAE - wrong-MAE). The gap margin concerns batch mean normalized errors; it can be satisfied by making the wrong branch worse without making the correct branch more accurate.',
            evidence=[at('association_model.py',18,19),at('association_model.py',28,34),at('association_model.py',69,82),at('association_model.py',148)]),
        dict(id='incomplete_named_label_gradient_diagnostic',claim='The recorded label_gradient_norm aggregates only parameters whose names start with column_label. It excludes the separate icl_label pathway; a small value cannot establish that every label-path gradient is small.',
            evidence=[at('association_model.py',129,137),at('column_runtime.py',69,100)])
    ]
    hypotheses=[
        dict(id='mean_Time_normalization_may_under_scale_residual_signal',status='UNMEASURED_CANDIDATE',priority=1,
            mechanism='If lawful parent residuals are small relative to mean FIT Time, label variation is small compared with standardized feature tokens and learned linear biases. Mean-Time normalization preserves physical loss units but does not equalize the residual-label embedding scale.',
            evidence=[at('deep_model.py',32,40),at('column_runtime.py',68,69),at('column_runtime.py',97,100)],
            needed='Own-FIT residual RMS/meanTime; per-layer feature-vs-label contribution RMS and trained embedding gain. No such values were read here.'),
        dict(id='LayerNorm_projects_or_attenuates_label_directions',status='ALGEBRA_SUPPORTS_MECHANISM_NOT_ACTUAL_CAUSATION',priority=1,
            mechanism='LayerNorm exactly removes a uniform hidden-channel shift and can suppress radial scaling directions. Multiple normalizations may reduce the useful component of learned label perturbations; arbitrary additive label vectors are not generally erased.',
            evidence=[at('column_runtime.py',36,42),at('column_runtime.py',72,73),at('column_runtime.py',97,104)],
            needed='Own-FIT finite label perturbation propagation and label-vector projections before/after each norm; actual trained vectors may avoid the invariant directions.'),
        dict(id='learned_query_route_can_ignore_context',status='SOURCE_PROVES_ROUTE_EXISTS_NOT_ITS_DOMINANCE',priority=1,
            mechanism='The query representation has feature-driven residual paths and an unconstrained final MLP. Learned small attention/readout gains can reduce support sensitivity while fitting query features, despite the explicit extra query_bypass being disabled.',
            evidence=[at('column_runtime.py',52),at('column_runtime.py',73,74),at('column_runtime.py',100,106),at('recovery_model.py',35,38)],
            needed='Same-FIT correct/zero/deranged-label output differences and intermediate attention-output RMS. No new inference performed.'),
        dict(id='label_free_auxiliary_may_compete',status='UNMEASURED_CANDIDATE',priority=2,
            mechanism='The .01 auxiliary shapes shared feature tokens without requiring label association. It may favor an easily reconstructed feature representation. Objective magnitudes alone cannot prove gradient domination.',
            evidence=[at('column_runtime.py',78,89),at('column_runtime.py',96,106),at('association_model.py',72,73)],
            needed='Separate own-FIT gradient norms/cosines of correct-MAE, hinge and auxiliary on shared parameters.'),
        dict(id='margin_can_reward_wrong_branch_degradation',status='ALGEBRA_PROVED_OBJECTIVE_AMBIGUITY_ACTUAL_ROUTE_UNMEASURED',priority=2,
            mechanism='When active, the objective gradient is 1.1*d(correct-MAE) - .1*d(wrong-MAE) + .01*d(aux). There is no requirement that the correct branch improve when the association gap increases.',
            evidence=[at('association_model.py',28,34),at('association_model.py',71,82)],
            needed='Matched own-FIT temporal decomposition of correct/wrong MAE, active-hinge fraction and label sensitivity; no query-truth access required.'),
        dict(id='panel_averaging_can_cancel_signed_label_response',status='UNMEASURED_CANDIDATE',priority=3,
            mechanism='Two support panels are averaged. Opposing label-driven changes can cancel at the final output even when individual panels respond.',
            evidence=[at('column_runtime.py',135,142),at('association_model.py',148)],
            needed='Per-panel signed perturbation deltas before averaging, on an own-FIT permitted diagnostic query only.')
    ]
    algebra=dict(label='r_i=(T_i-P_i)/mu_T, mu_T=mean(FIT_T)',
        support_cells='M_cells_i = feature_tokens_i + column_label(r_i) broadcast over22 cells',
        support_rows='M_row_i = compress(M_cells_i) + icl_label(r_i)',
        ICL='For each of2 blocks, Q_new=Q+out(softmax(q(LN(Q))*k(LN(M))^T/sqrt16)*v(LN(M)))+FF; only previous support M supplies keys/values.',
        readout='v_panel=head(Q_final); v=mean(v_panel over2 panels)',
        final='Iron=parentIron; Time=max(parentTime+mu_T*v,1e-6)',
        labelnorm_jacobian='For c=Pz, P=I-11^T/d, s=sqrt(c^T c/d+epsilon): J_LN=diag(gamma)*(P/s-c c^T/(d*s^3)). J_LN*1=0 exactly; J_LN*c=diag(gamma)*epsilon*c/s^3.',
        active_hinge_gradient='dL=1.1*d right - .1*d wrong + .01*d auxiliary',
        inactive_hinge_gradient='dL=d right + .01*d auxiliary',
        margin_physical_scale='margin .001 corresponds to .001*mu_T in Time units; beta .1 weights the training hinge only, not deployed correction',
        floor_effect='If the final positivity floor is active, decode response is clipped; actual floor activity was not measured.')
    report=dict(schema='context_association_label_path_source_review_v1',status='SOURCE_AND_ALGEBRA_REVIEW_COMPLETE',
        snapshot=str(snapshot),session_sha256=sha(session_path),sources=sources,source_contract_all_matched=True,
        audit_source_sha256=sha(__file__),audit_driver_sha256=sha(driver),declared_config_aggregates=config,declared_risk_constants=constants,
        verified_source_facts=facts,source_algebra=algebra,root_cause_candidates=hypotheses,
        assessed_scope=dict(project_source_files=4,model_or_checkpoint_files_loaded=0,data_capsules_loaded=0,
            inference_calls=0,optimization_calls=0,query_or_outer_or_official_truth_files_read=0,other_tasks_accessed=False,frozen_source_or_controller_mutated=False),
        evidence_boundary='Statements marked verified are established by pinned source/AST and algebra, not new runtime measurements. Parent-reported weak response after completed32768 chains was not independently measured here. None of the candidates is certified as the actual root cause.',
        exclusions=['No proof that LayerNorm erases arbitrary label vectors','No fixed small deployment coefficient in the reviewed path',
            'sy.detach() does not make forward predictions label-independent','Inactive Column modules are not the row_only label bottleneck',
            'Transient absolute-centered labels in deep initialization are overwritten by Recovery residual labels',
            'Two label embeddings and two evaluation panels do not multiply physical correction scale twice'])
    report_path=destination/'LABEL_PATH_SOURCE_REVIEW.json'
    if report_path.exists():raise ValueError('Preserve existing review evidence')
    save(report_path,report)
    print(json.dumps(dict(status=report['status'],source_files=4,facts=len(facts),candidates=len(hypotheses),
        report_path=str(report_path),report_sha256=sha(report_path),audit_source_sha256=sha(__file__)),ensure_ascii=False))

if __name__=='__main__':main()
