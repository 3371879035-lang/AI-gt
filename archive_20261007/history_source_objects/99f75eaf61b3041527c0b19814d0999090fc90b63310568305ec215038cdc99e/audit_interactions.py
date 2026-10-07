"""Read-only source/result/curve audit. No packages, labels or training loaded."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
SESSION = HERE.parents[1]
RESEARCH = SESSION.parent
OLD = RESEARCH / '20261002_until22'


def read(p):
    return json.loads(Path(p).read_text('utf-8'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bind(p):
    return {'path': str(p), 'sha256': sha(p)}


def small(row):
    result = {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
    if 'fit_optimizer_traces' in row:
        result['optimizer_targets'] = []
        for target in row['fit_optimizer_traces']:
            trace = target['optimizer_trace']
            result['optimizer_targets'].append(dict(target=target['target'],
                evaluations=len(trace)-1, first=trace[0], penultimate=trace[-2],
                termination=trace[-1], kernel_theta=target['kernel_theta']))
    if 'selection_mixtures' in row:
        result['selection_mixtures'] = row['selection_mixtures']
    return result


def representatives(rows, settings, stage):
    if not rows:
        return []
    chosen = {0, len(rows)-1}
    for i, row in enumerate(rows):
        if row.get('epoch') in (settings.get('epochs'), 1):
            chosen.add(i)
        if 'target' in row and 'target_epochs' in settings:
            if row['epoch'] == settings['target_epochs'][row['target']]:
                chosen.add(i)
    for key in ('selection_wmape', 'inner_selection_wmape', 'inner_target_WMAPE'):
        groups = {r.get('target') for r in rows if key in r}
        for target in groups:
            ix = [i for i, r in enumerate(rows) if key in r and r.get('target') == target]
            if ix:
                chosen.add(min(ix, key=lambda i: rows[i][key]))
    return [small(rows[i]) for i in sorted(chosen)]


def modern_record(root, p):
    r = read(p)
    jobp = root / 'jobs' / p.name
    j = read(jobp)
    if r['status'] != 'completed' or r['source_hash'] != j['source_hash']:
        raise AssertionError('Result status/source mismatch: ' + str(p))
    sources = []
    for name, expected in j['source_files'].items():
        source = Path(j['source_directory']) / name
        actual = bind(source)
        if actual['sha256'] != expected:
            raise AssertionError('Frozen source changed: ' + str(source))
        sources.append({**actual, 'expected_sha256': expected})
    curvep = Path(r['curves_path'])
    c = read(curvep)
    settings = r['selected_settings']
    return dict(job_id=r['job_id'], module=r['module'], config=r['config'],
        source_hash=r['source_hash'], result=bind(p), job=bind(jobp),
        frozen_sources=sources, curves=bind(curvep), selected_settings=settings,
        fit_metrics=r['train_metrics'], inner_metrics=r['selection_metrics'],
        historical_outer_metrics=r['metrics'], delta_vs_same_W07=r.get('score_delta_vs_same_local_parent'),
        selection_rows=len(c['selection']), refit_rows=len(c['refit']),
        selection_representatives=representatives(c['selection'], settings, 'selection'),
        refit_representatives=representatives(c['refit'], settings, 'refit'),
        reported_model_sha256_not_revalidated=r.get('model_sha256'),
        model_package_opened=False, historical_outer_used_for_training=False)


def main():
    evidence = [bind(SESSION/'SUPERVISOR.txt'), bind(SESSION/'RESEARCH_PLAN.json')]
    for name in ('ADDITIVE_STOP_REVIEW.json', 'HISTORY_AUDIT.json'):
        evidence.append(bind(SESSION/'line_mechanism/independent_additive'/name))
    graphs = [
        (OLD/'tensor_anova.py', 'Learned target-specific univariate GELU main functions; separately learned tanh CP factors for orders2 and3; fixed fit quantile packet inputs. All internal maps and all head coefficients use AdamW together. No orthogonal ANOVA guarantee under correlated fields.'),
        (OLD/'model_common.py', 'Physical L1 using fixed fit denominators and affine target normalization; no serving clip for TensorANOVA; two-target mean WMAPE selects one joint epoch. Preprocessing/anchors rebuild at refit.'),
        (OLD/'queue_tensor_anova.py', 'Actual E250/E251 same seed and masks/main graph; E250 adds pair/triple internal maps and coefficients. E252 all-field mask and E253 residual origin also completed, not new alternatives.'),
        (SESSION/'snapshots/531383aefda18ae53f27/history_models.py', 'B02/HIST_A0-A2: fixed numerical raw+four hinges, fixed pair products and empirical fit-only projection. Learned coefficient surface with optional main-norm gate and coefficient roughness penalty. Exp output; joint physical L1 AdamW. Fixed basis is not learned independent field function.'),
        (SESSION/'snapshots/6e671eba029e4e27aa35/pressure_lad_child.py', 'B03/HIST_C0-C2: fixed raw+four hinge and orthogonal products; target schema and pressure replacement. Physical affine heads independently optimized by capped smooth-LAD IRLS plus quadratic penalty with objective acceptance. Not certified raw-LAD converged variable projection; no internal field-basis updates.'),
        (RESEARCH/'20261001_until20/direct_spline_factors.py', 'Fixed fit-X cubic spline inputs; learned main coefficients and learned low-rank pair factor coefficients; optional input-conditioned attention gates. Full-batch physical loss through exp; roughness/norm penalty and parent-mixture selection. Low-rank products and penalties already trained.'),
        (OLD/'interaction_gp.py', 'E255-E258: independent Gaussian-process conditional solve; fit-only marginal likelihood tunes field lengths/order variances/noise. Distinct-field covariance products up to order3 or additive order1; target schema/all-field/log-link controls. Not physical-LAD and not neural variable projection.'),
        (OLD/'interaction_kernel.py', 'Normalized sums of elementary symmetric products of univariate RBF covariance kernels; equality-only nominal field. Additive-versus-interaction contrast changes function capacity and optimized covariance dimensions.'),
        (OLD/'warm_convex_readout.py', 'Frozen warm13 bases with ADMM physical-LAD output optimization and residual/member origins; quadratic head penalty. Frozen basis, bounded convergence tests, no basis-function learning.'),
        (OLD/'rational_equation.py', 'Fixed polynomial/numeric-category products, learned rational denominator. Exact weighted implicit LAD LP followed by actual fit ratio-L1+sparsity acceptance; joint surrogate coefficient update, not exact physical-head elimination of a learned CP basis.'),
        (Path('D:/AI+钢铁/research/bold_search_20261002/hinge_origin_v8/hinge_model.py'), 'Source-only read here: adaptive mirrored hinge support-local growth, order<=3, hierarchical deletion and exact ridge refits already exist. Log-squared objective; nominal raw field is standardized as numeric in this implementation. No completed-result novelty claim from this source-only read.'),
    ]
    sources = [dict(**bind(p), personally_read_graph=desc) for p, desc in graphs]
    records = []
    for root in (OLD, SESSION):
        for p in sorted((root/'results').glob('*.json')):
            r = read(p)
            keep = r.get('module') in ('tensor_anova.py', 'interaction_gp.py', 'pressure_lad_child.py')
            keep |= r.get('module') == 'history_models.py' and r.get('config',{}).get('line') == 'surface'
            if keep:
                records.append(modern_record(root,p))
    prior = read(SESSION/'line_mechanism/independent_additive/HISTORY_AUDIT.json')
    spline_records = []
    for item in prior['records']:
        if item['job_id'].startswith('S2_C04'):
            for label in ('result', 'job', 'curves'):
                if sha(item[label]['path']) != item[label]['sha256']:
                    raise AssertionError('Old spline evidence drift: '+item['job_id'])
            for source in item['source_bindings']:
                if sha(source['path']) != source['expected_sha256']:
                    raise AssertionError('Spline source drift')
            r=read(item['result']['path']);c=read(item['curves']['path'])
            spline_records.append(dict(job_id=item['job_id'],result=item['result'],job=item['job'],curves=item['curves'],
                frozen_sources=item['source_bindings'],source_hash=item['source_hash'],config=r.get('config'),
                settings=r['selected_settings'],metrics=r['metrics'],selection_representatives=representatives(c['selection'],r['selected_settings'],'selection'),
                refit_present=bool(c.get('refit')), refit_representatives=representatives(c.get('refit',[]),r['selected_settings'],'refit'),
                curve_schema_note='Old spline curves contain selection path; do not invent a refit path when absent.'))
    byid={v['job_id']:v for v in records}
    pairs=[]
    for fold in ('dev0','dev1','dev2'):
        for interaction, additive, kind in (('E250_TargetSchemaTensorInteractions','E251_TargetSchemaAdditiveControl','neural_CP'),('E255_TargetSchemaInteractionGP','E256_TargetSchemaAdditiveGPControl','GP_covariance')):
            a=byid[interaction+'__'+fold];b=byid[additive+'__'+fold]
            pairs.append(dict(fold=fold,kind=kind,interaction=a['job_id'],additive=b['job_id'],
                interaction_fit_Time_MAE=a['fit_metrics']['mae'][1], additive_fit_Time_MAE=b['fit_metrics']['mae'][1],
                interaction_inner_Time_MAE=a['inner_metrics']['mae'][1],additive_inner_Time_MAE=b['inner_metrics']['mae'][1],
                historical_outer_score_gain=a['historical_outer_metrics']['score']-b['historical_outer_metrics']['score'],
                capacity_matched=False,optimizer_or_representation_lower_bound=False))
    report=dict(status='STOP_REPEAT_INTERACTION_GRAPH_SUPERVISION_BOUNDARY_UNRESOLVED',
        created_utc=datetime.now(timezone.utc).isoformat(),script=bind(__file__),evidence=evidence,
        personally_read_sources=sources,records=records,old_spline_records=spline_records,interaction_additive_contrasts=pairs,
        causal_boundaries=[
            'E250/E251 masks, additive hidden width16, fit packet quantiles, loss, seed261002, AdamW hyperparameters and maximum240/patience35 match. CP parameters only exist in E250: extra capacity and optimization coordinates co-vary with interactions.',
            'Time has10 active fields including nominal spout, Iron22 in both. Their parameters are target-specific, but common epoch selection and clipping across all parameters prevent claiming completely independent training or checkpointing.',
            'Main output parameters are allocated before factor parameters, so same seed produces matched initial main parameters. This does not eliminate optimization/capacity confounding after updates.',
            'E250 adds two independent CP sets, order2/order3, each field tanh(q W+b)-tanh(anchor W+b), shared rank coordinate over combinations. Interactions exclude repeated fields but are not empirically orthogonal to mains under correlated fit distribution.',
            'Parameter-count formula: additive=704*w+1410, additional CP=704*w+736 for width w=max(9,nominal_packet_width). Formula is source-derived; no package instantiated or exact nominal width claimed.',
            'Neural curves record weighted minibatch joint objective, not exact per-target whole-fit physical risk at serialized selection checkpoint. E250/E251 selection checkpoints are not serialized separately; final saved models are refit states.',
            'E255/E256 independent non-Adam conditional GP fit reproduces the adverse tested-additive pattern. Some hyperparameter optimizers reach45 iteration cap; neither global kernel optimum nor universal additive lower bound is established.',
            'B03 C0 versus B02 changes physical/exp link, optimizer, penalty and joint/target epoch selection together. It is not a same-graph optimizer-only control.',
            'Fixed hinge coefficient optimization, fixed spline low-rank products, conditional kernel solves, exact polynomial equation LP, hierarchical adaptive hinge/ridge and frozen warm-head LAD are all actual source coverage. Combining labels for those ideas alone creates no novelty.',
            'The prior fixed E212 certificate does not solve adaptive functions or certify old float32 executable checkpoint replay. Nominal fold-space collapse into offsets holds for seen categories; unknown-category extrapolation is not unique.',
            'No old-source exact physical-LAD head elimination plus accepted learned CP internal-basis updates was found in these personally read sources; bounded absence is not sufficient causal evidence or exhaustive coverage claim.'
        ],
        supported_cause='The tested additive restriction is consistently weak relative to interaction-inclusive function classes; added capacity and changed optimization dimensions remain coupled. Current evidence does not locate failure in a nonconverged CP output head.',
        gp_supervision_evidence=dict(
            source_pointer='E255 frozen snapshots/7a23506a396148fa1101/interaction_gp.py; identical current file SHA0c871683ad68f929f0c697393bf74414994e77dfa38e4ac868489f57b29123ba',
            X_statistics=dict(pointer='model_common.py:16-52; interaction_gp.py:62-65',
                rules='Only current-fit X: median imputation, numerical fit standard deviation floor1e-6, z clipping[-8,8]. n_bins0 gives raw numerical standardized channels without ramps. Fit category population builds onehot+unknown for mean; kernel receives raw category code but uses equality only. Iron21numeric+nominal; Time9numeric+nominal.'),
            y_statistics=dict(pointer='interaction_gp.py:54-66',
                rules='Identity E255/E256: target=y, center median fit y, scale std fit y floor1e-6, normalized target=(y-center)/scale. E258 separately changes target to log(y); no per-row relative-error weighting.'),
            mean_head=dict(pointer='interaction_gp.py:70-71',
                rules='Ridge(alpha=1) fit on standardized numerical channels and fit onehot+unknown, normalized target. Mean is fitted once separately by squared-error ridge, not jointly re-estimated with kernel under physical-L1.'),
            covariance=dict(pointer='interaction_gp.py:81-82; interaction_kernel.py:24-35',
                rules='sum order_weights[k]*elementary_symmetric_k(univariate_RBF_kernels)/comb(d,k) + WhiteKernel(noise=.03,bounds=.001..5e-1); alpha1e-6 diagonal jitter. Field length initialization2,bounds.5..40; order weights start.1 for main and.05 for higher,bounds.001..3. Nominal mismatch distance0/1.'),
            likelihood_and_readout=dict(pointer='interaction_gp.py:72-83,34-38',
                rules='GaussianProcessRegressor on normalized residual after Ridge. Optimizer minimizes Gaussian negative log marginal likelihood with gradient, L-BFGS-B max45/ftol1e-8. For covariance K, objective .5*r^T*K^-1*r+.5*logdet(K)+n/2*log(2pi). Mean query is ridge_mean+k(query,fit)*K^-1*r, then target affine decode. Conditional posterior mean equals median for fitted Gaussian model, but physical-LAD empirical risk is not the optimized Gaussian NLL.'),
            epoch_selection='Both targets fit independently; settings epochs1 is one completed fit, not one optimizer step. No inner labels choose kernel parameters; no inner best prefix. Refit rebuilds X/y stats and separately learns its own45-cap covariance.',
            runtime_reference=dict(**bind(Path('D:/python/Lib/site-packages/sklearn/gaussian_process/_gpr.py')),
                version='current installed sklearn1.8.0',
                pointers=['_gpr.py:305-312 negative LML optimizer','_gpr.py:353-368 Cholesky coefficient solve','_gpr.py:450 conditional posterior mean','_gpr.py:592-620 actual Gaussian log marginal likelihood'],
                limitation='Current installed runtime source was personally read to verify API semantics. Historical source bundles do not pin this library digest, so this is not a claim of byte-identical historical dependency.'),
            conclusion='Gaussian observation loss versus physical absolute-error objective is a concrete supervision boundary. Its novelty and relevance require root audit of completed Laplace/quantile/Student-t/kernel supervision; no new GP interaction graph or loss-only benefit is claimed here.'),
        new_model_proposal=None,
        one_conditional_forensic_prerequisite=dict(
            status='PROPOSAL_ONLY_NOT_IMPLEMENTED_NOT_A_MODEL_CANDIDATE',
            question='Does an identical serialized E250 refit internal CP basis have a substantial certified physical-LAD head gap on its exact original refit rows?',
            graph='Freeze existing E250 field_w/field_b/factor_w/factor_b, anchor/prep/mask/yc/ys. Expand existing GELU main hidden-minus-anchor columns and existing e2/e3 rank columns with exactly old sqrt(fieldcount),sqrt(rank),sqrt(combinations) normalization. Only bias/main_w/factor_coeff are linear readout coordinates. No new raw skip, order, rank, knot, field or basis added.',
            loss='Per target physical sum_i |yc_t+ys_t*A(theta)_i beta_t-y_it|/sum_i y_it; certified float64 LP with constraints and dual/stationarity checks. Old prediction is exact control; identical frozen columns+exact head is optimization-only contrast, never an executable float32 reproduction without checking it.',
            evidence_needed='Replay old refit preprocessing/rows and prediction first. Measure old and exact head actual whole-fit raw risk, numerical rank, coefficient size, backmapping and float32/float64 serving discrepancy. No query labels or epoch choices. Negligible/ill-conditioned gap stops variable-projection candidate; a useful stable gap only permits root reconsideration, not proves generalization.',
            epoch_selection='None in prerequisite; fixed historically selected E250 refit checkpoint. Do not call refit fit rows the old selection-fit checkpoint. Future model requires separate original-fit internal basis training and per-target inner-only prefix choice, with reused-dev label explicitly stated.',
            frozen_basis_control='The exact same E250 columns frozen throughout; old head and exact-LAD head. Only if supported later: accepted basis update arm must re-solve same exact head after each proposed internal-basis step and accept using actual optimized raw-fit risk, with frozen-basis LP control and equal original graph/budget. No rank/lr/penalty/seed scan.',
            why_not_implemented='This task authorizes source/result audit only. The unknown head gap remains researchable through this precise forensic question; it is not automatically a prohibition on research. Existing curves do not prove head nonconvergence is a root cause, and exact-head fitting may worsen already observed fit/inner gap. No training action or package load inferred.'),
        scope=dict(writes=str(HERE),old_trees_readonly=True,training_started=False,source_frozen=False,jobs_queued=False,
            model_package_loaded=False,new_fit_diagnostic_executed=False,labels_loaded=False,
            query_labels_used_in_fit=False,official_scores_used_for_training=False,external_data_weights=False,
            remote_or_paid_services=False,process_or_git_operations=False))
    (HERE/'INTERACTION_HISTORY_AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
    print(json.dumps(dict(status=report['status'],source_count=len(sources),modern_records=len(records),spline_records=len(spline_records),
        report_sha256=sha(HERE/'INTERACTION_HISTORY_AUDIT.json')),ensure_ascii=False))


if __name__=='__main__':
    main()
