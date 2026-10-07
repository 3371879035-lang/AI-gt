"""Tested source freeze before publication; dispatch once to existing controller."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,argparse
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
    review=json.loads((ROOT/'REVIEW_29.json').read_text('utf8'))
    if len(review['observed'])!=15 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=369:raise ValueError('Read actual boost evidence first')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('warm_convex_readout_tests',{}).get('passed')!=7:raise ValueError('Missing convex readout tests')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    names=('warm_convex_readout.py','expert_residual_gp.py','expert_kernel.py','laplace_kernel.py','centered_gp.py','fit_centered_kernel.py','member_objective.py','model_common.py')
    origins={n:ROOT/n for n in names};origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest();source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Immutable source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=30,jobs=15,new_configurations_and_controls=5,source_hash=digest,
        feedback_sha256=sha(ROOT/'REVIEW_29.json'),previous_global_basis_evidence_sha256=sha(ROOT/'REVIEW_20.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
        causal_rationale='NativeIrontrendtrees fit15.65-16.23kg/query22.40-23.15, W07loss.246-.285; Ordered/Plain andlogrisk contrastsmixed. RawIronOOFresidual0/4/271 gives0/-.001497/-.050139; Timealsofails. No treeiteration/depth/rate/seedrotation. EarliercurrentfitwarmglobalGaussianbasis suppressedsignal1e-6/df.001. Replace likelihoodposterior/whole-networkupdates with per-expert convexphysicalreadout, keep learnedbodyinteractions and originalmemberanchor.',
        mechanism='Thirteen supervised current-fit W07 experts supply individually frozen hidden+physicalmedian groups. Each head predicts an additive deviation from its OWN in-fit physical prediction. Currentfitmeans/std,clip8 andbalanced sqrt(groupdim) basis, intercept with1e-4relativepenalty, Timephysicalstdnormalize. Fit meanabsoluteerror+lambda/2*wDw,lambda.01 fixed before outcomes. ADMMrho1,max200,tolerance1e-5; exactCholeskysubproblem, recordedprimal/dual/stationarity/objective; finitecapreportedhonestly. Median of adapted members is deployment; independentmeanaggregation control uses identicalheads.',
        controls=['E324WarmMemberPhysicalLAD versus E325samebasis/anchor/penalty normalizedsquarederrorridge(analyticnormal-equation), onlyreadoutrisk/optimizerchanges.',
            'E326Frozen13ExpertControl exactsamefit/checkpoints/currentfitbasis withzerohead; median13subset isNOT full19W07 or matchingparent and may differalready. E324-vsE326gain separately reportedfromW07.',
            'E327WarmMemberLADMean samecoefficients asE324 butmeanratherthanmedian aggregation; exactheadidentity verified.',
            'E328WarmOOFResidualLAD replacesownmemberanchor target with lawfulphysicaly-parentOOF, predictions parent+aggregatedheads. Samecurrentfitexpert features; sharedOOFparentdependence and in-fit supervisedrepresentation acknowledged. Frozenresidualheadexactparent tested, noquerytruthteacher.'],
        fit_boundary='Eachstagecheckcheckpoint/source/metadataSHA andorderedfit/queryIDs using auditedFitFeatures. No all-datadeployment checkpoints; outerrefit loads separateouterfit checkpoints/rebuildsfeaturestatistics/scalebasis/readouts. Onlycurrentfit labels enter normalization/headobjective. No query/selectionlabels optimize orchoose ADMMiteration/penalty; selectionlabelAPI deliberatelyignored andrecorded. Epoch1meansoneconvexheadfit, not neuralepoch. Querypopulationcannotfitstats orweights. Ironexactparent.',
        learning_boundary='Allnetworkparametersfrozen, onlynewconvexreadoutcoefficientslearn; physicalmedianoutput plusnormalizedlinearhiddenbasis correction, not replacementnetworkactivation orW07 calibration. Individualexpertin-fitresiduals may underestimate OOFerrors and overfit; this is a hypothesis notalreadyconfirmedadvantage.',
        diagnostics='Readactualheadobjectives/primal/dual/stationarity/iterations/convergence for all13members andbothstages, queryphysicalMAE, realreadoutmotion, exactfrozen/ridge/meancontrols andW07. PreserveincompleteADMMconvergenceaslimitation. NoK0/K1/K3because thisbranch hasnoPC; Attention/jointPC opportunities require genuinely different learning mechanisms later.',
        status='tested and independently frozen; dispatch after source/aggregate publication; effects unknown',tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),
        resource='Existing verified owneddaemon only, conservative1.6GB estimate/observedRSS/5GBreserve/CPUheadroom, eachworker1thread. Perexpert<=~418dimCholesky, sequentialheads withinworker; no pooled2957-squarefactor. Noforeignsignals/files/index/HEAD.',
        LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,full_Dream_RSI_RRSI=False,code_designed_by_Codex=True,
        replay_limit='Finiteobserved-prefix policy mutation scheduling only; not an autonomous arbitrary code generator ornewuntouchedworld.',
        no_external_data_weights=True,no_RL_paidAPI_GPU_or_automatic_submission=True)
    dest=ROOT/'BATCH_30_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate proposal')
    save(dest,proposal);jobs=[]
    arms=(('E324_WarmMemberPhysicalLAD',{}),('E325_WarmMemberRidgeControl',{'risk':'ridge'}),('E326_Frozen13ExpertControl',{'risk':'frozen'}),('E327_WarmMemberLADMean',{'aggregation':'mean'}),('E328_WarmOOFResidualLAD',{'origin':'residual'}))
    for i,(eid,c) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='warm_convex_readout.py',config=c,root=str(ROOT),fold=fold,seed=261002,order=2900+i*3+j,source_directory=str(source),source_hash=digest,source_files=files,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),requires_warm_experts=True,warm_manifest_sha256=sha(ROOT/'data/warm_experts'/fold/'manifest.json'),
                feedback_sha256=sha(ROOT/'REVIEW_29.json'),proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],claims_scope='LOCAL ONLY; per-expert physical convex head; notfullW07/PC/Dream;reuseddev',official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_30.json',jobs);print(json.dumps(dict(frozen_jobs=len(jobs),source_hash=digest,dispatched=False)))
def dispatch():
    dest=ROOT/'BATCH_30_DISPATCH.json'
    if dest.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Authorization expired')
    jobs=json.loads((ROOT/'FROZEN_JOBS_30.json').read_text('utf8'));p=ROOT/'BATCH_30_PROPOSAL.json'
    for j in jobs:
        if j['proposal_sha256']!=sha(p):raise ValueError('Proposal changed')
        for n,d in j['source_files'].items():
            if sha(Path(j['source_directory'])/n)!=d:raise ValueError('Frozen source changed')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],proposal_sha256=sha(p),existing_controller_only=True));print(json.dumps(dict(dispatched=len(jobs),existing_controller_only=True)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');dispatch() if p.parse_args().dispatch else prepare()
