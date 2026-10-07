"""Freeze support-selection learning; only the existing owned daemon executes."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
    review=json.loads((ROOT/'REVIEW_30.json').read_text('utf8'))
    if len(review['observed'])!=15 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=384:raise ValueError('Read actual convex outcomes first')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('sparse_expert_readout_tests',{}).get('passed')!=7:raise ValueError('Missing sparse LP contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    names=('sparse_expert_readout.py','warm_convex_readout.py','expert_residual_gp.py','expert_kernel.py','laplace_kernel.py','centered_gp.py','fit_centered_kernel.py','member_objective.py','model_common.py')
    origins={n:ROOT/n for n in names};origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest();source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Immutable source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=31,jobs=15,new_configurations_and_controls=5,source_hash=digest,
        feedback_sha256=sha(ROOT/'REVIEW_30.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
        causal_rationale='MemberquadraticLAD W07-.016340/-.006725/-.003440, subsetcontrolgain2/3only. RidgeW07-.017470/+.003353/+.000919, OOFquadraticLAD-.010455/-.012303/+.006363. All234LADheadstages reach200without declaredconvergence; no exactoptimality/familyfailureclaim orADMMiteration/seedgrid. ChangequadraticshrinkagetoL1supportselection and nativeLPprimal/dualcertifiedrisk. Separatepenalty/basis/origin controls, actualnumericallearningratherthan unchangedparameterrotation.',
        mechanism='Per-expert supervised current-fit frozen W07 hidden+physicalmedian bases. Center/std/clip8/sqrt(groupdim) as sameauditeddesign. Fit meanphysicalabsoluteerror normalizedbycurrentfitTime std plus.01sum|noninterceptcoefficients|. Interceptunpenalized. NativeSciPyHiGHS LP representsresidualandslopemagnitudes withnonnegativeepigraphvariables, threads1/maxiter10000/time_limit60seachhead/feasibility1e-7. Requireoptimalstatus, actualobjective equality/primalfeasibility/dualitygap/stationarity/complementarity<=1e-6. Nonoptimalfailclosed, notusablepredictiveevidence. Median adaptedmembers deploy.',
        controls=['E329WarmSparsePhysicalLAD versus E330samebasis/anchor LPwithzeroL1penalty isolatescoefficient supportselection. Sameunpenalizedintercept/currentfitbasis/protocol. Not comparingL1againstoldquadratic as single-scalarrotation.',
            'E331PredictionOnlySparseControl uses onlyeachfrozenmemberphysicalprediction, sameanchoredheadLP/risk/penalty/median; nohiddeninputbasis. Featurestandardization/balancing recomputesunderreducedbasis, so representation/capacitycontrast not one scalar ablation.',
            'E332WarmSparseOOFResidualLAD targetlawfulcurrentfit y-parentOOF andpredictionparent+medianheads. Samebases/protocol; shares OOFdependencies and supervisedfitfeaturelabels. NotexactfullW07readoutretrain.',
            'E333RawTimeSparseLAD standalonehistoricalTimeschema9numeric+nominallevels, no warmcheckpoints, currentfitmedianTimeanchor. SameLP/risk/class, differentstart/representation; notawarmhead-onlyablation. Unknowncategoricallevels explicit andcurrentfitonly.',
            'E329 versus historicalE326Frozen13ExpertControl exactsamecheckpoint/FitFeatures/source/hash/protocol/seed/fitrows andmediananchor; fullW07comparison separately. SparseLPrisk/intercept differsfromE324finitequadraticADMM, so NOT exact re-solve or algorithm-equivalenceclaim.'],
        fit_boundary='Currentfit labels onlydefine targetscale/rawbaseline/headobjective; warmcheckpoint/source/metadataSHA andorderedfit/query IDsvalidated. Currentfitfeaturemeans/scales rebuilt perstage. Noquery/selectiontruth optimizes/checkpoints/LPpenalty/support/orcalibration. Epoch1meansoneanalyticLPfit, notNNepoch. Outerrefit uses separateouterfit checkpoints, nofull-data deploymentteacher. RawTimefeatureprior comeshistoryarchitecture, notlabeltime. Ironexactparent.',
        diagnostics='ReadoptimalLP status/objective/primaldual/certificate, nonzeroslopes andlatentversuspredictiononly/dense/raw/OOF contrasts, physicalfit/queryerrors, actualheadmotion. Preserve failures and do notpublishqueryrows. OldADMMnonconvergence remainsunresolved; newL1objective is aseparate structural support-selection hypothesis, nottheoldquadraticoptimum. NoPCsamecheckpointdiagnosticforthisbranch; futureAttention/PC requires newmechanism.',
        engineering='SevenactualLPmedian/outlier/KKT/duality/sparsity/densecontrol/frozenbasis/querytruth/population/refit/serialized/equivparent/scope/failclosed/cancelcontracts passed beforefreeze. Initialfixtureexpected12rawchannels mistakenlyignoredthirdcategory; testfixed toassert9numeric+fitnominallevels+unknown. No scientificjobsourcewasfrozenuntilalltests passed.',
        resource='Existingrestored verifiedowneddaemon only. Estimated1.8GB plusobservedRSS/5GBreserve/CPUheadroom, everyworker1thread. PerexpertLP sequential, no pooled2957dimfactor. NativeSciPyalreadyinstalled, no newdependencyinstall/download/API/GPU. OtherAI files/processes/index/HEADuntouched.',
        tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),status='tested independently frozen; publish before single dispatch; actual effects unknown',
        LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,full_Dream_RSI_RRSI=False,code_designed_by_Codex=True,
        replay_limit='Only knownobservedprefix policy mutations; reuseddevnodesnotindependentworlds. Finite schedulingrewardnotofficialscore orproof ofcompleteautonomous research.')
    dest=ROOT/'BATCH_31_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate proposal')
    save(dest,proposal);jobs=[]
    arms=(('E329_WarmSparsePhysicalLAD',{}),('E330_WarmDenseLADControl',{'penalty':'none'}),('E331_PredictionOnlySparseControl',{'basis':'prediction'}),('E332_WarmSparseOOFResidualLAD',{'origin':'residual'}),('E333_RawTimeSparseLAD',{'representation':'raw'}))
    for i,(eid,c) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            job=dict(job_id=eid+'__'+fold,experiment_id=eid,module='sparse_expert_readout.py',config=c,root=str(ROOT),fold=fold,seed=261002,order=3000+i*3+j,source_directory=str(source),source_hash=digest,source_files=files,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_30.json'),proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],claims_scope='LOCALONLY;certifiedsparseLPsupportselection/reuseddev;notoldquadraticrepair/fullDream',official_scores_used_for_fit_calibration_or_reward=False)
            if c.get('representation','warm')=='warm':job.update(requires_warm_experts=True,warm_manifest_sha256=sha(ROOT/'data/warm_experts'/fold/'manifest.json'))
            jobs.append(job)
    save(ROOT/'FROZEN_JOBS_31.json',jobs);print(json.dumps(dict(frozen_jobs=len(jobs),source_hash=digest,dispatched=False)))
def dispatch():
    dest=ROOT/'BATCH_31_DISPATCH.json'
    if dest.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Authorization expired')
    jobs=json.loads((ROOT/'FROZEN_JOBS_31.json').read_text('utf8'));p=ROOT/'BATCH_31_PROPOSAL.json'
    for j in jobs:
        if j['proposal_sha256']!=sha(p):raise ValueError('Proposal changed')
        for n,d in j['source_files'].items():
            if sha(Path(j['source_directory'])/n)!=d:raise ValueError('Frozen source changed')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],proposal_sha256=sha(p),existing_controller_only=True));print(json.dumps(dict(dispatched=len(jobs),existing_controller_only=True)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');dispatch() if p.parse_args().dispatch else prepare()
