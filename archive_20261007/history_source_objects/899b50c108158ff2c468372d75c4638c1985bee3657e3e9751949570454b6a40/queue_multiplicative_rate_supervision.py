"""Freeze multiplicative supervision and exact stopped-gradient controls."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    if not (ROOT/'REVIEW_35.json').exists():raise ValueError('Missing feedback')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('multiplicative_rate_supervision_tests',{}).get('passed')!=7:
        raise ValueError('Missing tested gradient contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    originals={n:ROOT/n for n in ('multiplicative_rate_supervision.py','projection_ridge_response.py','model_common.py')}
    originals['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in originals.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in originals.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Frozen source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=36,jobs=6,source_hash=digest,
        status='tested frozen changed supervision pilots; effectunknown',feedback_sha256=sha(ROOT/'REVIEW_35.json'),
        selected_policy=policy['selected_policy'],
        rationale='Projectionlearning improvesfixed/additivecontrols by~1.1-1.37localpoints but W07-.302/-.360; curvature effectmixedtiny. Preserveobservedstructuralmechanism butchangesupervisiongraph insteadofcounts/knots/rates/seeds. Fit-onlyIron information might learnbetterTime interactions viaidenticalmultiplicativefactorization.',
        mechanism='Timeprojection branch onnine declarednumericfields+nominalspout; independentrateprojection branch onall21numericfields+nominalspout. Fit-onlylinearlograte initializer uses observedIron/Time, notinferredquerylabels. Two12-ridge/13-basislearnedprojectionfunctions. PhysicalauxiliaryIron=Time*rate. ObjectiveTimeMAE/stdTime+IronMAE*meanTime/(meanIron*stdTime) plus.001 coefficientcurvature; equal WMAPE target tradeoff(up to commonfactor), targetmeans fitonly. Rate learning usesIron productrisk, not directrateMAE; rateMAE isfitdiagnosticonly.',
        controls=['E350jointproduct Ironobjectivebackpropagates intoTime andrate.',
                  'E351stopTimegradient retainsactualIron/ratelearning butdetachesTime inIronproduct. SeparategradientclippingpreventsrategradientsalteringTime update.',
                  'E352Time-only doesnotuseauxiliaryIronobjective. SameinitialTimeparameters/output; E351andE352Timepredictionsexactinengineeringtests despiteactualrateupdates. InnercheckpointchoiceTimeMAEonly, noouterlabels.'],
        fit_boundary='Currentfitstatistics/trend/ratio/labels only. Noquerytruth inratio/fit/refit/initializer, nooldweights/deploymentteacher/OOFshift/calibration/officialreward. Outerfixedepoch rebuildscurrentfitmeanratios/branches; epoch0legal initializer. ParentTimeunused anddeployedIronexactparent; auxiliaryIrontrainingMAEdoesnotmean improveddeployedIron. Observedratio isalgebraictrainingtarget notnewcausalphysicsclaim.',
        diagnostics='ActualTimeandrateprojection/functionmotion, fitTime/queryTime, auxiliaryIronfitMAE separatelyfromdeployedIron, matchingjoint/stop-Time/Time-only controls. IfdetachedcontrolsameTimebaseline andjointfails, feedbackhasnotgeneralized. Noautomaticweight/ratio/seedrotationofclearnegative. Reuseddev0/dev1notindependentworlds/untouchedconfirmation.',
        tests_passed=7,tests_seconds=1.294,tests_sha256=sha(ROOT/'TEST_REPORT.json'),
        engineering='ExactproductTimegradient, actualIronlabelmutationaffectingTimeonlyviajointcoupling, bitwiseTime-only/stop-Timecausalisolation withratelearning, query/parent/isolation, innerlabel/refitrate/reload/epoch0/budget/cancelcontracts passed. Accuracyunknown.',
        resource='Sixpriorityinitialpilots3armsx2existingfolds; existingverifieddaemon,1.1GBestimate+actualRSS/worker1thread/reserve5GB. NootherAI actions ornewdaemon.',
        LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
        full_Dream_RSI_RRSI=False,source_designed_by_Codex=True)
    p=ROOT/'BATCH_36_PROPOSAL.json'
    if p.exists():raise FileExistsError('Duplicate proposal')
    save(p,proposal);jobs=[]
    arms=(('E350_MultiplicativeIronTimeSupervision',{}),
          ('E351_StopTimeGradientControl',{'mechanism':'stop_time_gradient'}),
          ('E352_TimeOnlySupervisionControl',{'mechanism':'time_only'}))
    for i,(eid,c) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='multiplicative_rate_supervision.py',config=c,
                root=str(ROOT),fold=fold,seed=261002,order=-3600+i*2+j,source_directory=str(source),source_hash=digest,source_files=files,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
                parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
                feedback_sha256=sha(ROOT/'REVIEW_35.json'),proposal_sha256=sha(p),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
                claims_scope='LOCALONLY/producttargetsupervision/twoexistingfolds;notconfirmed/fullDream',
                official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_36.json',jobs);print(json.dumps(dict(frozen_jobs=6,source_hash=digest,dispatched=False)))

def dispatch():
    out=ROOT/'BATCH_36_DISPATCH.json'
    if out.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):
        raise ValueError('Expired authorization')
    jobs=json.loads((ROOT/'FROZEN_JOBS_36.json').read_text('utf8'))
    for j in jobs:
        if j['proposal_sha256']!=sha(ROOT/'BATCH_36_PROPOSAL.json'):raise ValueError('Changedproposal')
        for n,d in j['source_files'].items():
            if sha(Path(j['source_directory'])/n)!=d:raise ValueError('Frozen sourcechanged')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicatejob')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],
        proposal_sha256=sha(ROOT/'BATCH_36_PROPOSAL.json'),existing_daemon_only=True))
    print(json.dumps(dict(dispatched=6,existing_daemon_only=True)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');dispatch() if p.parse_args().dispatch else prepare()
