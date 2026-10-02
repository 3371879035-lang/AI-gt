"""Freeze genuine response-learning pilots; admission by existing controller."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    if not (ROOT/'REVIEW_34.json').exists():raise ValueError('Missing causal feedback')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('projection_ridge_response_tests',{}).get('passed')!=7:
        raise ValueError('Missing engineering contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    originals={n:ROOT/n for n in ('projection_ridge_response.py','model_common.py')}
    originals['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in originals.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in originals.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Immutable source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=35,jobs=8,source_hash=digest,
        status='tested frozen response-learning pilots; predictive effects unknown',
        feedback_sha256=sha(ROOT/'REVIEW_34.json'),selected_policy=policy['selected_policy'],
        rationale='Hardlearned faces improve own weak linear/frozen-direction controls but remain W07-1.50/-1.59 points, fitTime6.47/6.31s. Not justfit/queryoverfit: functionalfitinsufficient. Change to globallysupervised smooth ridge-function projections, no hardmax localwinningcompetition and noface/rate/seedrotation.',
        mechanism='Twelve learnedunit directions onnine historicalnumericTimefields, thirteen fixedGaussianRBFknots perprojection, learnedresponsecoefficients andfit-localridge-logtrend. PhysicalTimeL1/std plus.001 second-difference coefficientcurvature, AdamW. Exp of currentfitlogmedian/std normalizedlogclip[-8,8]. Nominalspout onehot enterslineartrend, notnumericprojection. Currentfitinitializer islinearTimeRidge.5, allresponsecoefficientszero initially. NotfullsequentialPPR/smoother orBayesianposterior.',
        controls=['E346learneddirection versus E347identicaldirectionparametersfrozen; sameinitcoefficients/trend/output.',
                  'E348additiveaxisgeometry versuslearnedmixing: axesinstead ofrandom initialdirections, samezeroheadinitialoutput butnotidenticaldirections. Testslearnedjointinteractions vsadditiveseparablebasis.',
                  'E349exactinitialparameters/no-curvaturepenalty vsE346: isolatesfunctioncoefficientregularization, notclaimsindependentworlds.'],
        fit_boundary='CurrentfitX preprocessing/nominallevels, currentfitTime logcenter/std/ridgeinitializer/loss; randomdirectionsseedfixednoouterselection. InnerselectionTimeMAEchooses0..250, outerfixedepochrefitrebuilt. ParentTimeunused; Ironexactmatchingparent. Noquerytruth, oldweights, full-dataOOFcalibration, officialreward or externaldata/weights.',
        diagnostics='Actualdirectionmotion/coefficientcurvature/ridgeoutputmotion, fit-querygap and samefoldmechanismcontrols. Epoch0meansaddedprojectionlearningfailedtosurpasscurrentfitlinearinitalizer. Reuseddev0/dev1notindependentworlds/untouchedconfirmation. Donotconvertweakcontrolgain intoparentgain. Ifallnegative, changefunctionclass/learning, notautomaticseed/count/smoothnesssweep.',
        resource='Fourarmsxdev0/dev1 eightinitialshortpilots withpriority-3500 onward. Existing verifieddaemononly; actualCPU/RAMadmission/.9GBestimate/reserve5GB/thread1; neverpause/stopforeignAI.',
        tests_passed=7,tests_seconds=1.688,tests_sha256=sha(ROOT/'TEST_REPORT.json'),
        engineering='Exactinitial/controloutputs, finite-difference directionderivative andcurvature, actuallearnedprojection/functionupdates, truefrozencontrols, query/parent/populationisolation, innerlabel/fitrefit/reload/epoch0/budget/canceltests passed; predictivegainunknown.',
        source_attribution=['https://sites.stat.washington.edu/wxs/Learning-papers/projection-pursuit-regression.pdf'],
        attribution_scope='Projectionpursuit sumofridge-functions idea only; customjointgradientphysicalL1 model, notpaperfullreproduction.',
        LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
        full_Dream_RSI_RRSI=False,source_designed_by_Codex=True)
    p=ROOT/'BATCH_35_PROPOSAL.json'
    if p.exists():raise FileExistsError('Duplicate proposal')
    save(p,proposal);jobs=[]
    arms=(('E346_LearnedProjectionResponse',{}),('E347_FrozenProjectionControl',{'mechanism':'fixed_projection'}),
          ('E348_AdditiveAxesControl',{'mechanism':'additive_axes'}),('E349_NoCurvatureControl',{'mechanism':'no_curvature'}))
    for i,(eid,c) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='projection_ridge_response.py',config=c,
                root=str(ROOT),fold=fold,seed=261002,order=-3500+i*2+j,source_directory=str(source),source_hash=digest,source_files=files,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
                parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
                feedback_sha256=sha(ROOT/'REVIEW_34.json'),proposal_sha256=sha(p),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
                claims_scope='LOCALONLY/smoothlearnedprojections/twoexistingfolds;notconfirmed/fullDream',
                official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_35.json',jobs);print(json.dumps(dict(frozen_jobs=8,source_hash=digest,dispatched=False)))

def dispatch():
    out=ROOT/'BATCH_35_DISPATCH.json'
    if out.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):
        raise ValueError('Expired authorization')
    jobs=json.loads((ROOT/'FROZEN_JOBS_35.json').read_text('utf8'))
    for j in jobs:
        if j['proposal_sha256']!=sha(ROOT/'BATCH_35_PROPOSAL.json'):raise ValueError('Changed proposal')
        for n,d in j['source_files'].items():
            if sha(Path(j['source_directory'])/n)!=d:raise ValueError('Frozen source changed')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],
                 proposal_sha256=sha(ROOT/'BATCH_35_PROPOSAL.json'),existing_daemon_only=True))
    print(json.dumps(dict(dispatched=8,existing_daemon_only=True)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');dispatch() if p.parse_args().dispatch else prepare()
