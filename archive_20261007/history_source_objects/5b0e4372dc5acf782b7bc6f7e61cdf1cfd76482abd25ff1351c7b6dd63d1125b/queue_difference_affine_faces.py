"""Priority structural geometry pilots on two existing matched folds."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    if not (ROOT/'REVIEW_33.json').exists():raise ValueError('Missing feedback')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('difference_affine_faces_tests',{}).get('passed')!=7:raise ValueError('Missing contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    originals={n:ROOT/n for n in ('difference_affine_faces.py','model_common.py')}
    originals['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in originals.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in originals.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Frozen source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=34,jobs=8,source_hash=digest,
        status='tested frozen priority geometric-learning pilots; effectunknown',
        feedback_sha256=sha(ROOT/'REVIEW_33.json'),selected_policy=policy['selected_policy'],
        rationale='Conditionalexpertsdev0 allbelowW07-.293/.194/.313/.222; learnedgate losesuniform, independentbodiesloseshared. Expertlocationscollapseandfit/querygap persistsdespitedensityimprovement. No gate/NLL/scale/seedrotation. Changefunctionclass to hardlearnedglobalinputfaces, nohiddenexpertbody/softweights/conditionaldensities.',
        mechanism='PositivephysicalTime via fit-local logmedian/std and 9numeric+nominalhistoricalTimeschema withn_bins0. Fit-onlyridge.5 logtrendinitializer and32input-rowcenters. Twoaffinesetsslope2c/intercept-||c||2 initiallyidentical, sofacecorrectionexactzero. Response standardizedlogtrend+(maxpositive-maxnegative)/sqrt(inputdim). AdamW physicalTimeL1/std directly learns slopes,boundaries/heightsandtrend, maxsubgradient. Finalstandardizedlogclip[-8,8] beforeexp. Bothsets allownonconvex piecewise interactions; noclaim globaloptimum/universalapproximation orfullMaxoutpaper.',
        controls=['E342LearnedDifferenceFaces vs E343FrozenOrientationControl freezes bothfaceslopes butlearnsheights/trend. Sameinitialstate/currentfitcenters, actualgeometricvsverticalpartitionlearning.',
            'E344PositiveFaceUpdateControl freezes entire negativeaffineset, learnspositivefaces+trend. It isNOT globallyconvexpredictor: subtractionoffixedconvexreferencecanremainnonconvex.',
            'E345LinearTrendControl usesonlycurrentfitridgeinitializer+physicallabelL1trendtraining, disablesallfaceupdates. Sameinitialparametersandphysicaloutput.'],
        fit_boundary='CurrentfitXonly centers/preprocessor/nominallevels; currentfitTimeonly ridge/logmedian/std/physicalstd/loss. Noqueryteacher/parentTime/full-dataweights/calibration. InnerselectionTimeMAEchooses0..220, initialridgecandidateexplicit. Outerfixedepochrebuildsallfitstats/centers/trend; epoch0is learnedlinearinitialization, notnewfacegain. Ironexactparent. Reuseddev0/dev1 notindependentworlds/untouchedconfirmation.',
        diagnostics='Readchosenepochincl0, positive/negativewinnercounts/directionmotion/difference/trendmotion, fit/querygap andfrozenorientation/positive-only/linearcontrols. Noactivefacecountorfitlossdecline-as-predictivesuccess. Ifepoch0wins,addedfacelearningdidnotgeneralize. Preservefamilyuncertainty, donotextendsamefaces/rate/seed blindly.',
        resource='8 smallpilotjobs4armsxdev0/dev1, existingverifieddaemon,dynamicCPU/RAM .9GBestimate+actualRSS, worker1thread/reserve5GB. Twoalreadyusedfolds initialscope notautomaticfollow-upseedrotation; no newdaemon/foreignprocess/Gitindexactions.',
        engineering='7 meaningfulinitialcancel/ridgereadout/bothgeometricgradients/realfrozencontrols/query/parent/innerlabel/refit/reload/epoch0/budget/cancelcontracts passed1.338s. Initialgeneric1..epochs guard changed beforefreeze tolegal0..epochs andexplicitinitialcurve, avoid known earlyselection artifact. Testscalarwarning only, nofailedassertion. Accuracyunknown.',
        tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),source_attribution=['https://arxiv.org/abs/1302.4389'],
        attribution_scope='Max-of-affines activationidea only; customglobalDC-likephysicalTime regression, nooriginaldropoutclassificationimplementation/externalweights/data.',
        LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
        full_Dream_RSI_RRSI=False,source_designed_by_Codex=True)
    p=ROOT/'BATCH_34_PROPOSAL.json'
    if p.exists():raise FileExistsError('Duplicate proposal')
    save(p,proposal);jobs=[]
    arms=(('E342_LearnedDifferenceFaces',{}),('E343_FrozenOrientationControl',{'mechanism':'frozen_orientation'}),
        ('E344_PositiveFaceUpdateControl',{'mechanism':'positive_updates'}),('E345_LinearTrendControl',{'mechanism':'linear_only'}))
    for i,(eid,c) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='difference_affine_faces.py',config=c,
                root=str(ROOT),fold=fold,seed=261002,order=-3400+i*2+j,source_directory=str(source),source_hash=digest,source_files=files,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
                parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
                feedback_sha256=sha(ROOT/'REVIEW_33.json'),proposal_sha256=sha(p),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
                claims_scope='LOCALONLY/learnedgeometricplanes/twoexistingfolds;notconfirmed/fullDream',official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_34.json',jobs);print(json.dumps(dict(frozen_jobs=8,source_hash=digest,dispatched=False)))

def dispatch():
    out=ROOT/'BATCH_34_DISPATCH.json'
    if out.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Expired')
    jobs=json.loads((ROOT/'FROZEN_JOBS_34.json').read_text('utf8'))
    for j in jobs:
        if j['proposal_sha256']!=sha(ROOT/'BATCH_34_PROPOSAL.json'):raise ValueError('Changedproposal')
        for n,d in j['source_files'].items():
            if sha(Path(j['source_directory'])/n)!=d:raise ValueError('Frozen sourcechanged')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicatejob')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],proposal_sha256=sha(ROOT/'BATCH_34_PROPOSAL.json'),existing_daemon_only=True))
    print(json.dumps(dict(dispatched=8,existing_daemon_only=True)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');dispatch() if p.parse_args().dispatch else prepare()
