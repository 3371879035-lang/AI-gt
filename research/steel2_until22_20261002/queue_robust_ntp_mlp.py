from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    review=json.loads((ROOT/'REVIEW_27.json').read_text('utf8'))
    if len(review['observed'])!=15 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=339:raise ValueError('Read actual ranked PC feedback first')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('robust_ntp_mlp_tests',{}).get('passed')!=7:raise ValueError('Missing contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    origins={n:ROOT/n for n in ('robust_ntp_mlp.py','model_common.py')};origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Immutable source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=28,jobs=15,new_configurations_and_controls=5,
      source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_27.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
      causal_rationale='RankedAttentionPC losesW07 .504/.424/.323 and its exactnoinferencecontrol3/3 .102/.187/.043. Featuremask/MIorder controls mixed; realenergydecrease notaccuracy. Earlier constructiveMLPbeatsitsflatcontrol3/3 butlosesparent, motivating a new dense optimization/conditioning origin ratherthan unchanged Attention/K/seed sweep.',
      mechanism='Custom RealMLP-TD-S-inspired 3x256 denseMish with learned input scales and neural-tangent parameterized weights/biases, zerooutputhead. Currentfitmedian/IQR with half-range fallback and zero constant channels, smooth bounded numerical inputs x/sqrt(1+(x/3)^2), nominalspout onehotunknown. Adam(.9,.95) scale/weight/bias lr multipliers6/1/.1 and authorlog-periodic256epochhorizon.',
      controls=['E314logTimeMSE versus E315sameinitializednetwork physicalTimeL1 isolates response-risk alignment, not an unrelated historical point model.',
        'E314 versus E316fixedinputscale changes only learnedconditioning; all initial weight values/capacity identical, optimizer scalingparameters excluded for fixed control.',
        'E314 versus E317unclippedrobustinputs changes smoothbound to identity while retaining currentfitmedian/IQR andsameinitializeddensearchitecture. Nominalonehot isneveran ordinal numericfield.',
        'E318currentfitphysicalOOFresidual L1 changes origin, center0/head0/epoch0EXACTparent. FitOOFresidual dependence acknowledged; not a deploymentteacher or unlearnedmedian shift. AllIronexactparent.'],
      objective='E314/E316/E317 use standardized logTime MSE as an explicitly mean-like coordinate risk; E315/E318 exactphysicalTime absolute risk scaled only by currentfit coordinate std. Selectepoch0..256 by innerphysicalTimeMAE, no earlystop before later scheduled phases. Outerrefit uses exactselectedepoch but ORIGINAL256epoch LR horizon and refitsallstatistics.',
      fit_boundary='Currentfitonlynumericstatistics/categorylevels/targetcoordinatecenterstd. Noqueryinputs/labels in fitstatistics/gradient/batchorder/ratehorizon. Innerselection labels choosecheckpoint only; outerquery truth neverpassed tofit. Noexternaldata/weights/syntheticaugmentation/rowtime/memory/official reward.',
      diagnostics='Read actualfit/innercurves acrosslog-periodicschedule; scalemin/maxactivation; bestepoch andlaterfit/querydivergence; exactMSE/L1/scaling/clippingcontrasts. Thisbranch containsnoPC orAttention; thoseopportunities remain but failedrecipes retired. Changes more than capacity: parameterization, conditioning, activation and optimizationclock all explicit.',
      primary_sources=['https://raw.githubusercontent.com/dholzmueller/realmlp-td-s_standalone/main/mlp.py','https://raw.githubusercontent.com/dholzmueller/realmlp-td-s_standalone/main/preprocessing.py'],
      author_differences='CustomTime-onlylog/physical/OOFresidualtargets, zeroresidualorigin, fit-onlymissingnumericfill, nominalexplicitunknownonehot, noauthorbinarycompression/all-channelcategoryscaling, includefinalshortbatch, innerTimeMAE ratherthanMSEcheckpoint, fixedepochouterrebuild. No fullRealMLP/benchmark/fullDream claim.',
      tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),tests_scope='ActualNTPformula/zerohead, sameinitializedcapacity, robustsmoothbounds/constants/nominal/queryscope, optimizerparameterpartition/rateclock andrealweight/scalelearning, physicalL1riskgradient, innerlabelgradientisolation/outerrebuild/reload, residualzero/budget/cancellation. Engineering success not scoregain.',
      resource='Existingverifiedownedcontroller,1.4GBconservativeestimate plusobservedRSS,5GBreserve andCPUheadroom, eachworker1thread. Not a measuredfull256epochpeak. Nootherprocess signals/newdaemon.',
      status='tested/frozen; dispatch after source publication; effects unknown',LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
      full_Dream_RSI_RRSI=False,full_RealMLP=False,code_designed_by_Codex=True,
      replay_limit='169prefix/170suffix reusedobservednodes; protected_unseen tiesstall_escape at .00021721944915669496 serialcostproxy; notproof ofsuperiorsearch/unseenworlds.')
    dest=ROOT/'BATCH_28_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate proposal')
    save(dest,proposal);jobs=[]
    arms=(('E314_RobustNTPLogMSE',{}),('E315_RobustNTPPhysicalL1',{'objective':'physical_l1'}),
          ('E316_FixedInputScaleControl',{'learned_scale':False}),('E317_UnclippedRobustControl',{'smooth_clip':False}),
          ('E318_RobustNTPOOFResidual',{'origin':'residual','link':'physical','objective':'physical_l1'}))
    for i,(eid,c) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='robust_ntp_mlp.py',config=c,
              root=str(ROOT),fold=fold,seed=261002,order=2700+i*3+j,source_directory=str(source),source_hash=digest,source_files=files,
              dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
              parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_27.json'),
              proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),exploration_policy=policy['selected_policy'],
              protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],claims_scope='LOCALONLY; customdenseNTP/currentfitconditioning, reuseddev, notfullpaperDream',
              official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_28.json',jobs);print(json.dumps(dict(frozen_jobs=len(jobs),source_hash=digest,dispatched=False)))

def dispatch():
    dest=ROOT/'BATCH_28_DISPATCH.json'
    if dest.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Authorization expired')
    jobs=json.loads((ROOT/'FROZEN_JOBS_28.json').read_text('utf8'));proposal=ROOT/'BATCH_28_PROPOSAL.json'
    for j in jobs:
        if j['proposal_sha256']!=sha(proposal):raise ValueError('Proposal changed')
        for n,d in j['source_files'].items():
            if sha(Path(j['source_directory'])/n)!=d:raise ValueError('Frozen source changed')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],proposal_sha256=sha(proposal),existing_controller_only=True))
    print(json.dumps(dict(dispatched=len(jobs),controller_action='existing daemon only')))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dispatch',action='store_true');dispatch() if parser.parse_args().dispatch else prepare()
