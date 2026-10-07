"""Freeze crossfit routing and exact global control; use existing owned daemon."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,argparse,psutil
from controller import save
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def prepare():
    if (ROOT/'BATCH_44_PROPOSAL.json').exists():raise FileExistsError('Already prepared')
    tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf8'))['crossfit_disagreement_routing_tests']
    if tests['passed']!=7 or tests['source_sha256']!=sha(ROOT/'crossfit_disagreement_routing.py') or tests['tests_sha256']!=sha(ROOT/'test_crossfit_disagreement_routing.py'):raise ValueError('Tests unbound')
    feedback=ROOT/'REVIEW_43B.json'
    if len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=512:raise ValueError('Unreviewed corrected learning feedback')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    origins={n:ROOT/n for n in ['crossfit_disagreement_routing.py','member_objective.py','model_common.py','projection_ridge_response.py']}
    origins['experiment_worker.py']=ROOT/'routing_worker_template.py'
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest();src=ROOT/'snapshots'/digest[:20];src.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        dest=src/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=now(),batch=44,jobs=2,source_hash=digest,feedback_sha256=sha(feedback),
        status='tested frozen conditional crossfit expert-routing; predictive gain unknown until actual results',
        causal_rationale='Repaired sequential attention all12 fail samefold W07. Sparse field selection loses open and dense bothfolds; fields discarded despite active mask learning. Existingscratch networks often fail learning/genericization and warmbody/output-head edits use current-fit member outputs that are in-sample. Preserve lawful already-learned13-expert functions, then learn conditional disagreement response using individually out-of-fit teacher predictions. This changes actual supervision features and routing, not another failed seed/steps/penalty round.',
        mechanism='For each innerselection or fixedouterrefit currentfit set, split3folds. Each of13 declared ownofficialteacher recipes trains fromscratch on each complement using its own inner stopping and freshcomplementrefit. Heldout row features are queryonly; labels excluded from ALL teachertraining/stopping/targetstats. Join 39fold-member predictions into exactonce perrow OOF matrix. Center members by same-row mean, so the routed function contains within-row expertdisagreement, no common learned level shift. Supervise actual physicalTime L1 on W07OOF parent plus unbounded signedinput-gate dotdisagreement/sqrt13. Gate has fit-onlycanonicalTimeschema+nominalonehot,16tanh units and13outputweights initializedzero; no extra raw-target bypass. Rawinput-conditioned weights canlearn extrapolation beyond convex blends; no imposed tinycorrection/amplitude cap. All servingmemberfunctions are separate lawfullycurrentfit-trained13warm checkpoints, NOT deployment/full-dataweights for validation.',
        exact_control='Each job also learns an independent globallyshared13signedweight vector over identical crossfitdisagreement/parent/target/scales. Control andconditional optimizers have disjoint parameters and separatelyclipped gradients, avoiding gradientnormcoupling. Each choosesepoch0..160 by its OWN innerTimeMAE only. Bothfixedbudgets rebuilt onoutercurrentfit; savedselfcontainedmodel serves both; workercomputes outercontrolmetrics afterward solelydiagnostic. Noouterchoice betweencontrol/context. Epoch0 bitwiseW07 parent bothroutes.',
        distinction_from_history='Memberobjective/SAM edit warmbodies andcoupling of raw expertoutputs, with in-fit ownteachertrainingfeatures. Convex/sparsehead arms edit frozenhidden readouts andaggregate median/mean. Thislearns input-conditioned signeddisagreementweights on member-wise crossfit features andkeeps pretrained-on-own-fit expert responsefunctions unchanged. Customfinitefamily design, not fullpaper/Dream arbitraryselfcode. OriginalW07OOF fitdependencies remain, and canonicalpool is13/19 only.',
        data_boundary='Everyteacher heldout row excluded from training/complementinnerstop. Outerquery labels neverpassed to refit/teacher/routing/memory/epoch/calibration. Innerselectionquery labels onlyselectgateepochs, notfitweights/teacher. Recipearchitecture/maxbudget fromregisteredfit-localsource, ownsubfoldchosenepochs freshlybuilt. Canonical13serving checkpoints checkSHA/orderfitIDs/source/metadata andfull-data/query-contamination flags; separatelyloaded forselection/refit. Fitpreprocessing/residualscale rebuild; other-targetexactparent; noofficialfit/reward/externaldataweights/RL/testreverseengineering/rowchanges.',
        diagnostics='Perteacher crossfit membershipSHA,owninner/finalepochs/trainarraySHA/source/recipeSHA/coverage exactlyonce; OOFdisagreement std; eachrouteOOF-featurefitMAE andinnerMAE; actualinputgatevariation/signedweights; servingtrainMAE is in-fitmembervalues and must not be mistaken for OOFgatefit accuracy. Same-sourceglobalcontrol final/innermetrics andepoch/saveload, matchingfoldW07. Existingdev0/dev1 reused, no untouchedconfirm/new-world claim.',
        tests=tests,engineering_only=True,resource='ExistingPID2228 only;1.3GB conservativefuturepeak/observedRSS/5GBreserve/CPUheadroom/eachworker1thread. Real auditedteacher engineering1377rows/3fold3epoch one-member test~.381GB/~1.53s, notfull78fit runtime/peak/effect bound. Actual13-member39rebuilds selection and39refit, twojobs dynamic; canfinishalreadyactive after22 checkpoint. OtherAI untouched.',
        stop_rule='No global-versuscontext outerpicking or width/rate/seed grid; negativeinputrouting evidence means change mechanism. 22point prevents newstarts; activejobs allowedfinish. No candidate/96.53promise before results.',
        source_designed_by_Codex=True,selected_policy=policy['selected_policy'],LOCAL_ONLY=True,reused_dev=True,
        no_untouched_confirm=True,official_scores_used=False,no_PC_in_this_batch=True,full_Dream_RSI_RRSI=False,
        code_uses_only_own_official_training_teacher_source=True)
    save(ROOT/'BATCH_44_PROPOSAL.json',proposal);jobs=[]
    for i,f in enumerate(['dev0','dev1']):
        parent=ROOT/'data/parents_w07'/f;meta=json.loads((parent/'metadata.json').read_text('utf8'));eid='E396_CrossfitConditionalDisagreement'
        jobs.append(dict(job_id=eid+'__'+f,experiment_id=eid,module='crossfit_disagreement_routing.py',config={},root=str(ROOT),fold=f,seed=261002,order=-4400+i,
            source_directory=str(src),source_hash=digest,source_files=files,dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
            parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
            requires_warm_experts=True,warm_manifest_sha256=sha(ROOT/'data/warm_experts'/f/'manifest.json'),
            feedback_sha256=sha(feedback),proposal_sha256=sha(ROOT/'BATCH_44_PROPOSAL.json'),created_at=now(),
            hypothesis=proposal['mechanism'],exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,
            claims_scope='LOCALONLY/currentfit-member-crossfit/conditional versus globalroute/reuseddev/13of19pool',official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_44.json',jobs);print(json.dumps({'frozen_jobs':2,'source_hash':digest,'dispatched':False}))
def dispatch():
    if (ROOT/'BATCH_44_DISPATCH.json').exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Deadline')
    ctl=json.loads((ROOT/'controller.json').read_text('utf8'));p=psutil.Process(ctl['pid'])
    if abs(p.create_time()-ctl['create_time'])>.01 or p.exe().casefold()!=r'D:\python\python.exe'.casefold() or p.cmdline()!=[r'D:\python\python.exe','-X','utf8','-B',str(ROOT/'runner.py'),'daemon']:raise ValueError('Owned daemon identity mismatch')
    receipt=json.loads((ROOT/'PUBLISH_STATE.json').read_text('utf8'));published={v['path']:v['sha256'] for v in json.loads((ROOT/'PUBLISH_MANIFEST.json').read_text('utf8'))['files']}
    if receipt['status']!='published':raise ValueError('Unpublished source')
    jobs=json.loads((ROOT/'FROZEN_JOBS_44.json').read_text('utf8'))
    for j in jobs:
        if j['proposal_sha256']!=sha(ROOT/'BATCH_44_PROPOSAL.json'):raise ValueError('Changed proposal')
        for n,d in j['source_files'].items():
            path=Path(j['source_directory'])/n
            if sha(path)!=d or published.get('research/steel2_until22_20261002/'+path.relative_to(ROOT).as_posix())!=d:raise ValueError('Source changed/not published')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicate')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(ROOT/'BATCH_44_DISPATCH.json',dict(time=now(),job_ids=[j['job_id'] for j in jobs],source_publication_commit=receipt['commit'],source_publication_time=receipt['time'],verified_pid=p.pid,verified_create_time=p.create_time(),existing_daemon_only=True))
    print(json.dumps({'dispatched':2,'existing_daemon_only':True}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');dispatch() if p.parse_args().dispatch else prepare()
