"""Freeze conditional specialization pilots, not a follow-up VIB grid."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    if not (ROOT/'REVIEW_32B.json').exists():raise ValueError('Read prior mechanism feedback')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('conditional_median_experts_tests',{}).get('passed')!=7:raise ValueError('Missing contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    originals={n:ROOT/n for n in ('conditional_median_experts.py','partition_attention.py','model_common.py')}
    originals['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in originals.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in originals.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Immutable source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=33,jobs=4,status='tested frozen priority pilots; benefitunknown',
        source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_32B.json'),selected_policy=policy['selected_policy'],
        rationale='Independent sharedGaussianencoder failedW07 ondev0; KL/variance active, PC lowersenergy butworsensquery. No beta/latent/K/seed continuation. Historical current-fitW07 expert source uses positive logmedian andnamedTimeschema, so retain legitimate target/feature prior while relearning conditionalexpert specialization ratherthan genericsharedlatent fulltwo-targetbottleneck. Earlier forests/CDF/NLL/partition failures retained; notclaim conditionaldistributionsuntried orfamilyguaranteed.',
        recipe_audit=dict(official_fields='9numerical+nominalspout historical TIME_FIELDS;fit-only all-field coding then selectedcolumns',
            lawful_fit_source_path=str(ROOT/'data/warm_experts/source/distribution.py'),fit_source_sha256=sha(ROOT/'data/warm_experts/source/distribution.py'),
            source_learning='Uses recipe knowledge only; DOES NOT loadoldweights/checkpoints orbaselineTimeoutputs inlearning. NotexactT2/W07architecture, calibration or19ensemble reproduction.'),
        mechanism='Fourindependent3x32GELU experts predictnormalizedlogTime locations; componentLaplacescale .5 in currentfit logstandardization. Input-conditionedMLP/fieldAttention gate learnsconditionalresponsibilities throughfitmixtureNLL. Trainactualconditionalmixturemedian physicalL1/timeFitstd +.2conditionalNLL+.005aggregategateKL-to-uniform. Initialfitlogresponsequartilecenters rebuilt everyfit. Deployment48stepCDFbisection, implicitmedian gradient verified finite differences. exp monotone takeslogmedian topositivephysicalmedian, standardizedlogclip[-8,8] explicitbound. Mixturemedian differsfromweightedmeanoflocations. No handedited rows.',
        controls=['E338ConditionalMedianTimeExperts versus E339UniformGateControl: sameinitializedexpert/gateparamstate, onlyinputdependentgateused vsuniform; allfourexpertsfitbotharms.',
            'E338 versus E341SharedExpertBodyControl: samefullstateinitialization, differentexpertconditionalbodies vs useexpert0bodyforfourheads; unusedthreebodiesretainedforinitidentity, notequalactivefunctioncapacity.',
            'E340AttentionConditionalTimeExperts: sameexpertclass/fitrisk andTimeschema, within-rowfieldAttentiongate ratherthanMLP. Gatingbackbone isdifferentcapacity, notsingleparameterablation. NoPC inthisbatch; retaingenuinenewPCresearch onlywithcausalnewmechanism.'],
        fit_boundary='OnlycurrentfitTime labels buildcenters/logmedian/logstd/physicalstd/gradientresponsibilities. Noqueryteacher/memory/full-dataweights/earlyepochs/calibration. InnerselectionphysicalTimeMAEchoosesepoch; outercurrentfitrebuildsallstats andcentersatfixedepoch. Ironexactmatchingparent; parentTimeargumentnotreadforpredictionorlearning. Querylabelsusedfinalworkerassessment only. Noexternaldata/weights/API/RL/cloud.',
        diagnostics='FitNLL/physicalL1, gateandresponsibilityentropy/load, locationdiversity, exactCDFmedianresidual andgapfromweightedlocations, fit/querygap andmatcheduniform/shared/Attentioncontrols. Gatecollapse/unlearnablelabelregimes is feedback, notstateactivation-as-gain. Parentcomparisonon samefold/recipe, noofficialreward.',
        greedy_execution='Fourprioritydev0pilots order-3300..-3297, existingdaemon/dynamicresources/CPUheadroom/5GBreserve. No automaticfullfoldgrid orfalse400independentinnovations. Actualfeedback selectsstructuralcontinuation/expansion/pivot; unknownnextbranchscores not replayed. Currentuserexplicitly asksaggressivegreedywithinremainingauthorizedwindow.',
        engineering='7 meaningfulmedianCDF/notmean/implicitfinite-differencegrad/actualresponsibilityspecialization/initcontrol/Attentiongradient/query/parent/label/refit/reload/cancelcontracts passed3.307s beforefreeze. NativeinprocessCPU fromscratch;1.3GBestimated plusactualRSS, eachworker1thread. Tests notscorepromise.',
        tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,
        official_scores_used=False,full_Dream_RSI_RRSI=False,source_designed_by_Codex=True,
        source_attribution=['https://github.com/feng-li/gsm','https://arxiv.org/abs/1312.4314'],
        attribution_scope='General conditionalexpert/factoredspecialization ideas; originalsmallCPULaplacephysicalmedianimplementation, notcopiedofficialpaperalgorithm orpretrainedMoE. Noexternalrepoexecution/dataweights.')
    p=ROOT/'BATCH_33_PROPOSAL.json'
    if p.exists():raise FileExistsError('Duplicateproposal')
    save(p,proposal);parent=ROOT/'data/parents_w07/dev0';meta=json.loads((parent/'metadata.json').read_text('utf8'));jobs=[]
    arms=(('E338_ConditionalMedianTimeExperts',{}),('E339_UniformGateControl',{'gate':'uniform'}),
          ('E340_AttentionConditionalTimeExperts',{'gate':'attention'}),('E341_SharedExpertBodyControl',{'shared_body':True}))
    for i,(eid,c) in enumerate(arms):
        jobs.append(dict(job_id=eid+'__dev0',experiment_id=eid,module='conditional_median_experts.py',config=c,
            root=str(ROOT),fold='dev0',seed=261002,order=-3300+i,source_directory=str(source),source_hash=digest,source_files=files,
            dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
            parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
            feedback_sha256=sha(ROOT/'REVIEW_32B.json'),proposal_sha256=sha(p),created_at=datetime.now(timezone.utc).isoformat(),
            exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
            claims_scope='LOCAL ONLY prioritypilot;actualconditionalmedian/specialization;notfullDream/officialgain',
            official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_33.json',jobs);print(json.dumps(dict(frozen_jobs=4,source_hash=digest,dispatched=False)))

def dispatch():
    out=ROOT/'BATCH_33_DISPATCH.json'
    if out.exists():raise FileExistsError('Alreadydispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Expired')
    jobs=json.loads((ROOT/'FROZEN_JOBS_33.json').read_text('utf8'))
    for j in jobs:
        if j['proposal_sha256']!=sha(ROOT/'BATCH_33_PROPOSAL.json'):raise ValueError('Changedproposal')
        for n,d in j['source_files'].items():
            if sha(Path(j['source_directory'])/n)!=d:raise ValueError('Frozen sourcechanged')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicatejob')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],proposal_sha256=sha(ROOT/'BATCH_33_PROPOSAL.json'),existing_daemon_only=True))
    print(json.dumps(dict(dispatched=4,existing_daemon_only=True)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');dispatch() if p.parse_args().dispatch else prepare()
