"""Prioritize four independent learning pilots over pending narrow controls."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    if not (ROOT/'REVIEW_31A.json').exists():raise ValueError('Actual feedback missing')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('variational_representation_tests',{}).get('passed')!=7:
        raise ValueError('Missing meaningful contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    originals={n:ROOT/n for n in ('variational_representation.py','partition_attention.py','model_common.py')}
    originals['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in originals.items()}
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in originals.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Immutable source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=32,jobs=4,
        status='tested frozen priority PILOT; effects unknown',source_hash=digest,
        feedback_sha256=sha(ROOT/'REVIEW_31A.json'),selected_policy=policy['selected_policy'],
        source_attribution=['https://arxiv.org/abs/1612.00410','https://github.com/alexalemi/vib_demo'],
        rationale='Recent frozen expert readouts remain anchored, sparse member deltas negative3/3; earlier learned dense conditioning helped controls but fitTime nearzero/query6+s indicates memorization. Relearn all-field representation under fit-supervised stochastic compression, ratherthan heads on fixed W07. Both target heads independent and no parent fallback. Earlier independent architectures really existed: critique recent allocation, not claim all prior runs were tuning.',
        mechanism='All22official fields fit-local piecewise/nominal coding -> learned MLP2x128 or fieldAttention2x32 ->8-dimensional Gaussianposterior -> nonlinear48-width dual physicalresponsehead. Two antithetic posterior draws each fit minibatch, physical WMAPE-proportional L1 +.01 KL-to-unitGaussian perlatentdimension +.01 reciprocal labelclampedFIT energy. Explicit independent-state latent/dualresponsePC,3backtrackedsteps, trained through inference. No frozen W07body or residualblend. Deterministicposterior-meanstate deployment is an approximation, notexactmixturemedian.',
        controls=['E334 independentMLPVIB versus E335 sameinitialized low-dimensional network with stochastic=False:jointnoise+KL mechanism control, not isolatednoise-only orKL-only.',
            'E336 AttentionVIBjointPC versus E337 identicalAttentionVIBwithout inference:parameters/init/fitdata/lossstructure shared; terminalrisk changes with trainedinference, so not solely anevaltoggle. Samecheckpoint K0/K1/K3 separately diagnostics, neverquery-selected.'],
        dispatch_policy='FOUR dev0pilotjobs withorder-3200..-3197 outrankpendingoldheadcontrols. Do notchangeanyoldfrozenjobs orinterruptactiveworkers. Mechanismfeedbackbeforeaddingdev1/dev2; cannotlabelpilotindependentvalidation/confirmedwinner. Noautomaticexpansion orfixedparameterrotation. Additionalhighriskrepresentationbranchesgetnextpriorityafteractualfeedback; competingAIresourcesremainprotected.',
        budget_correction='Old planned40/40/20 fractions were not enforced queuebudgets. This explicitfour-job priority isreal executor order, notclaim ofmeasured70percentresourceallocation. In-flightoldcontrols mayfinish; none falsely declaredfailures.',
        fit_boundary='Onlycurrentfit rowsbuildpreprocess, targetmedian/std/WMAPEweights, posterior andclampedtargets. Innerselectionlabelschooseepoch only; outerfixedepoch rebuildsallfromscratch withouterfitlabels. Parentarguments ignored modelpredict, noquerylabels/memory/pretrainedweights/externaldata/officialreward. No fabricatedtime. Noall-datadeploymentteacher.',
        diagnostics='Actual KL/posteriorvariance/labelclampedandfreestateenergy, fit/querybotherrors, stochastic-versusdeterministiccontrol, learnedAttentiongradient, jointstateK0K1K3energyandtargetmotion. Posteriorcollapse orenergygainwithoutquerygain isfailurefeedback, notsuccess. No guarantee96.53.',
        tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),resource='1.6GBestimated plusobservedRSS and5GBreserve/CPUheadroom;everyworker1thread/existingdaemononly. Noactualcontinuouspeakclaim.',
        LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
        full_Dream_RSI_RRSI=False,source_designed_by_Codex=True,
        limitations='Custom Alemi-inspiredregression +reciprocalPC, notoriginalpaper/fullarbitrarycodeevolution. Finitepolicyreplay onlyobservedprefix;daemonexecutesfrozenexperiments. Thisisaggressivelearningorigin, unknownaccuracy.')
    p=ROOT/'BATCH_32_PROPOSAL.json'
    if p.exists():raise FileExistsError('Duplicate proposal')
    save(p,proposal);parent=ROOT/'data/parents_w07/dev0'
    meta=json.loads((parent/'metadata.json').read_text('utf8'));jobs=[]
    arms=(('E334_IndependentVariationalCompression',{}),
        ('E335_DeterministicBottleneckControl',{'stochastic':False}),
        ('E336_AttentionVariationalJointPC',{'backbone':'attention','use_pc':True}),
        ('E337_AttentionVariationalNoPCControl',{'backbone':'attention','use_pc':False}))
    for i,(eid,c) in enumerate(arms):
        jobs.append(dict(job_id=eid+'__dev0',experiment_id=eid,module='variational_representation.py',config=c,
            root=str(ROOT),fold='dev0',seed=261002,order=-3200+i,source_directory=str(source),source_hash=digest,source_files=files,
            dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
            parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),
            parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_31A.json'),
            proposal_sha256=sha(p),created_at=datetime.now(timezone.utc).isoformat(),
            exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,
            hypothesis=proposal['mechanism'],claims_scope='LOCAL ONLY/prioritypilot;nofullDream/notconfirmed',
            official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_32.json',jobs)
    print(json.dumps(dict(frozen_jobs=4,source_hash=digest,dispatched=False)))

def dispatch():
    out=ROOT/'BATCH_32_DISPATCH.json'
    if out.exists():raise FileExistsError('Already dispatched')
    settings=json.loads((ROOT/'SETTINGS.json').read_text('utf8'))
    if datetime.now(timezone.utc)>=datetime.fromisoformat(settings['dispatch_deadline_utc']):raise ValueError('Expired')
    jobs=json.loads((ROOT/'FROZEN_JOBS_32.json').read_text('utf8'))
    for j in jobs:
        if j['proposal_sha256']!=sha(ROOT/'BATCH_32_PROPOSAL.json'):raise ValueError('Changed proposal')
        for n,d in j['source_files'].items():
            if sha(Path(j['source_directory'])/n)!=d:raise ValueError('Frozen source changed')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],
                  proposal_sha256=sha(ROOT/'BATCH_32_PROPOSAL.json'),existing_daemon_only=True,
                  priority_over_pending_head_controls=True))
    print(json.dumps(dict(dispatched=4,existing_daemon_only=True)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true')
    dispatch() if p.parse_args().dispatch else prepare()
