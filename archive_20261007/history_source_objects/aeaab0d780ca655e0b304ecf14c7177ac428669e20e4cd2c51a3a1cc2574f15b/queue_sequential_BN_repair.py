"""Repair stage-normalizer implementation; freeze and publish before owned dispatch."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,shutil,psutil
from controller import save
ROOT=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()

def prepare():
    feedback=ROOT/'REVIEW_42.json';defect=ROOT/'BATCH_42_BN_DEFECT.json'
    if not feedback.exists() or not defect.exists():raise ValueError('Missing actual implementation evidence')
    tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf8'))['sequential_field_attention_v2_tests']
    if tests['passed']!=11 or tests['source_sha256']!=sha(ROOT/'sequential_field_attention_v2.py') or tests['tests_sha256']!=sha(ROOT/'test_sequential_field_attention_v2.py'):
        raise ValueError('Unbound repaired contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    if len(policy.get('invalid_evidence_excluded_job_ids',[]))!=16:raise ValueError('Defective algorithm evidence remains eligible')
    originals={n:ROOT/n for n in ['sequential_field_attention_v2.py','projection_ridge_response.py','model_common.py']}
    originals['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in originals.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in originals.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Frozen source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=now(),batch=43,jobs=12,source_hash=digest,status='tested repaired architecture; effects unknown',
        feedback_sha256=sha(feedback),defect_sha256=sha(defect),selected_policy=policy['selected_policy'],
        rationale='Batch42 all16 metrics verified, but original shared GLU reuses BN buffers/affine across initial and four masked contexts. Original-author architecture instead shares FC only and separate BN. Open-mask fit batch-mode MAE5.94/7.32s versus frozen eval16.80/16.87s supports inference mismatch, not all-cause attribution. Exclude16 from algorithm-policy replay, preserve numerical sources/artifacts/history. Implementation fault must be corrected rather than used to reject adaptive field attention.',
        mechanism='Two shared FC tensors; each initial/decision stage owns independent BN affine and population buffers. Four computational sparse-mask/prior/GLU decision stages unchanged. Added optional fit-population precise BN calibration: before inner checkpoint evaluation and final fixed refit, forward entire current-fit features once in DAG order, each BN measures its own full-fit input population mean and biased variance, stores them, and serves with those frozen moments. No labels/selection/query population enters this operation; network parameters unchanged. Intermediate layers use already calibrated earlier-stage moments. Train still uses fit minibatch GhostBN. This is fit-statistics learning correction, not query adaptation.',
        controls=['E390 corrected sparseTime+fitprecise versus E391 samearchitecture stage-localEMA: precise population statistics mechanism; all width/steps/optimizer/seed budgets identical.',
            'E392 openuniformTime and E393 denseTime versus E390: masks normalization/removal, same corrected FC/BN stages. Open attentive parameter gradients intentionally absent; not same effective gradient path.',
            'E394 current-fit lawfulTimeOOF innovation origin with preciseBN and explicit inner parentidentity; E395 directIron all22fields with Iron target-MAE checkpoints. Every arm dev0/dev1 only, reused development evidence.'],
        primary_source='https://raw.githubusercontent.com/google-research/google-research/master/tabnet/tabnet_model.py',
        attribution='Author source read only as architecture evidence, independentlywritten custom correction; no imported external implementation/data/weights. Custom wholefieldnominal/logphysicalL1/OOF/fitpopulation BN not full TabNet reproduction. No PC/Ksteps added or full Dream/RRSI/arbitraryautocode/untouchedworlds claim.',
        data_boundary='All preprocessing/nominal/log or OOF target statistics and parameters freshly rebuild on currentfit. BN calibration uses exactly currentfit features, never selection/query features or any labels. Innerselection actualtargetMAE only; fixed outerrefit never receives querytruth. Parent19member lawful currentfit recipe bound. Other target exactparent. Noofficialscore/reward/calibration/testreverseengineering/rowedit/externalweights.',
        tests=tests,engineering_only=True,derivation_sha256=sha(ROOT/'SEQUENTIAL_BN_REPAIR_DERIVATION.json'),
        resource='Same exactverifiedPID2228 daemon. 1.2GB conservativefuturepeak plusactualRSS, worker1thread,5GBreserve/CPUheadroom.1377rowallfields4step2epochpreciseBN fixture~.294GB isengineeringonly, not scientificgain/fullbudgetmemorybound. OtherAI files/processes/indices/HEAD untouched.',
        next_review='Read selected fit/query targetMAE, stage-localBN counters/fullfitprecise counters/mask support, samefold localEMA/open/dense controls and OOFidentity. Corrected effects unknown until actualresults; meaningful failure then change learnedrepresentation/supervision/origin, no unchanged gamma/width/rate/seedgrid.',
        LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,no_untouched_confirm=True,
        source_designed_by_Codex=True,full_Dream_RSI_RRSI=False,finite_prefix_policy_diagnostic_only=True,
        invalid_old_results_preserved=True,not_candidate_or_official_gain=True)
    path=ROOT/'BATCH_43_PROPOSAL.json'
    if path.exists():raise FileExistsError('Duplicate proposal')
    save(path,proposal);jobs=[]
    arms=[('E390_StageLocalPreciseTime',{}),('E391_StageLocalEMATime',{'precise_BN':False}),
          ('E392_StageLocalOpenTime',{'mask':'open'}),('E393_StageLocalDenseTime',{'mask':'dense'}),
          ('E394_StageLocalResidualTime',{'origin':'residual'}),
          ('E395_StageLocalPreciseIron',{'target':'iron','field_schema':'all'})]
    for i,(eid,c) in enumerate(arms):
        for j,fold in enumerate(['dev0','dev1']):
            pd=ROOT/'data/parents_w07'/fold;meta=json.loads((pd/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='sequential_field_attention_v2.py',config=c,
                root=str(ROOT),fold=fold,seed=261002,order=-4300+i*2+j,source_directory=str(source),source_hash=digest,source_files=files,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
                parent_prediction_sha256=sha(pd/'predictions.npz'),parent_metadata_sha256=sha(pd/'metadata.json'),
                feedback_sha256=sha(feedback),proposal_sha256=sha(path),created_at=now(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
                claims_scope='LOCALONLY/repairedstageBN/currentfitpreciseBN/two reuseddevs/noofficialgain',
                official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_43.json',jobs);print(json.dumps(dict(frozen_jobs=len(jobs),source_hash=digest,dispatched=False)))

def dispatch():
    out=ROOT/'BATCH_43_DISPATCH.json'
    if out.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Expired authorization')
    ctl=json.loads((ROOT/'controller.json').read_text('utf8'));p=psutil.Process(ctl['pid'])
    if abs(p.create_time()-ctl['create_time'])>.01 or p.exe().casefold()!=r'D:\python\python.exe'.casefold() or p.cmdline()!=[r'D:\python\python.exe','-X','utf8','-B',str(ROOT/'runner.py'),'daemon']:
        raise ValueError('Owned identity mismatch; do not duplicate/dispatch')
    receipt=json.loads((ROOT/'PUBLISH_STATE.json').read_text('utf8'))
    if receipt.get('status')!='published' or not receipt.get('commit'):raise ValueError('Source publication not confirmed')
    jobs=json.loads((ROOT/'FROZEN_JOBS_43.json').read_text('utf8'));manifest=json.loads((ROOT/'PUBLISH_MANIFEST.json').read_text('utf8'))
    published={q['path']:q['sha256'] for q in manifest['files']}
    for job in jobs:
        if job['proposal_sha256']!=sha(ROOT/'BATCH_43_PROPOSAL.json'):raise ValueError('Changed proposal')
        for name,d in job['source_files'].items():
            path=Path(job['source_directory'])/name
            if sha(path)!=d or published.get('research/steel2_until22_20261002/'+path.relative_to(ROOT).as_posix())!=d:raise ValueError('Source changed or not published')
        if (ROOT/'jobs'/(job['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for job in jobs:save(ROOT/'jobs'/(job['job_id']+'.json'),job)
    save(out,dict(time=now(),jobs=[j['job_id'] for j in jobs],proposal_sha256=sha(ROOT/'BATCH_43_PROPOSAL.json'),
        source_publication_commit=receipt['commit'],source_publication_time=receipt.get('time'),
        existing_daemon_only=True,verified_pid=p.pid,verified_create_time=p.create_time()))
    print(json.dumps(dict(dispatched=len(jobs),existing_daemon_only=True)))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dispatch',action='store_true')
    dispatch() if parser.parse_args().dispatch else prepare()
