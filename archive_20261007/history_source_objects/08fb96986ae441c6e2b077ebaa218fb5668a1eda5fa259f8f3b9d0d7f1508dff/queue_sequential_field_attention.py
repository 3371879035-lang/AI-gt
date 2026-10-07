"""Freeze a causal sequential-attention change; dispatch only published source."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,shutil
from controller import save
ROOT=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare():
    feedback=ROOT/'REVIEW_41B.json'
    if not feedback.exists():raise ValueError('Missing actual routing evidence')
    tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf8'))['sequential_field_attention_tests']
    if tests['passed']!=8 or tests['source_sha256']!=sha(ROOT/'sequential_field_attention.py') or tests['tests_sha256']!=sha(ROOT/'test_sequential_field_attention.py'):
        raise ValueError('Current source lacks bound contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    originals={n:ROOT/n for n in ['sequential_field_attention.py','projection_ridge_response.py','model_common.py']}
    originals['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in originals.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in originals.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Frozen source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=42,jobs=16,source_hash=digest,
        status='tested frozen sequential conditional field-learning pilots; effects unknown',
        feedback_sha256=sha(feedback),selected_policy=policy['selected_policy'],
        rationale='Batch41 all20 fail matching W07. Soft conditional branching improves weak hard Time+.559030/+.326158; target schema improves hardall+.495841/+.288286, but neither wins W07. Dedicated Iron joint routes improvefrozen butfit19kg/query29kg. OOF residuals mostlyselectidentity. Earlierglobalpresence/ensemblemasklearning alsoactive butglobalmasksfitquerygapremains. Replaceglobalpresence and hardaxis routing with input-dependent feature masks conditioned by previously learned decision representations; shared/step-specific transformations may express adaptive cross-field regimes without hard leaf discontinuities. This is a hypothesis, not claimed accuracy.',
        mechanism='Four computational decision steps. Initial feature transformer yields a24-channel attention context. Each step maps previous context throughfit-onlyGhostBN to fieldlogits, multiplies by runningusageprior, projects via sparsemax onto the whole-field simplex, masksactualnumericinputs andone sharednominalonehotblock, then processes maskedvalues through two sharedGLU layers andtwostep-specificGLUlayers.24nonnegative decision channels accumulate for a learned scalarresponse. Prior is product(gamma-mask),gamma1.5. No ungated response trend bypass. Train alltransformers/masks/response with actualtargetphysicalL1 plus.001maskentropy; defaultTime historical9numeric+nominalschema. Positivephysical directprediction uses fitlogmedian/std, residual usesfitOOFinnovationstd andmatchingparenttarget. Target othercolumncopyexact. Adam.006/wd1e-5/clip5; no pretrainedparameters.',
        controls=['E382 sparse usageprior versus E383 sameinitialized no-usageprior: actual sequentialfeaturebudget mechanism. E384 sameinitialized softmax densemask and E385 uniformopenmask: normalization/removal controls, sameGLU/responseparameterbudget; open attentive parameters intentionallyunused, not claimed equal gradientpath.',
            'E386 usesall21numericplusnominal ratherthanhistoricalTimeschema. E387 learns lawfullycurrentfitTimeOOFinnovations and compares innerexactparentidentity. E388 directIron and E389 IronOOFresidual useallfields andIron-specific targetMAE checkpoints; TimecannotchooseIronepoch. Allarms xdev0/dev1, reuseddevelopments notfreshworlds.'],
        historical_difference='Earlierglobalhardconcretepresence is onefixedgate perfield acrosssamples; this learns sampleandstep-specificmasks frompreviousconditionalrepresentation. PreviouspartitionAttention uses interaction-leaf tokens, not recurrent fieldusageprior/sharedandstep-specificGLUdecisions. Earlierhardtrees selectoneaxis pernode withbiasedsurrogate; here sparsemax has actualpiecewise-linear gradient andmulti-fieldmask at eachstep. FastKAN compositionaledgefunctions werealreadytested earlythissession; merely changingtheirRBFtoB-spline wasnotaccepted as newstructuralreset.',
        primary_sources=['https://arxiv.org/abs/1908.07442','https://arxiv.org/html/1908.07442v5',
            'https://raw.githubusercontent.com/google-research/google-research/master/tabnet/README.md'],
        attribution='Arik/Pfister TabNet primarypaper andauthorrepositoryREADME inspectedforarchitecture only. Independentlywritten customregression includes sequentialinstance-wise sparsefieldselection,usageprior,shared/step-specificGLU andGhostBN. Wholefieldnominalonehot/currentfitstandardization/physicalL1/loglink/OOFresidual arecustom; nofullTabNet benchmarkrecipe,maskedpretraining,externalcodeexecution/weights/data orofficialperformancepromise. No RL despitearchitecturepaper discussingotherresearch.',
        data_boundary='Allstatistics,nominaldictionary,logtarget/scales/BNrunningbuffersandnetworkparameters reconstruct onactualcurrentfit. GhostBN runningstatistics updateonlyfitminibatches; allpredict/diagnostics/selection useeval mode andquerycannotupdatebuffers. Outerquerytruth never passed tofixedrefit. Inner actualtargetMAE selects0..200; residual explicitlycompares exactparentidentity; epoch0direct israndom scratchnetwork aroundfitlogmedian, notW07. Nofullteacher/fullOOFshift/querymemory/selflabelretrieval/officialreward/outputcalibration/testreverseengineering/rowedit/externalweights.',
        diagnostics='Perstep wholefieldmaskmass/support/input-populationvariation andmeanmask,usageprior,fit/querytargetMAE,sharedGLU/headnorms,fit-onlyBNupdatecounts,chosencheckpoint. Actualsparsemaxsupport/gradient,priorrecursion,maskandalltransformerlearning,querypopulation/BNfreeze/otherlabel/parentisolation,inner-targetselection/currentfitrefit/reload/cancel are tested. No PC/Kstep inference inthisbatch; existingPCfailuresretained andfuturecausallynewPCopportunities remain without silentlyattaching a failedobjective.',
        tests=tests,engineering_only=True,
        resource='Existing exactverifiedPID2228 daemon;1.2GBfuturepeak plusactualRSS,worker1thread,reserve5GB/CPUheadroom. Synthetic1377rowfullwidth4step2epochfixture peak~.289GB/~.45-.49sec isengineeringonly,not accuracy/full200epoch peakbound. Noforeignprocess/file/Gitindex/HEADchanges.',
        stop_rule='Readactualgradientpath/masks/BN/fitquery/exactmechanismcontrols. Validfailure changesstructure/supervision/origin ratherthanunchangedwidth/steps/gamma/entropy/rate/seedrotation. 242prefix242suffixfiniteknown-nodepolicyreplay is schedulingdiagnostic,notfullDream-RSI/RRSI/untouchedworlds/modelarbitraryselfwrittenimplementation.',
        LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,no_untouched_confirm=True,
        source_designed_by_Codex=True,full_Dream_RSI_RRSI=False)
    path=ROOT/'BATCH_42_PROPOSAL.json'
    if path.exists():raise FileExistsError('Duplicate proposal')
    save(path,proposal);jobs=[]
    arms=[('E382_SequentialSparseTime',{}),('E383_SequentialNoReuseTime',{'reuse_prior':False}),
          ('E384_SequentialDenseTime',{'mask':'dense'}),('E385_SequentialOpenTime',{'mask':'open'}),
          ('E386_SequentialAllTime',{'field_schema':'all'}),('E387_SequentialResidualTime',{'origin':'residual'}),
          ('E388_SequentialIron',{'target':'iron','field_schema':'all'}),
          ('E389_SequentialResidualIron',{'target':'iron','field_schema':'all','origin':'residual'})]
    for i,(eid,c) in enumerate(arms):
        for j,fold in enumerate(['dev0','dev1']):
            pd=ROOT/'data/parents_w07'/fold;meta=json.loads((pd/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='sequential_field_attention.py',config=c,
                root=str(ROOT),fold=fold,seed=261002,order=-4200+i*2+j,source_directory=str(source),source_hash=digest,source_files=files,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
                parent_prediction_sha256=sha(pd/'predictions.npz'),parent_metadata_sha256=sha(pd/'metadata.json'),
                feedback_sha256=sha(feedback),proposal_sha256=sha(path),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
                claims_scope='LOCALONLY/scratchconditionalfieldattention/currentfit-onlyBN/targetMAE/two reused devs',
                official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_42.json',jobs);print(json.dumps(dict(frozen_jobs=16,source_hash=digest,dispatched=False)))

def dispatch():
    out=ROOT/'BATCH_42_DISPATCH.json'
    if out.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Expired authorization')
    receipt=json.loads((ROOT/'PUBLISH_STATE.json').read_text('utf8'))
    if receipt.get('status')!='published' or not receipt.get('commit'):raise ValueError('Source publication not confirmed')
    jobs=json.loads((ROOT/'FROZEN_JOBS_42.json').read_text('utf8'));manifest=json.loads((ROOT/'PUBLISH_MANIFEST.json').read_text('utf8'))
    published={q['path']:q['sha256'] for q in manifest['files']}
    for job in jobs:
        if job['proposal_sha256']!=sha(ROOT/'BATCH_42_PROPOSAL.json'):raise ValueError('Changed proposal')
        for name,d in job['source_files'].items():
            path=Path(job['source_directory'])/name
            if sha(path)!=d:raise ValueError('Frozen source changed')
            if published.get('research/steel2_until22_20261002/'+path.relative_to(ROOT).as_posix())!=d:raise ValueError('Frozen source not published')
        if (ROOT/'jobs'/(job['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for job in jobs:save(ROOT/'jobs'/(job['job_id']+'.json'),job)
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],
        proposal_sha256=sha(ROOT/'BATCH_42_PROPOSAL.json'),source_publication_commit=receipt['commit'],
        source_publication_time=receipt.get('time'),existing_daemon_only=True))
    print(json.dumps(dict(dispatched=16,existing_daemon_only=True)))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dispatch',action='store_true')
    dispatch() if parser.parse_args().dispatch else prepare()
