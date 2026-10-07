from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
    review=json.loads((ROOT/'REVIEW_28.json').read_text('utf8'))
    if len(review['observed'])!=15 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=354:raise ValueError('Read actual NTP feedback first')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('ordered_trend_boost_tests',{}).get('passed')!=7:raise ValueError('Missing nativeboost contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    origins={n:ROOT/n for n in ('ordered_trend_boost.py','model_common.py')};origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Immutable source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=29,jobs=15,new_configurations_and_controls=5,
      source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_28.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
      causal_rationale='DenseNTP conditioning beatsfixedscale3/3 .418/.490/.075 but stilllosesW07 .327/.344/.634, finalfitMAE~.008-.014s/query6.13-6.37. PhysicalL1mixed, OOFresidual-.004547/+.000339/-.013013. Retire unchangedneural rate/capacity/seedrecipe. DedicatedIronline andoneTimeorigin replace response learning with fit-localtrend plus nativeordered symmetric-tree deviations; unlike prior smallconstant/localaffine forests or conditionalnoiseboosting.',
      mechanism='Currentfit log-target median/std and linear ridge trend(alpha1) onfit-centered/scalednumeric+nominalonehot. InstalledCPU CatBoost learns trendresidual with nativeOrdered boosting, 512 depth6 symmetric trees, fixedlr.05/leafl2=3/Bayesianbootstraptemperature1/randomstrength1. Nominalspout fullyonehot(one_hot_max_size255) avoids targetCTRencoding. Treequantization borders currentfitonly. Randompermutations not real sampletime.',
      controls=['E319IronlogRMSEordered versus E320samefittrend/data/capacity Plainboosting. Onlynative boostinggradienthistory differs; no seed sweep. Nativeorderedmodel not claimed whollyunbiased due to supervisedfittrend.',
        'E321IronlogMAEordered versus E319coordinateRMSE changes risk/readoutleafestimation, not validationtarget fitting. LogMAE is not exactphysicalIronWMAPE; reportthat mismatch.',
        'E322independentTime logRMSEordered uses historical10fieldTimearchitecture, fittrendrebuilt; onlyTimechanges, IronexactW07. Not a same-target control or an Iron improvement claim.',
        'E323IronphysicalOOFparent residualMAE usescenter0/trendNone; epoch0EXACTparent. SharescurrentfitOOFtrainingdependencies, not fullindependent orderedlabeltheory. OnlyIronchanges; TimeexactW07.'],
      fit_boundary='OnlycurrentfitX/y enters ridge, residualtargets, numericborders, categoricalonehot andCatBoostfit. There is NOeval_set/use_best_model/outerquerylabel in nativefit. Afterfit, stagedinference computesinnerabsoluteerror tochoose treeprefix0..512. Outerrefit uses fixed chosenprefix and currentfitrebuilttrend/statistics/borders. Noexternaldata/weights/officialfit/calibration/reward/rowtime/queryretrieval/handcorrections.',
      diagnostics='Read actualtarget-specificfit andinnerprefix curves, selectedbestprefix andlateoverfit; exactOrdered/Plain andRMSE/MAEcontrasts, allother-target bitwiseparent. Prefix0trend is a fittedmodel, not W07 exceptresidual0. Overallscore includesonlythechangedtarget contribution. No neuralPCenergy/Attention in thisbranch; earlier opportunities retained undernewmechanisms, notfalsePCclaims.',
      primary_sources=['https://github.com/catboost/catboost','https://arxiv.org/abs/1706.09516','https://catboost.ai/docs/en/references/training-parameters/common'],
      software='Use alreadyinstalledCPUCatBoost package; no install/download/checkpoint. Actualpackageversion frozen inselectedsettings andsave/load dependencycheck; sourcewrapperisCodex-authored, nativelearnerisCatBoost implementation.',
      limitation='Orderedboosting is realnativealgorithm but supervisedin-fittrend/residuals share fitlabels, so wholecompositedoesnotinheritfullyunbiasedorderedgradientguarantee. Nochronologicalcausalprediction/physicalmechanism/Dreampaperclaim. Earlier historicalCatBoostexperiments onotherprotocols do notautomaticallyestablishthisexactIrontrendrecipe hasfailed; futureobservedfailure mustnot beparameterrotated.',
      tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),tests_scope='ActualnativeOrdered/Plainparams+learning, fit-localtrend/nominal/Timefields, exactzeroresidual andother-targetidentity, query/innerlabelgradientisolation, prefixrefit/rebuild/serializednativeequality, MAE/targetcontrols, recipebudgets/cancellation. Engineering only.',
      resource='Existingverifiedownedcontroller only,1.4GBconservativeestimate+observedRSS/5GBreserve/CPUheadroom, thread_count1 andworker1thread. Noothersignals/newdaemon.',
      status='tested/frozen; dispatch after source/aggregate publication; effects unknown',LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
      full_Dream_RSI_RRSI=False,code_designed_by_Codex=True,native_CatBoost_from_scratch=True,
      replay_limit='177prefix/177suffix knownhistoricalnodes; protected_unseen tiesstall_escape, no unseenworld/searchimprovementproof.')
    dest=ROOT/'BATCH_29_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate proposal')
    save(dest,proposal);jobs=[]
    arms=(('E319_IronOrderedTrendRMSE',{}),('E320_IronPlainTrendControl',{'boosting':'Plain'}),
          ('E321_IronOrderedTrendMAE',{'loss':'MAE'}),('E322_TimeOrderedTrend',{'target':'Time'}),
          ('E323_IronOOFOrderedResidual',{'origin':'residual','link':'physical','loss':'MAE'}))
    for i,(eid,c) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='ordered_trend_boost.py',config=c,
              root=str(ROOT),fold=fold,seed=261002,order=2800+i*3+j,source_directory=str(source),source_hash=digest,source_files=files,
              dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
              parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_28.json'),
              proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),exploration_policy=policy['selected_policy'],
              protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],claims_scope='LOCALONLY; nativeorderedfittrenddeviation/reuseddev; notfullunbiasedpipeline/Dream',
              official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_29.json',jobs);print(json.dumps(dict(frozen_jobs=len(jobs),source_hash=digest,dispatched=False)))
def dispatch():
    dest=ROOT/'BATCH_29_DISPATCH.json'
    if dest.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Authorization expired')
    jobs=json.loads((ROOT/'FROZEN_JOBS_29.json').read_text('utf8'));proposal=ROOT/'BATCH_29_PROPOSAL.json'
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
