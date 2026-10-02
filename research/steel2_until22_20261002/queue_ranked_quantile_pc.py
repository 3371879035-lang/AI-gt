from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    review=json.loads((ROOT/'REVIEW_26.json').read_text('utf8'))
    if len(review['observed'])!=15 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))!=324:
        raise ValueError('Read actual AGOP feedback first')
    if json.loads((ROOT/'TEST_REPORT.json').read_text('utf8')).get('ranked_quantile_pc_tests',{}).get('passed')!=7:
        raise ValueError('Missing ranked Attention contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    origins={n:ROOT/n for n in ('ranked_quantile_pc.py','model_common.py')};origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in origins.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Immutable source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=27,jobs=15,new_configurations_and_controls=5,
      source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_26.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
      causal_rationale='FullAGOPbeatsfixedidentity3/3 butlosesdiagonal3/3 .312/.291/.336 andW07 .965/1.042/1.129. Accuratekernelsolveandactualmetricactivationyieldfit~.82-.95s/query7.17-7.56s, notgeneralization; residual0/0/0. Earlier genericAttention/PC losses plus learnedcoupleddirectiondamage motivate constrained informative-field mixing, ratherthan kernelpenalty/bandwidth orunchangeddepth/seed rotation.',
      mechanism='Customfit-ranked gatedtoken transformer: current-fit Time mutualinformation ranks21 numeric packets andone nominalspout token. Two small-initializedattention/tanh-gatedfeedforward blocks permit each token to read only equally/moreinformative tokens through lowertriangular featureattention. Learnedtokenpooling thenfeeds9positive-incrementquantiles and actualjointlatent/responsePC. This is fieldorder within one row, neveranonymousrowtime. Semipermeabilityblocks less-informative-to-more-informativemixing; finalpool can still use everyfield.',
      controls=[
       'E309rankedsemipermeablePC versus E310no-inference control: identicalinitializednetwork/fieldorder/capacity, steps3vs0. Decoder learnsconsistency inboth; outerK0/K1/K3 onlydiagnostic, not selection.',
       'E309 versus E311unmaskedfullattention: identicalrankedtokens andinitialweights/capacity, onlypermittedmixing changes. Not an unrelated old genericAttention run.',
       'E309 versus E312canonical-order semipermeablePC changes fieldorder to originalofficialfieldorder withoutMI. Samearchitecture/initialweights, inputpositionbuffer differs by design. Thisis orderingmechanismcontrol, not an exactly identical forward computation.',
       'E313physicalOOFresidual origin computesMIfromcurrentfit residuals, fitcenter0 and initialmedianstate0. Quantiletailsusecurrentfitpositivegaps shiftedaround0; epoch0exactparent preventsunlearnedmedian shift. OOFtrainingdependencies acknowledged. EveryIronvalueexactmatchingW07.'
      ],
      fit_boundary='Preprocessor numericfill/scale/piecewiseknots andnominalcategorylevels currentfitonly. MIis scalar fieldinformation estimated with currentfitlabels, encodednumericlinearchannels anddiscretenominalcategory,3neighbors/seed261002; noquerylabels orpopulation. Currentfit quantileprior/infoorder rebuilt onouterrefit. Queryorofficiallabels cannot enter any ranking, teacher, PCenergy, earlystop, refit orcalibration. No queryrowmemory/context.',
      objective='PhysicalTimecoordinate normalized bycurrentfitstd/median(direct) orzero center(residual). Pinballninequantiles plus.2initialpinball and.01jointconsistencyenergy; innerexactTimeMAE chooses0..180/25stale. PCmovesboth32latent and9orderedresponsestates withanalyticpartialdecoderJacobian and3label-freebacktrackedupdates. This retains previouslytestedPC algebra whilechangingrepresentation/mixing. Medianstateoutput, no fullExcelFormer/augmentation orfullDream/RRSI claim.',
      diagnostics='Readactualchosen/laterfit/selectioncurves, currentfitMIranking versusrebuild, exactnoinference/mask/orderingcontrasts, positivequantilegaps andlatent+responsemovement/energy. Samecheckpoint0/1/3 isdiagnostic only, no outerstepchoice. Testfitgradients andmaskcorrectness do not prove scoregain or physical causalfeatureimportance.',
      primary_source='https://raw.githubusercontent.com/WhatAShot/ExcelFormer/main/bin/excel_former.py',
      implementation='Architectureideas only: customgatedpacket tokenizer vsauthorsrawscalar token, customfit-onlyMIranking/nominaltoken/quantilePC/learnedpooling. Existingmonotone_quantile_pc.py remains unchanged; newsource derived separately, derivation hashes retained. Noexternalsourceinstalled/weights/data downloaded.',
      tests_passed=7,tests_sha256=sha(ROOT/'TEST_REPORT.json'),derivation_sha256=sha(ROOT/'RANKED_SOURCE_DERIVATION.json'),
      tests_scope='Actualfeaturemask blocksforbiddenearliertokeninfluence vsfullcontrol; fitMI responds onlyfitlabels/nominalencoding; analyticaljointpartials matchautograd andbothstatesmove/energydecreases/quantilesordered; Attention/token gate gradients; exactinitializedmask/stepscontrols; querypopulation andinnertruth isolation; currentfit refit; residualzero andsamecheckpointreload; budgets/callbackfailclosed. Engineering success is notscientificgain.',
      resource='Existingownedcontroller only,1.6GBestimate plusobservedRSS/5GBreserve, everyworker1thread. Runningorforeignsnapshots/processes/directories/Gitindices untouched.',
      status='tested/frozen; dispatch after source/aggregate publication; effect unknown',LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,
      official_scores_used=False,full_Dream_RSI_RRSI=False,full_ExcelFormer=False,code_designed_by_Codex=True,
      replay_limit='162prefix/162suffix observednodes. protected_unseen tiesstall_escape in recordedserialcostproxy; tie is not proof ofsuperiorsearch orindependentworlds.')
    dest=ROOT/'BATCH_27_PROPOSAL.json'
    if dest.exists():raise FileExistsError('Duplicate proposal')
    save(dest,proposal);jobs=[]
    arms=(('E309_RankedSemiPermeableQuantilePC',dict()),('E310_RankedNoInferenceControl',dict(steps=0)),
      ('E311_RankedFullAttentionControl',dict(mask=False)),('E312_CanonicalMaskOrderControl',dict(ordering='canonical')),
      ('E313_RankedOOFResidualJointPC',dict(origin='residual')))
    for i,(eid,c) in enumerate(arms):
        for j,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+fold,experiment_id=eid,module='ranked_quantile_pc.py',config=c,
              root=str(ROOT),fold=fold,seed=261002,order=2600+i*3+j,source_directory=str(source),source_hash=digest,source_files=files,
              dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
              parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
              feedback_sha256=sha(ROOT/'REVIEW_26.json'),proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),
              exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
              claims_scope='LOCAL ONLY; fieldrankedsemi-permeable+actualjointquantilePC; reuseddev; notfullpaperDream',official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_27.json',jobs)
    print(json.dumps(dict(frozen_jobs=len(jobs),source_hash=digest,dispatched=False)))

def dispatch():
    dest=ROOT/'BATCH_27_DISPATCH.json'
    if dest.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Authorization expired')
    jobs=json.loads((ROOT/'FROZEN_JOBS_27.json').read_text('utf8'));proposal=ROOT/'BATCH_27_PROPOSAL.json'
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
