"""Completed source/results audit and public author architecture receipt only."""
import ast,datetime,hashlib,json,pathlib,urllib.request
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1];OLD=ROOT.parent/'20261002_until22';OLDER=ROOT.parent/'20261003_until11'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8'))
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n','utf-8')
receipt=HERE/'PRIMARY_SOURCE_RECEIPT.json'
if not receipt.exists():
    request=urllib.request.Request('https://api.github.com/repos/LAMDA-NJU/Deep-Forest/commits/master',headers={'User-Agent':'source-only-research'})
    commit=json.loads(urllib.request.urlopen(request,timeout=30).read())['sha'];sources=[]
    for name in ('deepforest/cascade.py','deepforest/_layer.py'):
        url='https://raw.githubusercontent.com/LAMDA-NJU/Deep-Forest/'+commit+'/'+name;raw=urllib.request.urlopen(url,timeout=30).read();ast.parse(raw.decode('utf-8'))
        sources.append(dict(url=url,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),fully_read=True))
    write(receipt,dict(commit=commit,sources=sources,paper='https://arxiv.org/abs/1702.08835',scope='Architecture only; independent sklearn implementation; no author data/pretraining/package used',time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
jobs=[];review=read(OLD/'REVIEW_19.json')
for item in review['observed']:
    job=read(OLD/'jobs'/(item['job_id']+'.json'));rp=OLD/'results'/(item['job_id']+'.json');result=read(rp);cp=pathlib.Path(result['curves_path']);curves=read(cp)
    for name,digest in job['source_files'].items():
        p=pathlib.Path(job['source_directory'])/name;assert sha(p)==digest
        if p.suffix=='.py':ast.parse(p.read_text('utf-8'))
    jobs.append(dict(job=item['job_id'],source_files=job['source_files'],result_sha256=sha(rp),curves_sha256=sha(cp),all_curve_rows={s:len(v) for s,v in curves.items() if isinstance(v,list)},selected_settings=result['selected_settings'],full_curves_read=True))
recent=[]
for reviewname,scope in [('INPUT_DEFORMATION_ROOT_ENGINEERING_RESULT_REVIEW.json','open_frontier_A'),('LOCAL_RFM_ROOT_ENGINEERING_RESULT_REVIEW.json','open_source_rfm'),('SOBOLEV_COMPONENT_ROOT_ENGINEERING_RESULT_REVIEW.json','after_p8_feedback')]:
    path=ROOT/'reviews'/reviewname;result=read(path);recent.append(dict(review=reviewname,sha256=sha(path),diagnosis=result.get('diagnosis'),full_record_read=True))
    directory=ROOT/'model_dream'/scope/'actual_engineering'/'PRIVATE'
    for p in directory.glob('*/CURVES.json'):
        curves=read(p);recent.append(dict(path=str(p),sha256=sha(p),full_curve_rows={s:len(v) for s,v in curves.items() if isinstance(v,list)},full_record_read=True))
conditional=OLDER/'line_mechanism/conditional_signal';diagnostic=read(conditional/'FIT_CONTAINED_SIGNAL_DIAGNOSTIC.json');ast.parse((conditional/'diagnose_conditional_signal.py').read_text('utf-8'))
curvature=read(ROOT/'model_dream/after_curvature_feedback/MODEL_DECISION.json')
write(HERE/'HISTORY_BINDINGS.json',dict(status='COMPLETED_CLOSEST_FOREST_AND_RECENT_ORIGIN_FAILURES_READ',recent=recent,closest_completed_forest_jobs=jobs,forest_source_sha256=sha(OLD/'honest_affine_forest.py'),conditional_diagnostic_source_sha256=sha(conditional/'diagnose_conditional_signal.py'),conditional_diagnostic_sha256=sha(conditional/'FIT_CONTAINED_SIGNAL_DIAGNOSTIC.json'),curvature_decision_sha256=sha(ROOT/'model_dream/after_curvature_feedback/MODEL_DECISION.json'),new_graph='Multistage jointtarget OOB prediction representation, not independent affine forests or heldpanel ExtraTrees residual witness',limitations='Bounded equivalence checks; no global uniqueness, noise floor or gain proven. OOB is not fullpipeline crossfit.',models_data_labels_loaded=False))
prior=read(ROOT/'model_dream/open_source_rfm/PROPOSAL.json')
proposal=dict(family='MODEL_DREAM_JOINT_TARGET_OOB_FOREST_CASCADE',status='SOURCE_ONLY_ROOT_GATE_REQUIRED',module='main.py',requires_warm_experts=False,arms=['zero_features','cascade'],seed=2026100301,fold='dev0',config=dict(max_layers=3,trees_per_forest=64,max_depth=10,min_samples_leaf=8,max_features=.8),graph='Raw fit-encoded fields + four prior RF/ET OOB Iron/Time predictions -> next RF/ET jointtarget layer. Query recursively uses alltrees predictions. Control pads zeros instead. Last Time output; parent Iron unchanged.',origin='Cold fullTime after1..3 forestlayers, parent exactepoch0 comparison. No parentTime in forestfeatures/teacher.',supervised_objective='Native absolute_error split criterion averaged normalized Iron/Time; native tree-prediction ensemble means, positiveTime clip. Global inner physicalTimeMAE chooses layer0..3. Not pure final-MAE tree-training equivalence.',budget=dict(fits=4,layers_per_fit_max=3,total_layers_max=12,total_native_forests_max=24,total_tree_fits_max=1536,formal_authorized=False),query_boundary='Only tr decoded by originalselective reader, outerNaN. No querylabels or querypopulation in prep/forest/OOB/layer features. Worker selection followed ownfit rebuild to fixedchosenlayers.',oob_caveat='Direct inbag exclusion per contributing tree only. Upstream representation/targetnormalization can carry indirect labels; not fullpipeline honestOOF. Query alltrees differs from trainOOB.',resources=dict(native_threads=1,preimport_gib=5.9,reserve_gib=5,total_busy_core_cap=20,max_arm_workers=2,installed_sklearn_version_verified='1.8.0'),input_bindings=prior['input_bindings'],parent_recipe_hash=prior['parent_recipe_hash'],approval_gate='reviews/FOREST_CASCADE_SOURCE_ROOT_REVIEW.json',root_gate_fields=['status=ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING','engineering_helper_sha256','proposal_sha256','source_files including main.py,MODEL_DECISION.md,SYNTHETIC_REPORT.json'],unknowns=['JointIron objective can conflict with Time','Cascade indirectlabelpaths/OOBservingvariancegap','Nativeforestmean not global conditionalmedian','Cold function may remain belowparent','Few samples/deep representation can overfit','Developmentfold reused'],stop_rule='One fixedpaired engineering; no seed/layer/trees/depth/minleaf/featurefraction grid. No formal without separate fullrootreview.',primary_paper='https://arxiv.org/abs/1702.08835',primary_repository='https://github.com/LAMDA-NJU/Deep-Forest',author_full_reproduction=False,real_training_started=False,benefit_established=False,units=dict(Iron='t',Time='min'))
write(HERE/'PROPOSAL.json',proposal)
for p in HERE.rglob('*.py'):ast.parse(p.read_text('utf-8'))
write(HERE/'SOURCE_MANIFEST.json',dict(files={p.relative_to(HERE).as_posix():sha(p) for p in HERE.rglob('*') if p.is_file() and p.name!='SOURCE_MANIFEST.json'},real_training_started=False))
print(json.dumps(dict(main_sha256=sha(HERE/'main.py'),helper_sha256=sha(HERE/'actual_engineering/run.py'),proposal_sha256=sha(HERE/'PROPOSAL.json'),manifest_sha256=sha(HERE/'SOURCE_MANIFEST.json')),indent=2))
