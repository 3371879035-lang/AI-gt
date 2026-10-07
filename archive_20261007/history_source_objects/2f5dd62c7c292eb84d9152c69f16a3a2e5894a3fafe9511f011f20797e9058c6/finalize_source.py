"""Primary public source and completed history audit only; no official array loads."""
import ast,datetime,hashlib,json,pathlib,urllib.request
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1];OLD=ROOT.parent/'20261002_until22'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8'))
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n','utf-8')
receipt=HERE/'PRIMARY_SOURCE_RECEIPT.json'
if not receipt.exists():
    req=urllib.request.Request('https://api.github.com/repos/dmbeaglehole/xRFM/commits/main',headers={'User-Agent':'source-only-research'})
    commit=json.loads(urllib.request.urlopen(req,timeout=30).read())['sha'];sources=[]
    for name in ('ALGORITHM.md','xrfm/xrfm.py'):
        url='https://raw.githubusercontent.com/dmbeaglehole/xRFM/'+commit+'/'+name;raw=urllib.request.urlopen(url,timeout=30).read();content=raw.decode('utf-8')
        if name.endswith('.py'):ast.parse(content)
        sources.append(dict(url=url,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),fully_read=True))
    write(receipt,dict(commit=commit,sources=sources,paper='https://arxiv.org/abs/2508.10053',paper_html_read='https://arxiv.org/html/2508.10053v1',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Architecture reading only; no package installation, author data or weights; no full reproduction claim'))
review=read(OLD/'REVIEW_26.json');jobs=[]
for v in review['observed']:
    name=v['job_id'];job=read(OLD/'jobs'/(name+'.json'));result_path=OLD/'results'/(name+'.json');result=read(result_path);cp=pathlib.Path(result['curves_path']);curves=read(cp)
    for filename,digest in job['source_files'].items():
        p=pathlib.Path(job['source_directory'])/filename;assert sha(p)==digest
        if p.suffix=='.py':ast.parse(p.read_text('utf-8'))
    jobs.append(dict(job=name,result_sha256=sha(result_path),curves_sha256=sha(cp),source_files=job['source_files'],selected_epochs=result['selected_settings']['epochs'],full_curves_read=True,curve_rows={s:len(rows) for s,rows in curves.items() if isinstance(rows,list)},delta_vs_local_parent=result.get('score_delta_vs_same_local_parent')))
write(HERE/'HISTORY_BINDINGS.json',dict(status='GLOBAL_ITERATIVE_AGOP_ALREADY_TRAINED_LOCAL_TREE_NOT_IN_AUDITED_SOURCE',old_source_path=str(OLD/'agop_feature_machine.py'),old_source_sha256=sha(OLD/'agop_feature_machine.py'),review_sha256=sha(OLD/'REVIEW_26.json'),completed_jobs=jobs,novel_scope='Supervised node partition plus independent local AGOP leaf metrics, versus PCA partition exact control. GlobalAGOP itself not new.',global_coverage_proven=False,real_models_data_labels_loaded=False))
prior=read(ROOT/'model_dream/open_frontier_A/PROPOSAL.json');inputs={name:digest for name,digest in prior['input_bindings'].items() if 'warm_experts' not in name}
proposal=dict(family='MODEL_DREAM_LOCAL_SUPERVISED_PARTITION_RFM',status='SOURCE_ONLY_ROOT_REVIEW_REQUIRED',module='main.py',requires_warm_experts=False,arms=['pca_split','agop_split'],seed=2026100301,fold='dev0',config=dict(depth=2,max_iterations=3,ridge=.01),graph='Fit-only hard median-projection tree, supervised numerical AGOP split vs unsupervised PCA split. Each leaf independently learns physical normalized-Time KRR+full numeric AGOP. Parent Iron unchanged.',origin='Supplied parent epoch0; cold Time leaf predictors after1..3; exact same leaf learner acrossarms.',objective='Normalized physical leaf target KRR squaredrisk with ridge .01, positiveTime clamp1e-6; inner physicalMAEselection. Not exactLAD.',budget=dict(fits=4,trajectory_iterations_max=12,node_split_solves_per_treatment_fit_max=3,leaf_solves_per_fit_max=12,total_predictor_solves_max=54,formal_authorized=False),queries='No query X/y in tree splits, bandwidth, target normalization, metric updates or support. Authorized inner labels only select one global0..3 iteration, ownrefit rebuilds tree/prep/support/metrics.',unknowns=['Cold Time origin previously weak','Hard local partitions reduce effective sample size','Supervised splits may overfit','Leaf kernel bias may remain','Discontinuous hard routing','Squared training risk differs from physicalMAE','Reuseddev0notnewholdout'],resources=dict(native_threads=1,preimport_gib=5.9,reserve_gib=5,total_busy_core_cap=20,max_arm_workers=2,no_external_dependencies_installed=True),input_bindings=inputs,parent_recipe_hash=prior['parent_recipe_hash'],approval_gate='reviews/LOCAL_RFM_SOURCE_ROOT_REVIEW.json',root_gate_fields=['status=ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING','engineering_helper_sha256','proposal_sha256','source_files including main.py,leaf_core.py,SYNTHETIC_REPORT.json'],stop_rule='One fixed paired dev0engineering; no depth/leaf/ridge/bandwidth/iteration/seed rescue grid. Formal requires separate root review.',primary_source='https://github.com/dmbeaglehole/xRFM',paper='https://arxiv.org/abs/2508.10053',attribution='Independent restricted local-tree implementation; reused ourold tested globalRFM primitives; not author fullxRFM reproduction.',global_AGOP_previously_covered=True,real_training_started=False,benefit_established=False,units=dict(Iron='t',Time='min'))
write(HERE/'PROPOSAL.json',proposal)
for p in HERE.rglob('*.py'):ast.parse(p.read_text('utf-8'))
write(HERE/'SOURCE_MANIFEST.json',dict(files={p.relative_to(HERE).as_posix():sha(p) for p in HERE.rglob('*') if p.is_file() and p.name!='SOURCE_MANIFEST.json'},real_training_started=False))
print(json.dumps(dict(main_sha256=sha(HERE/'main.py'),helper_sha256=sha(HERE/'actual_engineering/run.py'),proposal_sha256=sha(HERE/'PROPOSAL.json'),manifest_sha256=sha(HERE/'SOURCE_MANIFEST.json')),indent=2))
