"""Source/algorithm gates then prepare four actual14k checkpoint continuations."""
from pathlib import Path
import sys,shutil,json,hashlib,subprocess,pickle
import numpy as np
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'orchestration/deep_run'
RUN=ROOT.parent/'orchestration/deep_v2_run'
PYTHON=r'D:\python\python.exe'
ELIGIBLE=['inner_D_direct_row_only_dev0','inner_D_direct_row_only_dev1','inner_D_direct_row_only_dev2','inner_D_time_query_scaling_pc_dev0']

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def math_gate():
    from policy_v2 import paired_band,decide
    a=np.array([[1.,2.],[3.,4.],[5.,6.]],dtype=float)
    equal=paired_band(a,a)
    if equal['gain']!=0 or equal['band']!=0:raise ValueError('Identity gain should be exact0')
    gain=paired_band(a-.01,a)
    if abs(gain['gain']-1.)>1e-12 or gain['lower']<.999999:raise ValueError('Score normalization incorrect')
    reverse=paired_band(a,a-.01)
    if abs(gain['gain']+reverse['gain'])>1e-12:raise ValueError('Paired sign incorrect')
    row=dict(completed_steps=14336,rungs=[16384,20480,24576,28672,32768],seconds_per_step=.001,new_segments=0)
    if decide(row,1000)['action']!='continue':raise ValueError('First evidence-selected rung must execute')
    row.update(new_segments=1,last_adjacent=reverse,last_vs_prior_incumbent=reverse)
    if decide(row,1000)['action']!='stop':raise ValueError('Confident actual harm should stop')
    row.update(last_adjacent=dict(gain=0.,band=1.,lower=-1.,upper=1.),last_vs_prior_incumbent=dict(gain=0.,band=1.,lower=-1.,upper=1.),noise=dict(band=999.))
    if decide(row,1000)['action']!='continue':raise ValueError('Uncertain conditional improvement is not parent-noise plateau')
    if decide(row,0)['reason']!='insufficient_wall_time':raise ValueError('Deadline guard')
    row['completed_steps']=32768
    if decide(row,1000)['reason']!='predeclared32768cap_completed':raise ValueError('Finitecap guard')
    return ['Paired-score units/sign/identity exact','Actual statistical harm stops','Uncertainty is not evidence of plateau',
        'Parent-relative noise ignored','Evidence-selected first continuation','Deadline and finitecap guards']

def eq(a,b):
    import torch
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(eq(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(eq(x,y) for x,y in zip(a,b))
    return a==b

def prepare():
    if (RUN/'SESSION.json').exists():raise ValueError('Already frozen/prepared, do not overwrite')
    source=ROOT/'snapshot';source.mkdir(exist_ok=True)
    for name in ('policy_v2.py','controller_v2.py','worker_v2.py'):shutil.copy2(ROOT/name,source/name)
    v2sources={p.name:sha(p) for p in source.iterdir() if p.is_file()};base=read(OLD/'SESSION.json');state=read(OLD/'STATE.json')
    audit=read(ROOT/'DEEP_TERMINAL_AUDIT.json');records={r['job']:r for r in audit['records']}
    if audit['actual_segments']!=180 or audit['actual_jobs']!=18:raise ValueError('Historical actual completeness changed')
    tests=math_gate();testroot=ROOT/'gates';testroot.mkdir(exist_ok=True)
    jobs={};evidence=[]
    for jid in ELIGIBLE:
        row=state['jobs'][jid];r=read(row['last_result']);record=records[jid]
        if row['completed_steps']!=14336 or row['status']!='deepen':raise ValueError('Expected completed original actual checkpoint')
        if sha(r['checkpoint_path'])!=r['checkpoint_sha256']:raise ValueError('Oldcheckpoint changed')
        current=record['actual_latest_checkpoints'][-1]
        jobs[jid]=dict(base_job=row['base_job'],status='ready',completed_steps=14336,checkpoint_path=r['checkpoint_path'],checkpoint_sha256=r['checkpoint_sha256'],
            rungs=[16384,20480,24576,28672,32768],seconds_per_step=row['seconds_per_step'],new_segments=0,feedback=[],
            latest_loss_path=current['loss_path'],latest_loss_sha256=current['loss_sha256'],latest_score=r['latest_inner_score'],
            incumbent_loss_path=r['inner_loss_path'],incumbent_loss_sha256=r['selection_loss_rows_sha256'],incumbent_score=r['inner_score'],
            initial_tail_gain=record['tail_window_latest_gain']['gain'],initial_tail_band=record['tail_window_latest_gain']['band'],
            curves=row['curves'],selected_steps=r['selected_steps'],selected_score=r['inner_score'])
        evidence.append(dict(job=jid,old_actual_result=row['last_result'],old_actual_result_sha256=sha(row['last_result']),
            current_latest_vs8192=record['tail_window_latest_gain'],latest_vs_pre_window_incumbent=record['latest_vs_pre_window_incumbent'],
            selection_rationale='Actual sustained tail learning with conditional uncertainty; execute one finite rung, not a promise of parent or official gain'))
        # Genuine zero-update resume: all four restore optimizer/RNG/latest/best
        # and do no old/new optimization. This is an engineering gate only.
        job=dict(row['base_job']);out=testroot/(jid+'_zero_update');jp=testroot/(jid+'_zero_update.json')
        job.update(id=jid+'_zero_update_gate',job_id=jid+'_zero_update_gate',out=str(out),target_steps=14336,
            parent_checkpoint=r['checkpoint_path'],parent_checkpoint_sha256=r['checkpoint_sha256'],v2_snapshot=str(source),v2_sources=v2sources)
        write(jp,job);subprocess.run([PYTHON,'-X','utf8','-B',str(source/'worker_v2.py'),'--job',str(jp)],check=True,stdout=subprocess.DEVNULL)
        # Import only the original own-source modules required by its checkpoint.
        sys.path.insert(0,base['snapshot'])
        before=pickle.loads(Path(r['checkpoint_path']).read_bytes());after=pickle.loads((out/'checkpoint.pkl').read_bytes())
        import torch
        if not eq(before['optimizer'],after['optimizer']) or not eq(before['numpy_rng'],after['numpy_rng']) or not torch.equal(before['torch_rng'],after['torch_rng']):raise ValueError('Genuine optimizer/RNG resume differs')
        if before['latest_parameter_sha256']!=after['latest_parameter_sha256'] or before['selected_parameter_sha256']!=after['selected_parameter_sha256'] or before['preprocessing_sha256']!=after['preprocessing_sha256']:raise ValueError('Genuine parameter/preprocessor resume differs')
        if read(out/'CURVES.json')!=row['curves'] or read(out/'STAGES.json')!=read(Path(row['last_result']).parent/'STAGES.json'):raise ValueError('Zero-resume repeated/changed actual trajectory')
        if not np.array_equal(np.load(out/'prediction.npz',allow_pickle=False)['prediction'],np.load(Path(row['last_result']).parent/'prediction.npz',allow_pickle=False)['prediction']):raise ValueError('Zero-resume changed selected prediction')
    tests.append('All4 actual14k checkpoints zero-update resume: optimizer/RNG/latest/best/preprocessing/fullcurves/events/selectedpred exact')
    # Two genuinely new FIT updates from one actual PC checkpoint: uninterrupted
    # versus split/resumed. Four total test updates, none repeated from old180.
    chosen=ELIGIBLE[-1];row=state['jobs'][chosen];outputs={}
    for name,target,parent in [('whole',14338,row['checkpoint_path']),('first',14337,row['checkpoint_path']),('second',14338,str(testroot/'first/checkpoint.pkl'))]:
        job=dict(row['base_job']);out=testroot/name;jp=testroot/(name+'.json')
        job.update(id='genuine_resume_'+name,job_id='genuine_resume_'+name,out=str(out),target_steps=target,
            parent_checkpoint=parent,parent_checkpoint_sha256=sha(parent),v2_snapshot=str(source),v2_sources=v2sources)
        write(jp,job);subprocess.run([PYTHON,'-X','utf8','-B',str(source/'worker_v2.py'),'--job',str(jp)],check=True,stdout=subprocess.DEVNULL)
        outputs[name]=pickle.loads((out/'checkpoint.pkl').read_bytes())
    a,b=outputs['whole'],outputs['second']
    if a['latest_parameter_sha256']!=b['latest_parameter_sha256'] or not eq(a['optimizer'],b['optimizer']) or not eq(a['numpy_rng'],b['numpy_rng']) or not eq(a['torch_rng'],b['torch_rng']):raise ValueError('Actual split continuation differs')
    if a['model'].events!=b['model'].events:raise ValueError('Actual split event trajectory differs')
    tests.append('Actual PC two-update whole vs1+resume1 latestparameters/optimizer/RNG/FITevents exact;4 testupdates outside research')
    gate=dict(passed=True,checks=tests,old_segments_repeated=0,research_long_training_started=False,test_optimizer_updates_total=4,
        source_hashes=v2sources,base_sources_unchanged=True,no_GPU=True,outer_or_official_used=False)
    write(ROOT/'ENGINEERING_GATE.json',gate)
    session=dict(schema='actual_checkpoint_gain_allocation_v2',v2_snapshot=str(source),v2_sources=v2sources,base_snapshot=base['snapshot'],base_sources=base['sources'],
        old_run=str(OLD),eligible_jobs=ELIGIBLE,actual_evidence=evidence,deadline_iso='2026-10-03T03:00:00+00:00',
        max_workers=11,minimum_free_gb=3,start_below_cpu_percent=92,initial_actual_completed_segments=180,initial_actual_jobs=18,
        retained_old_checkpoints_and_incumbents=True,base_model_loss_lr_seed_width_unchanged=True,
        maximum_new_segments=20,minimum_new_evidence_rung=16384,maximum_steps=32768,
        confidence_scope='Conditional same-ID actual checkpoint rowloss differences; not independent training noise or causal guarantee',
        actual_completed_tree_replay_only=True,unknown_future_scores_not_fabricated=True,outer_reward_forbidden=True,official_reward_forbidden=True,
        new_model_structure_claim=False,full_DreamRSI_RRSI_replication=False,engineering_gate_sha256=sha(ROOT/'ENGINEERING_GATE.json'))
    write(RUN/'SESSION.json',session);write(RUN/'STATE.json',dict(jobs=jobs,events=[],completed_segments=0,prepared_only=True))
    write(ROOT/'V2_RESOURCE_PLAN.json',dict(prepared=True,run_dir=str(RUN),controller=str(source/'controller_v2.py'),
        run_command=[PYTHON,'-X','utf8','-B',str(source/'controller_v2.py'),'run','--run-dir',str(RUN)],
        eligible=evidence,excluded_actual_jobs=14,reason='Correct parentband plateau scope while concentrating on demonstrated unfinished latest-checkpoint learning',
        source_hashes=v2sources,model_hyperparameters_changed=False,waiting_for_root_launch=True))
    print(dict(prepared=True,run_dir=str(RUN),eligible_jobs=4,old_segments_repeated=0,maxnewsegments=20,maxsteps=32768,gate_passed=True,long_training_started=False))
if __name__=='__main__':prepare()
