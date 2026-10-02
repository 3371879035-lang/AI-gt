"""Freeze source and causal proposal; dispatch only after source publication."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,hashlib,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    feedback=['REVIEW_39A.json','REVIEW_39B.json']
    if not all((ROOT/n).is_file() for n in feedback):raise ValueError('Missing measured mechanism feedback')
    tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf8'))['independent_gate_ensemble_tests']
    if tests['passed']!=8 or tests['source_sha256']!=sha(ROOT/'independent_gate_ensemble.py') or tests['tests_sha256']!=sha(ROOT/'test_independent_gate_ensemble.py'):
        raise ValueError('Current source lacks bound contracts')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf8'))
    originals={n:ROOT/n for n in ['independent_gate_ensemble.py','field_presence_learning.py','tangent_specialization.py','partition_attention.py','model_common.py']}
    originals['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={n:sha(p) for n,p in originals.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n,p in originals.items():
        dest=source/n
        if dest.exists() and sha(dest)!=files[n]:raise ValueError('Frozen source changed')
        if not dest.exists():shutil.copyfile(p,dest)
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),batch=40,jobs=12,source_hash=digest,
        status='tested frozen independent-encoder structural ensemble pilots; accuracy unknown',
        feedback_sha256={n:sha(ROOT/n) for n in feedback},selected_policy=policy['selected_policy'],
        rationale='Batch39 learned actual input structures. MLP beats fully-open+.286094/+.146580 but W07-.376502/-.577204; Attention beats open+.307131/+.028724 but W07-.300741/-.390329. Single-model fit-query gaps remain1-2.5seconds. Gates alone are insufficient. Test variance/ensemble task cooperation together with separate learned structures, rather than rotate gate cost/temperature/seeds or infer all Attention failures.',
        mechanism='Four independently initialized encoders with disjoint parameters, four distinct22-field gate-location vectors and four fixed current-fit Poisson(1) bootstrap multiplier columns. Each member receives actual official fit rows only. All21numerical fields plus one nominal-category group, no ungatedtrend or parentTime bypass. Deterministic gates feed the physical arithmetic-mean ensemble L1/current-fitTimeSTD risk, matching the serving path; independent stochastic gate draws feed weighted per-member physicalL1 auxiliary learning. Objective is ensemble-risk plus.5mean member-risk plus.003mean expected active-field count. Each member is same256x2SiLU/16tanh or two-block32width Attention/16tanh body as39. No sharedweight/BatchEnsemble, labelmemory, PC reconstruction penalty, outputdelta extrapolation or frozen teacher.',
        controls=['E366 learned coupled MLP versus E367 fully-open coupled MLP: exact same initialized body parameters, same bootstrap draws, permutations and stochastic draws; gates/objective field-cost differ.',
                  'E366 versus E368 learned member-only MLP: same capacities/gates/bootstrap/draws, aggregate physical risk computed but has zero task gradient. Tests prove an excluded member is reached by ensemble loss but not its zero-weight bootstrap loss.',
                  'E369 learned coupled Attention versus E370 fully-open coupled Attention and E371 learned member-only Attention. Both backbones have explicit controls, independently selected by the same inner TimeMAE policy; selected durations may differ.'],
        historical_difference='Prior shared-body BatchEnsemble changes low-rank per-member factors of common dense matrices. Prior warm thirteen-expert experiments start at fit-local fixed W07 feature recipes/checkpoints and have no independently learned whole-field structures. This starts fromscratch and trains distinct input gates and body parameters under deterministic serving ensemble risk plus bootstrap auxiliary member risks. It is a measured-mechanism continuation, not a new name for an unchanged historical recipe.',
        attribution='Reuses independently written hard-concrete field gate formula from39, inspired only by Louizos etal ICLR2018 paper/author repository. This ensemble supervision design is custom; no claim to reproduce a paper, full Dream-RSI/RRSI or arbitrary source self-writing.',
        primary_sources=['https://arxiv.org/abs/1712.01312','https://github.com/AMLab-Amsterdam/L0_regularization'],
        data_boundary='Only current-fit official rows/Time targets build preprocessing, gate/body gradients, bootstrap columns and logmedian/std. Bootstrap is observation weighting, never generated data. Current-fit Iron labels do not affect Time. Query truths never reach fit/refit/bootstrap; inner selection truth chooses epoch0..220 only. Outer fixedepoch refit rebuilds every initializer/gate/body/statistic/bootstrap on its currentfit. ParentTime unused, Iron copied bitwise. No full-data teacher/OOF shift, test label reverse engineering, official rewards, external data/weights, RL or uploads.',
        diagnostics='Actual per-member gate probabilities/zero/one counts, union/intersection, gate-location spread, fit member/ensemble MAE, member output spread and fit residual correlations; query and matched-parent differences. Fit correlation is not unseen complementarity, gate deletion is not causal discovery, bootstrap draws are not independent validation worlds. K0/K1/K3 not claimed: no predictive-coding inference in this batch.',
        tests=tests,engineering_only=True,
        resource='12 pilots6arms x2reused dev partitions, priority dispatch under existing verified2228daemon.1.8GB futurepeak plus actualRSS,1thread,>=5GBreserve/CPUheadroom. Twoepoch1377row/fourmember syntheticengineering fixture finite, measured peak~.495GB forAttention; not efficacy/full-budget memory upperbound. No foreignAI process/files modified.',
        stop_rule='If clearly negative change actual structure/learning/origin, do not rotate unchanged ensemble count/auxweight/field-cost/temperature/seed. Both folds repeatedly observed; no independentworld/untouched-confirmation claim.',
        LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,full_Dream_RSI_RRSI=False,source_designed_by_Codex=True)
    p=ROOT/'BATCH_40_PROPOSAL.json'
    if p.exists():raise FileExistsError('Duplicate proposal')
    save(p,proposal);jobs=[]
    arms=[('E366_IndependentGatedEnsemble_MLP',{}),('E367_OpenIndependentEnsemble_MLP',{'gate_mode':'open'}),
          ('E368_GatedMemberOnly_MLP',{'coupled':False}),('E369_IndependentGatedEnsemble_Attention',{'backbone':'attention'}),
          ('E370_OpenIndependentEnsemble_Attention',{'backbone':'attention','gate_mode':'open'}),
          ('E371_GatedMemberOnly_Attention',{'backbone':'attention','coupled':False})]
    for i,(eid,c) in enumerate(arms):
        for j,f in enumerate(['dev0','dev1']):
            pd=ROOT/'data/parents_w07'/f;meta=json.loads((pd/'metadata.json').read_text('utf8'))
            jobs.append(dict(job_id=eid+'__'+f,experiment_id=eid,module='independent_gate_ensemble.py',config=c,
                root=str(ROOT),fold=f,seed=261002,order=-4000+i*2+j,source_directory=str(source),source_hash=digest,source_files=files,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
                parent_prediction_sha256=sha(pd/'predictions.npz'),parent_metadata_sha256=sha(pd/'metadata.json'),
                feedback_sha256=sha(ROOT/'REVIEW_39B.json'),proposal_sha256=sha(p),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
                claims_scope='LOCALONLY/independent bodies plus learned field structure/ensemble supervision/two reused folds',
                official_scores_used_for_fit_calibration_or_reward=False))
    save(ROOT/'FROZEN_JOBS_40.json',jobs);print(json.dumps(dict(frozen_jobs=12,source_hash=digest,dispatched=False)))

def dispatch():
    out=ROOT/'BATCH_40_DISPATCH.json'
    if out.exists():raise FileExistsError('Already dispatched')
    if datetime.now(timezone.utc)>=datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Expired authorization')
    receipt=json.loads((ROOT/'PUBLISH_STATE.json').read_text('utf8'))
    if receipt.get('status')!='published' or not receipt.get('commit'):raise ValueError('Source publication not confirmed')
    jobs=json.loads((ROOT/'FROZEN_JOBS_40.json').read_text('utf8'))
    manifest=json.loads((ROOT/'PUBLISH_MANIFEST.json').read_text('utf8'))
    published={q['path']:q['sha256'] for q in manifest['files']}
    for j in jobs:
        if j['proposal_sha256']!=sha(ROOT/'BATCH_40_PROPOSAL.json'):raise ValueError('Changed proposal')
        for n,d in j['source_files'].items():
            path=Path(j['source_directory'])/n
            if sha(path)!=d:raise ValueError('Frozen source changed')
            remote='research/steel2_until22_20261002/'+path.relative_to(ROOT).as_posix()
            if published.get(remote)!=d:raise ValueError('Frozen source not present in successful publication manifest')
        if (ROOT/'jobs'/(j['job_id']+'.json')).exists():raise ValueError('Duplicate job')
    for j in jobs:save(ROOT/'jobs'/(j['job_id']+'.json'),j)
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),jobs=[j['job_id'] for j in jobs],proposal_sha256=sha(ROOT/'BATCH_40_PROPOSAL.json'),
                  source_publication_commit=receipt['commit'],source_publication_time=receipt.get('time'),existing_daemon_only=True))
    print(json.dumps(dict(dispatched=12,existing_daemon_only=True)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dispatch',action='store_true');dispatch() if p.parse_args().dispatch else prepare()
