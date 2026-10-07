"""Build source-only audit/protocol artifacts; never imports learner/helpers."""
from pathlib import Path
import urllib.request,json,hashlib,ast
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OLD=ROOT/'model_dream/after_leaf_competition_feedback';HIST=Path(r'D:\AI+钢铁2\research\20261002_until22')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
bindings=[]
def bind(p):bindings.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size));return p.read_text(encoding='utf-8-sig')
def main():
    primary=HERE/'PRIMARY_SOURCE';primary.mkdir(exist_ok=True)
    commit_file=primary/'COMMIT.json'
    if not commit_file.exists():
        request=urllib.request.Request('https://api.github.com/repos/jsyoon0823/VIME/commits/master',headers={'User-Agent':'source-audit'})
        commit=json.loads(urllib.request.urlopen(request,timeout=30).read())['sha'];write(commit_file,dict(repository='https://github.com/jsyoon0823/VIME',commit=commit))
    commit=read(commit_file)['commit']
    for name in ('vime_self.py','vime_utils.py','README.md'):
        p=primary/name
        if not p.exists():p.write_bytes(urllib.request.urlopen('https://raw.githubusercontent.com/jsyoon0823/VIME/'+commit+'/'+name,timeout=30).read())
        bind(p)
        if name.endswith('.py'):ast.parse(p.read_text())
    bind(commit_file)
    for name in ('masked_context.py','denoising_training.py','context_attention.py','model_common.py'):
        p=HIST/'snapshots/587db817464db00d61d4'/name;ast.parse(bind(p))
    masked={}
    for p in sorted((HIST/'results').glob('E22[1-4]_*.json')):
        r=json.loads(bind(p));curves=Path(r['curves_path']);cv=json.loads(bind(curves)) if curves.exists() else None;masked[p.name]=dict(result=r,complete_curves=cv);print(p.name,r['status'],r['metrics']['mae'],r['selected_settings']['epochs'])
    histories={}
    for name in ('ADAPTIVE_HINGE_ROOT_ENGINEERING_RESULT_REVIEW.json','SYMBOLIC_TOPOLOGY_ROOT_ENGINEERING_RESULT_REVIEW.json','LEAF_COMPETITION_ROOT_ENGINEERING_RESULT_REVIEW.json'):
        p=ROOT/'reviews'/name;histories[name]=json.loads(bind(p))
    prior=json.loads(bind(ROOT/'model_dream/after_adaptive_hinge_feedback/HISTORY_BINDINGS.json'))
    # Verify previously read immutable actual sources/reports again; do not load models.
    for entry in prior['bindings']:
        p=Path(entry['path'])
        if sha(p)!=entry['sha256']:raise RuntimeError('Prior evidence drift '+str(p))
    proposal=dict(status='SOURCE_ONLY_NEW_PRETEXT_SUPERVISION_PILOT',family='MODEL_DREAM_CORRUPTION_IDENTIFICATION_ORIGIN',arms=['aligned','shuffled'],
      question='Does learning empirical field compatibility by identifying replaced fields create a useful Time representation beyond the same reconstruction origin with nonaligned mask supervision?',
      hypothesis='Physical inputs contain dependent measured quantities. A corruption discriminator may encode their consistency before scarce target gradients select the representation. Such consistency may be irrelevant to Time or favor nuisance relations; benefit is unknown.',
      scientific_recipe=dict(encoder='2 hidden48 SiLU layers',preprocessing='fit numeric median/std clip8; nominal spout onehot unknown',corruption='per-original-field Bernoulli.3 empirical column permutations within current fit; actualchanged labels correct collisions',pretraining='40epochs AdamW.001 decay.001 batch128 clip5; BCE(mask)+2 field-averaged reconstruction; both arms identical corruption and init; control rowshuffles each label column keeping prevalence',supervision='No labels/parent/query in pretraining. Finelearning120epochs max with25stale; deployed physical Time MAE; zero Time head; encoder+Time head train, otherheads unused',origin='fit median Time head at fineepoch0 after fit-only pretraining',query='clean X encoder->Time, Iron exact parentcopy; no reconstruction/mask estimation/labels/calibration at serving',refit='selected supervised clock only; ownfit recomputes prep/donors/pretraining40/weights; fresh optimizer, no retainedselectionstate'),
      controls='Samegraph/init/optimizer/order/corruptions/reconstruction/labelmarginals and fixedpretrainingclock. Mask alignment is only treatment. Gradient spectra and actual learned capacity are not equal by proof; placebo mask noise can hurt.',
      novelty_boundary='Old masked_context already trains100epoch wholefield denoising, frozen/adapted encoder, parentresidual labelmemory context/PC. Oldmask is explicitly supplied through indicator+learnedtoken; no corruption identification head/loss. Proposed hiddenmask empirical replacements and detection supervision change origin; shared reconstruction itself is not new. Not fullVIME, semiVIME, externalunlabelleddata or classification reproduction.',
      author=dict(repository='https://github.com/jsyoon0823/VIME',commit=commit,read_sources=['vime_self.py','vime_utils.py'],adaptations=['whole-original-field nominal handling','unboundednumeric reconstruction MSE plus categoricalCE','2layerencoder48','repeated fitlocal corruption','shuffledmask counterfactual','physicalTime finelearning']),
      engineering=dict(fold='dev0',worker='original worker_template.learning_calls',fits=4,pretraining_epoch_cap=160,supervised_epoch_cap=480,total_epoch_cap=640,seed=2026100301,selection_labels='inner only',outer_targets='NaN selective tr-only decoder',outer_scored=False,root_source_gate_required=True),
      formal=dict(status='NOT_QUEUED_SEPARATE_ROOT_GATE',fits=8,total_epoch_cap=1280,twofold=True),
      resources=dict(native_threads=1,core_cap=20,reserved_logical_cores=2,preimport_gib=5.9,runtime_reserve_gib=5,parallel_preimport_gib=7.5,idle_one=3,idle_two=4),
      official_reward_used=False,external_data_weights=False,unknown_gain=True,reused_development=True,no_parameter_sweep=True)
    write(HERE/'PROPOSAL.json',proposal);write(HERE/'HISTORY_BINDINGS.json',dict(bindings=bindings,old_masked_complete_results_and_curves=masked,latest_reviews=histories,verified_prior_bindings=prior['bindings'],coverage='bounded actualgraph difference, not keyword-only or allselfsupervision novelty'))
    mainhash=sha(HERE/'corruption_origin.py');source=HERE/'actual_engineering/SOURCE';source.mkdir(parents=True,exist_ok=True)
    common=(OLD/'actual_engineering/SOURCE/common.py').read_text();common=common.replace('ADAPTIVE_HINGE_SOURCE_ROOT_REVIEW','CORRUPTION_ORIGIN_SOURCE_ROOT_REVIEW').replace("{'adaptive_hinge.py','numeric_contracts.py'}","{'corruption_origin.py','synthetic_contracts.py','numeric_contracts.py'}").replace('adaptive_hinge.py','corruption_origin.py').replace('7429c47d7283e8670d2478bb66ef09b894b22fb39c8987cae5917519bab330df',mainhash);(source/'common.py').write_text(common,encoding='utf-8')
    launch=(OLD/'actual_engineering/SOURCE/launch.py').read_text();launch=launch.replace("('additive','interaction')","('aligned','shuffled')").replace('maximum_structural_epochs=144,maximum_exact_LP_calls=1396','maximum_total_epochs=640').replace("actual_structural_epochs=sum(r['actual_structural_epochs'] for r in reports.values()),actual_exact_LP_calls=sum(r['actual_LP_calls'] for r in reports.values())","actual_total_epochs=sum(r['actual_total_epochs'] for r in reports.values())");(source/'launch.py').write_text(launch,encoding='utf-8')
    checks={}
    for p in sorted(source.glob('*.py')):ast.parse(p.read_text());checks[p.name]=dict(AST='PASS',sha256=sha(p))
    write(HERE/'actual_engineering/SOURCE_CHECKS.json',checks)
    files=[p for p in HERE.rglob('*') if p.is_file() and p.name!='SOURCE_MANIFEST.json'];write(HERE/'SOURCE_MANIFEST.json',{p.relative_to(HERE).as_posix():sha(p) for p in files})
    print(json.dumps(dict(status='SOURCE_READY_NO_ACTUAL_FIT',mainhash=mainhash,bindings=len(bindings),oldmaskedresults=len(masked),helpers=checks)))
if __name__=='__main__':main()
