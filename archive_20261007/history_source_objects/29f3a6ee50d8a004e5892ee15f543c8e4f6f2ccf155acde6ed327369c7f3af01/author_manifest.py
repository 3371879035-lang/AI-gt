from pathlib import Path
import hashlib,json
here=Path(__file__).parent;root=here.parents[1]
sources=[root/'worker_template.py',root/'model_dream/policy_v1.py',
Path('D:/AI+钢铁2/research/20261003_until11/snapshots/8f02da9699b2ff50542f/tensor_anova.py'),
Path('D:/AI+钢铁2/research/20261002_until22/snapshots/8d2594f21a3caf286e67/edge_function_models.py'),
Path('D:/AI+钢铁2/research/20261002_until22/snapshots/09f51de8e5e588239872/rational_equation.py'),
Path('D:/AI+钢铁2/research/20261002_until22/snapshots/9f11e302936e226d22db/distribution_attention.py'),
Path('D:/AI+钢铁2/research/20261002_until22/snapshots/3e412c84479d9005edaf/distribution_forest.py')]
bind=lambda p:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
proposal=dict(id='MODEL_DREAM_P3_NONINTEGER_POWER_ALGEBRA',author='independent live gpt-6.1-sol',
status='SOURCE_AND_SYNTHETIC_READY_AWAIT_ROOT_GATE',real_training_started=False,
question='Do learned noninteger joint power channels transfer better than additive learned power functions when anchored to the exact same W07?',
motivation='Fixed physical HEAD corrections failed internal selection. A changed fit-learned interaction function can be tested independently of pending implicit BODY derivative D1. Prior negatives do not prove this mechanism will work.',
function='logbase=2*tanh(fit_standardized_numeric/2); nominal onehot plus unknown; exponent=.5*tanh(theta)/sqrt(d). product=expm1(sum_j exponent_j logbase_j), additive=sum_j expm1(exponent_j logbase_j)/sqrt(d). Linear scalar head predicts native Time residual against legal fold W07.',
coverage=dict(tensor_anova='Prior elementary symmetric order2/3 products of learned univariate factors. Proposed dense real-exponent monomial channels have unconstrained interaction order and inverse/noninteger powers, with shared exact additive controls. This is a different fixed inductive bias, not universally new expressivity: old nonlinear compositions can approximate it.',
edge_functions='Prior RBF univariate edge sums followed by tanh and another edge layer, plus optional PC. No explicit exp(sum_j learned exponent_j logbase_j) in inspected graph.',
rational='Prior degree2 numerator / learned bounded linear denominator, convex equation profiling. Current channel bases are bounded dimensionless positive features, no target in denominator, no polynomial-ratio solve.',
discarded='CDF/CRPS and generic learned denominator ideas were rejected after actual source reads; already covered.',
scope='Bounded actual-source audit across named snapshots and targeted strings; no universal archive novelty or mathematical novelty claim.'),
protocol=dict(folds=['dev0','dev1'],arms=['additive','product'],seed=2026100301,
max_epochs=180,patience=25,channels=32,batch_size=128,lr=.001,weight_decay=.001,
worker_interface='worker_template.learning_calls -> selection fit_predict(selection_y=B); refit fit_predict(selected_settings) with no outer labels',
parent='data/parents_w07/<fold>/predictions.npz and metadata.json; exact file hashes and parent_recipe_hash must freeze in job before dispatch',
selection='Internal Time MAE minutes selects epoch including exact zero=W07 checkpoint. Refit uses chosen integer epoch, original fixed recipe, fits prep/scales from refit train only. No outer epoch or calibration choice.',
paired_control='Identical prep, parameter tensor shapes, initial raw exponents and zero head, seed, minibatch order, optimizer, epoch budget. Both arms apply the SAME initialization-only FIT-X channel centering and RMS normalization, frozen thereafter and serialized as buffers. Each nondegenerate initial channel and head-weight Jacobian has unit fit RMS. Only product versus additive channel aggregation changes. Exact W07 retained as zero and matched-parent reference. Conditioning differences later or channel correlations are not claimed identical.',
normalization='Each stage recomputes channel mean and centered RMS on that stage fit-X at common raw initialization, scale floor1e-4. No labels/query features used; fixed buffers never update during optimizer/serving. Buffers saved in model state and restored on cold load. This corrects original unmatched small additive Jacobian amplitude before any real fit.',
iron='Exact matched W07 Iron prediction copied unchanged; official units tonnes. Time MAE minutes; compute wall elapsed seconds.',
report='Full paired arms and dev0/dev1, fit and inner curves, zero-choice, cold replay, parent hashes, selected epoch and elapsed. No complete-family policy numeric reward until every frozen control/fold reviewed.',
failure='Nonpositive/nonfinite final prediction invalidates arm rather than silently clipping. Failed family retained as failure evidence, not an invented score. No seed/rank/width/lr continuation.',
threads=1,memory='Root measures live capacity and maintains 5GiB reserve; candidate source has no process control.'),
policy_revision=dict(source='policy_v2.py',reason='v1 globally stops after eight historical negatives before checking genuinely fresh frontier. v2 permits source-gated independent fresh families while D1 pending. Only valid root-reviewed complete family outcomes establish completed-family set. No arbitrary adapter mutation.',
integration='Root must explicitly source-review and adapt observed concurrency fields active_families, source_gate_passed, independent_of_active; no static fallback or fake score.'),
read_source_bindings=[bind(p) for p in sources],source_bindings=[bind(here/p) for p in ['power_algebra.py','policy_v2.py','synthetic_contracts.py']],
no_claim='Unknown scores; no official receipt reward, paid API, external data/weights, real-data fit, query teacher/calibration, paper reproduction, prospective superiority.')
(here/'CAUSAL_PROPOSAL.json').write_text(json.dumps(proposal,ensure_ascii=False,indent=2),encoding='utf-8')
print(proposal['status'])
