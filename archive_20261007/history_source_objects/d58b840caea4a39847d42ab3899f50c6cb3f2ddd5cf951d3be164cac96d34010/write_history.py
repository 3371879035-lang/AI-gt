"""Read-only bounded structural-learning source audit. No model execution."""
from pathlib import Path
import hashlib,json

BASE=Path(r'D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\architecture_learning')
R=Path(r'D:\AI+钢铁\research\bold_search_20261002\relation_origin_v34')
S=Path(r'D:\AI+钢铁2\research\20261002_until22')
C=Path(r'C:\Users\huani\Desktop\AI+钢铁云\02_研究工程')
files=[R/'snapshot/relation_model.py',R/'controller.py',R/'ROOT_CURVE_INTERPRETATION.json',
       S/'field_presence_learning.py',S/'independent_gate_ensemble.py',S/'constructive_cascade.py',
       S/'REVIEW_39A.json',S/'REVIEW_39B.json',S/'review_independent_ensemble.py',
       Path(r'D:\AI+钢铁1\driver\dream_v7.py'),
       Path(r'D:\AI+钢铁2\research\20261003_causal_reset\model_execution\bilevel_service_model.py'),
       C/'cloud_steel_high_upside_20261001/realmlp_validation_selected_20261002/prepare.py']
evidence=[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files if p.is_file()]
v=json.loads((R/'ROOT_CURVE_INTERPRETATION.json').read_text(encoding='utf-8-sig'))
learned=[r for r in v['new_curve_summaries'] if 'learned_graph' in r['job']]
a=json.loads((S/'REVIEW_39A.json').read_text(encoding='utf-8-sig'))
b=json.loads((S/'REVIEW_39B.json').read_text(encoding='utf-8-sig'))
report={
 'schema':'bounded_architecture_learning_history_v1','mode':'READ_ONLY_SOURCE_AND_AGGREGATE',
 'original_files_changed':False,'models_or_project_scripts_executed':False,'processes_inspected':False,
 'scope':{'roots':[r'D:\AI+钢铁\research',r'D:\AI+钢铁1\driver',str(S),str(C)],
          'search':'Python source names/text for DARTS, hard-concrete, L0 gates, STE/straight-through topology, supernet, architecture logits; exact primary hits and existing aggregated reviews inspected.',
          'limits':['Bounded keyword/source follow-up, not exhaustive semantic search of every project file.',
                    'Dependency/package-only matches are not evidence of an actual research model.',
                    'No source was run and no underlying saved model was replayed for this audit; actual training status is taken from hashed existing result reviews.']},
 'existing_training_structural_learning':[
  {'mechanism':'V34 shared column topology with hard forward adjacency and sigmoid STE',
   'source':str(R/'snapshot/relation_model.py'),'source_lines':['37-46','55-89','111-115','196-208'],
   'actual_structure':'Trainable column-head/column-tail vectors and topology bias determine hard edges; backprop surrogate updates those structural variables while feature weights also learn. Allowed graph shape is hand-defined (23 tokens/2 blocks/4 heads); operator classes and depth are fixed.',
   'actual_evidence':{'reviewed_unique_jobs':v['reviewed_unique_jobs'],'learned_graph_curve_rows':len(learned),
                      'edge_change_range':[min(r['edge_changes'] for r in learned),max(r['edge_changes'] for r in learned)],
                      'frozen_winner_aggregates':v['frozen_winner_aggregates']},
   'classification':'Real task-trained edge/topology selection inside a fixed superstructure, not arbitrary self-written architecture.',
   'avoid_repeat':'Do not call cosine/STE learned edge deletion a new first structural-Dream mechanism; change the actual operation grammar/estimation question and keep this negative comparator.'},
  {'mechanism':'Batch39 hard-concrete whole-field presence learning',
   'source':str(S/'field_presence_learning.py'),'source_lines':['15-29','36-54','80-88','121-152'],
   'actual_structure':'22 global stochastic field gates; one nominal block gate, stretched/clipped logistic sample, expected-active-field penalty, jointly learned gate locations and body weights, deterministic inference gates. No ungated bypass.',
   'actual_evidence':{'completed_MLP_jobs':len(a['observed']),'completed_Attention_jobs':len(b['observed']),
       'MLP_gate_active_counts_reported':[12,14],
       'MLP_vs_open_local_points':[0.286094,0.146580],
       'MLP_vs_matching_W07_local_points':[-0.376502,-0.577204],
       'Attention_vs_open_local_points':[0.307131,0.028724],
       'Attention_vs_matching_W07_local_points':[-0.300741,-0.390329]},
   'classification':'Real learned input-presence structure, not merely a posthoc importance score; still not graph/operator/depth generation.',
   'limits':'Chosen epochs differ across matched selection-policy arms; gate/noise and full training-duration effects cannot be isolated by score difference alone. Review prose labels Time MAE as s, but official target dictionary uses minutes; numerical scores above are dimensionless local points.',
   'avoid_repeat':'Adding hard-concrete/L0 input gates alone is already done; independent-member gate ensemble also exists.'},
  {'mechanism':'Independent gated ensemble and constructive cascade',
   'source':[str(S/'independent_gate_ensemble.py'),str(S/'constructive_cascade.py')],
   'actual_structure':'Independent encoder/field-gate bodies with Poisson FIT bootstrap and aggregate risk exist. Constructive cascade exposes active prefixes of preallocated weak modules on a declared training schedule.',
   'classification':'First learns field presence per body; second learns added module functions, but fixed stage schedule alone is not a learned grow/stop architecture policy.',
   'limits':'This audit reads implementations plus review source; does not independently recompute their run metrics.'}
 ],
 'controller_search_not_predictor_structure_learning':[
  {'source':str(R/'controller.py'),'source_lines':['121-146','282-318'],
   'mechanism':'Ridge Bayesian UCB over unseen entries of a fixed configs grammar, own-fold actual reward relative to controls, max seven waves.',
   'actual_replay':v['actual_policy_replay'],
   'classification':'Real feedback changes actual branch order, but the trained predictor does not invent operations or alter this candidate grammar. Grammar exhaustion is not learned stopping; equal exhaustive terminals do not establish policy uplift.'},
  {'source':r'D:\AI+钢铁1\driver\dream_v7.py','source_lines':['74-80','89-119','120-139','162-179'],
   'mechanism':'External genome repair/mutation/crossover over fixed GRID plus features/pairs; surrogate critic ranks genome proposals; training consumes selected genome.',
   'classification':'External black-box architecture/config search, not predictor gradients choosing its own computation graph.',
   'previous_audit_warning':'Same exact driver was previously found to maximize utility for reward defined as loss minus reference, reversing the desired reward direction. Do not reuse its critic scheduling without a sign/unit/ranking test. This bounded pass rereads source but does not rerun the engine.'},
  {'source':str(C/'cloud_steel_high_upside_20261001/realmlp_validation_selected_20261002/prepare.py'),
   'classification':'Fixed native RealMLP architecture with checkpoint selection; occurrence of architecture_parameters is not DARTS/operation NAS.'}
 ],
 'not_found_in_bounded_search':[
   'An actually executed operation-level DARTS-style mixed-operator supernet with distinct architecture variables, explicit discrete genotype extraction and matched retraining of that discrete genotype.',
   'A predictor that autonomously chooses a new source-level mathematical operator outside a predeclared grammar; this would require a research actor/compiler layer and should not be attributed to a numerical regression network.'
 ],
 'additional_bilevel_counterexample':{
    'source':r'D:\AI+钢铁2\research\20261003_causal_reset\model_execution\bilevel_service_model.py',
    'source_lines':['75-86','89-96','119-177'],
    'fact':'Existing FIT-internal cross-risk resolves a 96-dimensional LAD output head and updates a fixed BODY representation. Beta is a head coefficient vector, not architecture-edge/operator logits; no discrete operation genotype then fresh retraining is found in this file.',
    'specific_proposed_chain_not_found_in_scope':'W/architecture-alpha learned on separate FIT-only A/B subsets, all210 numeric pair candidates, perturbation-derived hard graph, then discard supernet W and train discrete graph from scratch on full FIT.',
    'limits':'This is a bounded source-homology distinction, not a novelty claim or permission to train. Fixed Iron1/Time3 edge budgets would be human-defined capacity, and perturbation ranking must not be mislabeled as alpha ranking.'},
 'boundary_for_a_nonduplicate_next_design':[
   'Declare exactly what can change: operator identity and connectivity (rather than only feature gates or regression coefficients), and what remains researcher-defined.',
   'If using architecture gradients, isolate architecture selection inside legal FIT subdivisions; keep actual inner/outer/test truth out of workers. Do not introduce a new unacknowledged validation-label channel.',
   'Bind and log architecture variables, hard graph/genotype, active operator count, actual topology change and per-segment choice; graph hashes must genuinely differ when a structural change is claimed.',
   'Compare soft supernet prediction, frozen/discrete decoded graph and actual fresh training of the decoded graph; soft mixing gain does not prove the chosen discrete architecture works.',
   'Require same-FIT strong parent comparison and stop declaring success merely for beating a weak dense/cold control. NAS does not remove development reuse, noise or optimizer insufficiency.',
   'Root/independent actor can choose research methods from evidence; predictor can learn within the admitted structure space. Neither is a guarantee of better scores or full Dream-RSI/RRSI.'
 ],
 'new_experiment_admitted':False,'evidence':evidence}
BASE.mkdir(parents=True,exist_ok=True)
out=BASE/'HISTORY.json';out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'output':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'source_artifacts':len(evidence)},ensure_ascii=False))
