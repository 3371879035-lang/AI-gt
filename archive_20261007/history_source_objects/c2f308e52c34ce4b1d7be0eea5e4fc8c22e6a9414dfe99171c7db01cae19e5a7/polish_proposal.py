"""Finalize human-readable wording in our own design-only artifacts."""
import hashlib
import json
from pathlib import Path

base=Path(__file__).resolve().parent
proposal_path=base/'MODEL_SELECTED_FOLLOWUP_MECHANISM_PROPOSAL.json'
d=json.loads(proposal_path.read_text(encoding='utf-8'))
d['old_gate_handling']['not_old_continuation']='Create a separately signed supervised_adaptation stage with step 0, newly active encoder parameters and a different objective. Retain old SSL/head clocks at 6000/6000 in provenance. Never describe adaptation as the stopped frozen head reaching 12000.'
d['actual_evidence']['prior_history_summary']='Nine NCA/Mini cold chains completed 102000 updates and 43 saved audits; all failed to beat the actual same-FIT cold T2. Mini common-2000 mean was 95.9235; later FIT improvement did not transfer. Existing anchored, energy and teacher mechanisms are acknowledged in the homology review.'
m=d['mathematics']
m['data']='For each exact scope, F={(x_i,y_i)} contains 1468 FIT rows; x has 22 official original fields and y has two positive physical targets. P_F is the inherited FIT-only standardizer and whole-spout one-hot transform; do not refit it.'
m['reference']='h0_i=f_theta0(P_F(x_i)) is a 32-dimensional vector. theta0 is the exact encoder at SSL6000/frozen-head6000. Cache all 1468 h0_i once in fixed FIT ID order and detach them. The reference is the lawful in-scope SSL function; it provides no teacher target labels.'
m['reference_scale']='v0=(1/(1468*32))*sum_i ||h0_i-mean_F(h0)||_2^2. Require finite v0>1e-12 and fail closed if collapsed. Compute v0 once from FIT features and bind it to the cache.'
m['prediction']='p_it=U_t*exp(clip((W h_theta_i+b)_t+B_t,-6,6)). Restore exact inherited FIT units U, log-base B and head W,b. Encoder/head sizes remain 23->128->128->32 and 32->2.'
m['physical_MAE']='L_MAE(B)=(1/(2*|B|))*sum_{i in B} sum_t |p_it-y_it|/U_t; use float64 reduction.'
m['functional_tether']='D(B)=(1/(32*|B|*v0))*sum_{i in B} ||h_theta_i-stopgrad(h0_i)||_2^2. Equivalently use elementwise mean squared difference divided by v0. Do not divide tensor .mean() by 32 again.'
m['main_objective']='L(B)=L_MAE(B)+0.01*D(B). Update encoder and physical head. Keep projection, reference, preprocessor, FIT units and log-base fixed.'
m['lambda_rationale']='0.01 is one prospective, unoptimized scale: a drift of one reference variance unit contributes 0.01 normalized physical risk. It is a transparent hypothesis choice; it is neither an estimated optimum nor a formal trust-region guarantee.'
d['paired_controls'][2]['purpose']='Same SSL update count and stage graph, with equal supervised adaptation: tests whether marginal corruption adds value.'
d['paired_controls'][3]['purpose']='Completes the 2x2 factorial and separates generic unfreezing from marginal pretraining and tether interactions.'
d['paired_limits'][1]='Factorial interaction = score(marginal_tether)-score(marginal_plain)-score(identity_tether)+score(identity_plain). Report all three fold values and their mean. Three reused folds provide no population significance claim.'
d['data_isolation']['reference_feature_sources']='Use only the current 1468 FIT rows. Query features must not enter reference cache, v0, normalization, parameter choices or training.'
d['data_isolation']['T2_reference']='Reuse exact saved audited same-FIT T2 prediction bindings solely in the local scorer. Never use them as supervision, targets, features or penalties.'
w=d['warm_transition_and_resume_contract']
w['model_restore']='Restore exact terminal encoder, physical head, projection and preprocessing/physical buffers. Validate checkpoint file SHA and complete-state hash against the boundary receipt before any update. Never rewind to an inner-best checkpoint or substitute a source-equivalent cold model.'
w['original_state_ledger']='Retain original SSL6000/head6000 clocks, optimizer configuration and state, RNG, source freeze, ordered FIT IDs, feature/target hashes in parent provenance. Verify the original state with a zero-update decoder audit.'
w['reference_restore']='Copy the fixed terminal encoder/preprocessor and FIT cache h0,v0. Bind reference parameter/buffer hash, cache tensor hash, ordered FIT ID hash and cache construction source, version, dtype and device. Hold all of these fixed across adaptation and resume.'
w['optimizer_transition']='Retain the original AdamW head parameter group order, step counters, moments and hyperparameters. Append the encoder group in stable named source order with the same lr=0.001, weight_decay=0.0001 and actual inherited betas/eps, foreach=False and fused=False. Encoder moments start absent/zero at adaptation step 0, because the old head optimizer never contained encoder parameters. Do not import SSL moments or reset head moments.'
w['transition_naming']='This is a documented parameter-group augmentation at a new objective boundary, not a full same-optimizer resume. Record parent and transformed optimizer hashes before the first update. Map retained head state using verified parameter names.'
w['RNG_transition']='Restore Python, NumPy, Torch CPU, every CUDA RNG and the exact terminal head row generator. Both children in a tether/plain pair inherit identical full state. Require equal row generator state across both SSL parents in the same fold before launch. Preserve archival SSL corruption generator without consuming it.'
w['new_clocks']='Set adaptation step=0 at the fork. After the first update, head AdamW step=6001 and encoder AdamW step=1. Adaptation step6000 represents 6000 new updates; it is not the old frozen head at12000. Store group counters and ancestry clocks separately.'
w['new_state_snapshot']='Save adapted encoder/head, fixed projection/preprocessor/units/log-base/reference and cache, all optimizer groups and state/name mappings, Python/NumPy/Torch CPU/every CUDA RNG, row generator, split seed, ordered IDs, source/config/packet/reference/proposal hashes, stage clock, actual backward ledger, dtype, device and environment. Require full restoration and a zero-update audit.'
w['resume']='Within the new stage, restore all saved state and group counters from the actual terminal. Do not call initializers after RNG restoration, refit preprocessing, refresh reference/cache, lose optimizer moments/batches or rewind to a selected checkpoint. Unknown or stale identity fails closed.'
p=d['prospective_fixed_evaluation']
p['why_deep_enough_to_answer_this_stage_question']='Adaptation receives 6000 full-gradient updates, approximately 523 FIT-row passes at batch size128, after fixed6000 SSL and6000 head history. This matches the prior supervised stage scale. Steps500/2000 are descriptive and6000 is the fixed primary. This budget is not a convergence proof.'
p['daily_resource_contract']='A future engineering gate may consider the same dedicated GPU account and resource cap8. The cap does not imply eight physical workers. Preserve two CPU threads per worker; benchmark actual CUDA cost only after future engineering admission. Wall-clock duration is unknown.'
r=d['prospective_decision_rule']
r['after']='All12 new primary6000 chains must complete and pass saved audits. Signed source, data, reference, optimizer/RNG and counter checks must pass before local own-inner scoring.'
r['mechanism_evidence']='Report per-fold and mean marginal_tether-minus-marginal_plain, marginal_tether-minus-identity_tether and the factorial interaction, with full-FIT risk/drift. Main mechanism evidence requires positive mean deltas for both contrasts. Retain every fold result.'
r['confirmation_admission_gate']='Selected marginal_tether must also have a positive mean joint score delta versus actual same-FIT cold T2, no negative fold joint delta versus that T2 and neither mean target WMAPE worse than T2. Require the mechanism contrasts above. Otherwise close this exact new-stage contract without promotion or automatic extension.'
r['if_pass']='Freeze the recipe and adaptation6000 checkpoint rule before an independently admitted lawful confirmation split and rebuilt same-FIT T2. That later split, source and budget require a separate contract.'
r['if_fail']='Retain every actual result. Select the next research hypothesis from achieved FIT risk, representation drift and paired inner response. Do not rescue this branch by tuning lambda/epochs, editing gates or declaring the entire SSL family a failure.'
r['official_feedback']='Do not use official feedback to select checkpoints, lambda, gradients, mixtures, rewards or label states. This proposal does not request or send an official submission.'
d['decision_interpretation_cases']=[
 {'observed':'Unfreezing improves FIT and inner performance in plain and tether arms, but tether fails to beat plain.', 'meaning':'Achieved frozen-readout limitation is supported in this scope; functional retention benefit is not established. Close the selected tether contract. Any plain fine-tuning follow-up needs its own proposal.'},
 {'observed':'Tether has low drift, poor achieved FIT risk and no inner gain.', 'meaning':'The fixed retention choice underfits. This does not prove SCARF failure. Do not retune lambda against these inner results.'},
 {'observed':'All adaptation arms achieve FIT near99 but weak inner performance.', 'meaning':'Task adaptation allows memorization; useful SSL transfer has not been shown despite actual optimization.'},
 {'observed':'Main arm beats matched controls but stays below cold T2.', 'meaning':'Narrow mechanistic progress only. No promotion or official score claim.'},
 {'observed':'Marginal-versus-identity contrasts are mixed or zero.', 'meaning':'Marginal corruption benefit is not identified at this fixed adaptation budget. Retain fold variation and uncertainty.'},
 {'observed':'Any artifact, restoration, leakage or counter gate fails.', 'meaning':'Invalid measurement. Metrics remain null; repair engineering before making a scientific claim.'},
]
d['scientific_limits']=[
 'All current inner folds have been reused adaptively. No independent confirmation or significance is claimed; three-fold agreement cannot calibrate seed noise.',
 'Activation tether can retain nuisance directions and is sensitive to hidden-basis rotations. An unfrozen head can amplify small encoder changes. Report head norms and drift; no formal generalization bound is asserted.',
 'Nonzero MAE gradients and sampled batch loss slopes are descriptive. The fixed primary prevents retroactive selection and does not establish convergence.',
 'Actual same-FIT cold T2 is a useful fixed control, but it is not the recovered strongest W07/E235 parent. Even a pass cannot prove strongest-parent gain or organizer acceptance.',
 'The stage uses lawful in-scope FIT initialization. A future full-training artifact must reproduce the complete fixed stage sequence from official training data; these fold weights are not a submission artifact.',
]
d['required_engineering_and_scientific_checks_not_run']=[
 'Bind all six signed parent checkpoints, receipts, source/packet/ID hashes and original audit records. Perform a zero-update decoder audit at new stage0 and match original terminal predictions.',
 'CPU synthetic primitive math/autograd checks: float64 physical risk, zero reference gradient, lambda0 equivalence, normalized tether reduction without an extra32 divisor and admitted encoder gradients.',
 'Check same-init child forks for identical parameters, buffers, optimizer, RNG and row batches. All adaptation arms have24354 active parameters and equal group allocation; projection, preprocessor and reference remain fixed.',
 'Check optimizer augmentation: preserve head moments/step6000, use fresh encoder state and a stable parameter-name map. Compare interrupted and uninterrupted state in a strict CPU fixture with identical RNG and batches.',
 'Packet access checks: reject query features/truth, original689, outer rows, test truth and a full-training SSL bank from training. Bind exact1468 FIT order and scope hashes.',
 'Run future CPU actual-packet gate and independently admitted CUDA cost/determinism gate. Fixtures produce no scientific score. Freeze reviewed source, worker, controller, adapter and environment before transfer or launch.',
 'Run a separate saved-decoder process with zero optimizer updates. Recompute FIT risk and rowwise query predictions; verify reference, counters, RNG and checkpoint/prediction hashes.',
 'Keep the old stopped contract and new adaptation stage under distinct signed sources. No automatic retry after metrics, no remote query truth and no local truth read before all12 endpoints pass.',
]
proposal_path.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
proposal_hash=hashlib.sha256(proposal_path.read_bytes()).hexdigest()
validation_path=base/'DESIGN_VALIDATION.json'
v=json.loads(validation_path.read_text(encoding='utf-8'))
v['proposal']['sha256']=proposal_hash
v['written_artifacts'][0]['sha256']=proposal_hash
v['boundary_limit']='Checkpoint bytes and signed receipt bindings are verified. Optimizer/RNG content was not decoded in this design-only task; the full future transition gate remains required.'
validation_path.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'proposal_path':str(proposal_path),'proposal_sha256':proposal_hash,'status':d['status']},ensure_ascii=False,indent=2))
