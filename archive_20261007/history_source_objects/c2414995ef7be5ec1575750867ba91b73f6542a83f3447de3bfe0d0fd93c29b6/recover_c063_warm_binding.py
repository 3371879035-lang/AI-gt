"""Extract precise historical C063 warm initialization recipe from Git objects.

Only own cached metadata and authenticated fetched Git objects are read. No
other AI checkout, fitted full-deployment checkpoint or 322 CSV is consumed.
"""
from pathlib import Path
import json,hashlib,subprocess
import numpy as np

ROOT=Path(__file__).resolve().parent
RESEARCH=ROOT.parents[1]
BARE=RESEARCH/'prediction_intervals_20261003/remote_history.git'
REF='refs/heads/audit-c063-source'
PREFIX='research/steel2_20261001/'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def git(path):return subprocess.check_output(['git','--git-dir='+str(BARE),'show',REF+':'+PREFIX+path])


def main():
    names=['prepare_B13.py','prepare_B08.py','snapshots/24ba3f6e713d67f4a44d/worker.py',
           'snapshots/24ba3f6e713d67f4a44d/warm_channel_coupling.py']
    recovered=[]
    for name in names:
        raw=git(name);target=ROOT/'git_source'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=raw:raise ValueError('Do not replace historical source')
        target.write_bytes(raw);recovered.append(dict(path=PREFIX+name,local_path=str(target),sha256=sha(target)))
    prepare=(ROOT/'git_source/prepare_B13.py').read_text(encoding='utf-8')
    frozen=(ROOT/'git_source/snapshots/24ba3f6e713d67f4a44d/warm_channel_coupling.py').read_text(encoding='utf-8')
    if "m.get('job',{}).get('id')=='pool_base_260975'" not in prepare:raise ValueError('Unexpected initializer')
    if 'loss=torch.abs(predicted-truth[batch]).mean()/model.loss_scale' not in frozen:raise ValueError('Unexpected historical objective')
    recipe=read(ROOT/'PRIVATE_W07_RECIPE_RECOVERY.json')
    member=recipe['jobs']['pool_base_260975']
    if recipe['members'][6]['rebuilt_job']!='pool_base_260975' or member['seed']!=260975:raise ValueError('Wrong member')
    coefficient=.5*.3/len(recipe['roles']['base6'])+.5/len(recipe['roles']['top16'])
    plan=read(ROOT/'MATCHED_C063_CONTROL_PLAN.json')
    outer=[];inner=[]
    for fold_record in plan['current_fold_details']:
        fold=fold_record['fold'];queryset=next(x for x in fold_record['sets'] if 'outer_FIT/query' in x['roles'])
        matches=[Path(p) for p in queryset['matched_metadata_paths'] if read(p)['job']['id']=='pool_base_260975']
        if len(matches)!=1:raise ValueError('Exact outer warm initializer missing')
        meta=read(matches[0]);checkpoint=matches[0].parent/'weights.pt'
        outer.append(dict(fold=fold,stage='refit',member_index=6,job_id=member['id'],seed=member['seed'],
            checkpoint_path=str(checkpoint),checkpoint_sha256=sha(checkpoint),metadata_path=str(matches[0]),
            metadata_sha256=sha(matches[0]),fit_rows=len(meta['fit_idx']),evaluation_labels_used=False,
            actual_same_current_outer_FIT=True,source_sha256=meta['source_sha256']))
        inner.append(dict(fold=fold,stage='selection',member_index=6,job_id=member['id'],seed=member['seed'],
            fit_rows=fold_record['inner_fit'],fit_role='current inner FIT only, excluding selection and outer query',
            checkpoint_available=False,training_recipe=member['recipe'],source_sha256=recipe['source_sha256'],
            missing_calibrated_inner_parent_members=52,
            note='Four unique FIT sets: current inner FIT plus its three own-FIT calibration folds, each with thirteen noncanonical W07 members.'))
    report=dict(status='exact_warm_initializer_recipe_and_existing_outer_weights_recovered_not_trained_current_C063',
        fetched_Git_ref=REF,commit='456f589b6f83ba0ce12ab42bce684f92bc8d462c',source_objects=recovered,
        member_index=6,member_seed=260975,member_job=member,
        member_source_sha256=recipe['source_sha256'],member_coefficient=coefficient,
        initial_basis='The actual learned additive Time member pool_base_260975, not any of the six canonical seeds and not a T2 seven-network capsule.',
        coupling_config=dict(coupling='bilinear',readout='direct',max_epochs=120,
            coupling_seeds=[261001,261002],learning_rate=.001,weight_decay=.01,batch_size=256,
            clip_grad_norm=2.,selection_every_epochs=10,head_initial_zero=True,
            objective='original-unit Time expert absolute error normalized by own FIT mean',
            optimizer='ordinary AdamW, not SAM in original C063 snapshot'),
        existing_outer_warm_initializers=outer,missing_inner_warm_initializers=inner,
        historical_snapshot_is_authoritative=True,latest_warm_channel_source_has_later_extensions=True,
        historical_training_parent_usage='Only train_composition_oof_parent_mae diagnostic and returned train_prediction; the original frozen optimization equation and selected query predictions do not use FIT parent values.',
        exact_protocol_missing_models=858,
        minimal_equation_equivalent_control_missing_models=156,
        minimal_scope_limit='Requires an explicit independent adapter/gate omitting unused OOF training diagnostics. It is not a byte-identical original worker/nested protocol and must not claim complete historical teacher regeneration.',
        minimal_required_calibrated_parents='Actual W07 own-inner-FIT calibration and selection query predictions; no borrowed outer/full-training teacher.',
        why_inner_parent_OOF_is_not_a_training_label='Original C063 trains the standalone warm expert with FIT ground truth; W07 parent only defines held-out composition for selection/inference. However original historical protocol also collected nested OOF diagnostics.',
        recommended_next_gate=[
            'Use the recovered frozen snapshot C063 source, not the later SAM/composition-risk extension.',
            'Train missing pool_base_260975 checkpoint on each exact inner FIT with its recovered recipe/seed/source; audit no selection/query IDs in warm fit.',
            'Recreate selection W07 query parents from 19 actual same-FIT members and FIT-only calibration; reused outer caches must retain exact IDs and hashes.',
            'Tiny and actual same-state checks must show altering an unused FIT-parent diagnostic does not change optimizer gradients, coupling updates, selected epoch, or query prediction.',
            'If adopting minimal equation-equivalent route, declare omitted FIT OOF diagnostics; if requiring full old protocol, build the complete 858 missing member fits and nested metadata.',
            'Only after lawfully fitting/frozen refitting the head and recording metrics call it a matched current-fold C063 algorithm control.'
        ],model_training_started=False,current_C063_control_ready=False,original_sealed_confirmation_used=False,
        other_AI_directory_or_process_accessed=False,official_322_CSV_supervision_used=False)
    (ROOT/'C063_WARM_BINDING_RECOVERY.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    plan['exact_C063_warm_recipe_binding_recovered']=True
    plan['C063_exact_warm_checkpoint_and_source_binding_available']=False
    plan['C063_outer_warm_checkpoint_and_source_binding_available']=True
    plan['C063_inner_warm_checkpoint_and_source_binding_available']=False
    plan['warm_binding_detail']=str(ROOT/'C063_WARM_BINDING_RECOVERY.json')
    plan['missing_before_exact_control']=['Three current inner FIT pool_base_260975 checkpoints',
        'Missing nested/calibration W07 parents (156 models for explicitly gated equation-equivalent control;858 for full historical protocol)',
        'Actual current-fold C063 head training/refit and recorded metrics']
    plan['required_next_steps'][0]='Exact warm member binding is now recovered from prepare_B13: index6 pool_base_260975 seed260975, source24742...; retrain only missing exact inner FIT initializers.'
    plan['minimal_equation_equivalent_option']=dict(missing_W07_members=156,full_protocol_missing_members=858,
        guard='Separate source adaptation + equivalence gate; omit unused FIT-parent OOF diagnostics explicitly, never call this all historical nested teachers rebuilt.')
    (ROOT/'MATCHED_C063_CONTROL_PLAN.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(exact_initializer_recipe_recovered=True,outer_checkpoints_available=len(outer),
        missing_inner_checkpoints=len(inner),minimal_W07_models=156,full_protocol_W07_models=858,
        historical_optimizer='ordinary AdamW'),indent=2))


if __name__=='__main__':main()
