"""Audit another agent's module read-only; no fitting or optimizer creation."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import numpy as np
import torch
from torch import nn

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
SOURCE = ROOT/'line_history/next/warm_full_function.py'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(path,name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare_controls():
    test = load_module(SOURCE.with_name('test_warm_full_function.py'),'_warm_review_fixture')
    x,q,_,_,_,make = test.synthetic_fixture()
    control = make('message_time')
    detached = make('message_aux_detached')
    # Activate the message and rate graphs in this tiny fixture to avoid
    # testing detachment only where a zero initialized head masks gradients.
    for model in (control,detached):
        with torch.no_grad():
            for layer in model.net.lift:
                layer.weight.fill_(.003)
            model.net.rate[-1].weight.fill_(.005)
    truth = torch.tensor(np.c_[np.full(len(x),530.),np.full(len(x),128.)],dtype=torch.float64)
    body_parameters = []
    gradients = []
    losses = []
    for model in (control,detached):
        t,r,_ = model.net(model.net.inputs(x),model.raw(x),model.rate_center)
        loss = test.physical_loss(t,r,truth,truth.mean(0),model.config['arm'])
        loss.backward()
        rate_params = [p for p in model.net.rate.parameters() if p.requires_grad]
        ids = {id(p) for p in rate_params}
        body = [p for p in model.net.parameters() if p.requires_grad and id(p) not in ids]
        before = [None if p.grad is None else p.grad.clone() for p in body]
        nn.utils.clip_grad_norm_(body,5.)
        if rate_params:
            nn.utils.clip_grad_norm_(rate_params,5.)
        after = [None if p.grad is None else p.grad.clone() for p in body]
        gradients.append((before,after))
        body_parameters.append(body)
        losses.append(float(loss.detach()))
    same_before = all((a is None and b is None) or (a is not None and b is not None and torch.equal(a,b))
        for a,b in zip(gradients[0][0],gradients[1][0]))
    same_after = all((a is None and b is None) or (a is not None and b is not None and torch.equal(a,b))
        for a,b in zip(gradients[0][1],gradients[1][1]))
    same_weights = all(torch.equal(a,b) for a,b in zip(*body_parameters))
    return dict(nonzero_message_and_rate_fixture=True,body_gradients_identical_before_clip=same_before,
        body_gradients_identical_after_separate_clip=same_after,initial_body_weights_identical=same_weights,
        scalar_losses_differ_due_only_to_detached_aux_training=losses,
        optimizer_not_created=True,fit_predict_not_called=True,
        AdamW_reason='Same body parameters, per-parameter clipped gradients, lr/weight_decay and initial moments imply identical body AdamW updates. Rate parameters are separate and no joint clip couples their norms. This is a source/gradient audit, not an executed optimizer trajectory.')


def verify_live_stages(module):
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as data:
        x = data['X'].astype(float)
        names = data['names'].tolist()
    checked = []
    for fold in ('dev0','dev1'):
        path = ROOT/'data/warm_experts'/fold/'manifest.json'
        manifest = json.loads(path.read_text('utf-8'))
        with np.load(ROOT/'data/parents_w07'/fold/'predictions.npz',allow_pickle=False) as parent:
            expected = {'selection':(parent['selection_train_idx'],parent['selection_valid_idx']),
                        'refit':(parent['train_idx'],parent['valid_idx'])}
        for stage in ('selection','refit'):
            entry = manifest[stage]
            fit,query = np.asarray(entry['fit_idx']),np.asarray(entry['query_idx'])
            match = np.array_equal(fit,expected[stage][0]) and np.array_equal(query,expected[stage][1])
            if not match:
                raise ValueError('Root parent/manifest stage differs')
            config = {**module.DEFAULTS,'warm_entries':entry['entries'],
                      'fit_idx':fit.tolist(),'query_idx':query.tolist()}
            checkpoints,sources,coefficients,provenance = module.load_verified(config,x[fit],x[query],names)
            checked.append(dict(fold=fold,stage=stage,expert_count=len(checkpoints),
                fit_rows=len(fit),query_rows=len(query),root_parent_stage_matches=True,
                normalized_coefficient_sum=float(coefficients.sum()),
                original_coefficient_sum=float(sum(e['coefficient'] for e in entry['entries'])),
                exact_fit_checkpoint_mean_scale_and_hashes_verified=True,
                manifest_sha256=sha(path),no_labels_passed_to_loading=True))
    return checked


def main():
    torch.set_num_threads(1)
    source_sha = sha(SOURCE)
    import sys
    sys.path.insert(0,str(ROOT))
    module = load_module(SOURCE,'_warm_review_source')
    # Fixture module imports by its sibling name; resolve only that trusted
    # source directory, and never invoke its test report-writing entrypoint.
    sys.path.insert(0,str(SOURCE.parent))
    controls = compare_controls()
    stages = verify_live_stages(module)
    previous_tests = json.loads(SOURCE.with_name('NEXT_TEST_REPORT.json').read_text('utf-8'))
    stable = source_sha==sha(SOURCE)
    blockers = []
    if not stable:
        blockers.append('Source changed during audit; freeze/review hash must be refreshed')
    if not controls['body_gradients_identical_before_clip'] or not controls['body_gradients_identical_after_separate_clip']:
        blockers.append('Detached auxiliary does not isolate Time body gradient')
    value = dict(time=datetime.now(timezone.utc).isoformat(),source_path=str(SOURCE),
        source_sha256=source_sha,source_stable_during_audit=stable,
        actual_implemented_mechanism='Fit-scoped 13 expert hidden packets project to16-dimensional tokens; cross-expert attention produces messages; zero-initialized per-expert lifts add messages into original hidden shapes; the original trainable median heads map modified hidden values to physical Time. Normalized positive 13-subset coefficients aggregate the complete subset Time function. Parent Time is unused; matching parent Iron is retained.',
        stronger_prior_proposal_not_implemented='Original median heads are retained and remain output paths. This is not a new global decoder dropping median heads, not all19 W07 members, and not a from-scratch double-target predictor.',
        historical_difference='Old member_objective/warm_sharpness couples already compressed scalar predictions; old label_clamped_pc feeds frozen hidden packets into a residual encoder. Here trainable cross-expert hidden messages modify representations before original scalar heads, while expert bodies and heads are jointly optimized and normalized13 subset directly supplies full Time.',
        controls=dict(
            frozen_function='Exact initial normalized13 subset; all weights frozen. Compares original subset itself, not complete19 W07.',
            body_control='Original bodies and median heads train; projects/messages/lifts frozen and bypassed; no rate loss. Same initial Time as message arms.',
            message_time='Body/head learning plus active hidden message path, Time absolute loss only.',
            message_aux_detached='Same message_time Time model; auxiliary Iron product loss uses detached Time and detached pre-message token summary, so it learns only the rate network. Separate clip prevents auxiliary gradient norm from altering body updates.',
            message_joint='Auxiliary Iron product loss can update Time and token/body/message paths. Final Iron prediction remains the supplied parent; auxiliary product Iron is supervision/diagnostic, not deployed Iron.',
            causal_pairs=['message_time versus body_control: hidden message insertion including its training capacity',
                          'message_joint versus message_aux_detached: auxiliary gradient coupling into Time/body, with both rate networks active',
                          'message_aux_detached versus message_time: expected identical Time training trajectory at fixed epochs under current deterministic source and independent clipping; independently selected epochs should coincide if numerical identity holds']),
        detached_gradient_and_clip_audit=controls,
        live_stage_audit=stages,
        outer_labels_boundary='fit_predict receives fit targets and optional inner selection_y only; selection monitors inner Time MAE; refit accepts selected_settings and no outer labels. Checkpoint hash/provenance and ordered fit arrays are verified before body construction. rate_center, raw preprocessing and categories use current fit only.',
        current_fit_api_present=True,
        test_report=dict(count=previous_tests['count'],reported_source_sha256=previous_tests['source_sha256'],
            source_hash_current=previous_tests['source_sha256']==source_sha,
            fit_predict_tested_by_existing_report=False,optimizer_trajectory_tested_by_existing_report=False),
        genuine_blocking_defects=blockers,
        cautions=['Existing test report must bind the final source hash before freeze; old passing report is not proof for subsequently appended fit_predict.',
            'Internal selection starts at epoch1. Epoch0 is not eligible for trainable arms; frozen_function supplies the initial whole-subset reference. Do not label this guaranteed nondegrading parent refinement.',
            'Rate center is derived from fit Iron/Time, but deployed Iron remains parent. Improvements must be attributed to Time; auxiliary fit Iron improvement is not delivered Iron improvement.',
            'Messages/project layers may have zero Time gradients on the first step because lifts initialize tozero. Lift gradient opens the path afterward; this is initialization delay, not proof of mechanism inactivity.',
            'Normalized13 coefficients replace the original .42767857 coefficient mass by1; this is a different full Time function, not exactly W07 without six members or full W07 identity.'],
        no_training_launched=True,no_optimizer_created=True,no_other_agent_source_modified=True)
    (OUT/'WARM_FULL_FUNCTION_REVIEW.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(dict(source_sha256=source_sha,blockers=blockers,controls=controls,
                         live_stages=len(stages),test_report=value['test_report']),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
