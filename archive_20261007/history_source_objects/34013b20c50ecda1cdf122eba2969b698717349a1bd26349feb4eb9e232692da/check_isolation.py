"""Explicitly called CPU packet-isolation checks for the two cold SAM methods.

Importing this file performs no model construction, inference or update. The
caller owns packet loading, source-path setup, deterministic CPU configuration,
authorization and total engineering-step accounting. A successful invocation performs
eight AdamW engineering updates and sixteen FIT forward/backward passes: each
method has an original-query and changed-query trajectory of two updates each.
It never loads files, reads query truth, writes receipts or launches research.

The query-change packet is an in-memory counterfactual retaining the original
input digest. It tests causal training isolation, not a newly hash-verified
data artifact. No query targets are supplied; zero-valued dummy target fields
appear only in malformed schema-rejection packets.
"""
from __future__ import annotations

import copy


METHODS = ('rho0_doublepass', 'sam_rho005')
UPDATES_PER_TRAJECTORY = 2
SEEDS_BY_SCOPE = {'repeat_f0_inner': 263003, 'repeat_f1_inner': 263004,
                  'repeat_f2_inner': 263005}


def check_isolation(packet, factory, source_hashes):
    """Return aggregate checks; raise on a violation without writing any file.

    factory(packet, method, seed=..., device='cpu', source_hashes=...) must
    return an engine with update(), state(), predict(), and predict_z(x22).
    All legitimate update calls are counted below. The strict factory must
    reject malformed packets with ValueError before any training update.
    """
    import numpy as np
    import torch
    from source_engine import tree_hash

    if not isinstance(packet, dict) or packet.get('scope') not in SEEDS_BY_SCOPE:
        raise ValueError('Only a verified repeat-fold packet is supported')
    if not isinstance(source_hashes, dict) or not source_hashes:
        raise ValueError('Concrete source hashes are required')
    if packet.get('query_truth_physically_absent') is not True:
        raise ValueError('Query truth must be physically absent')
    if '_input_sha256' not in packet:
        raise ValueError('Caller must inject the verified original packet digest')
    original_packet_hash = tree_hash(packet)
    original_source_hashes = copy.deepcopy(source_hashes)
    seed = SEEDS_BY_SCOPE[packet['scope']]
    counts = {'optimizer_updates': 0, 'FIT_forward_backward_passes': 0}

    def construct(candidate, method):
        return factory(candidate, method, seed=seed, device='cpu',
                       source_hashes=copy.deepcopy(original_source_hashes))

    def reject_unchanged(candidate, method, reason):
        before = tree_hash(candidate)
        try:
            construct(candidate, method)
        except ValueError:
            if tree_hash(candidate) != before:
                raise AssertionError('Rejected packet metadata was rewritten: ' + reason)
            return True
        raise AssertionError('Malformed worker packet was accepted: ' + reason)

    def checked_state(engine, expected, method):
        state = engine.state()
        if type(state.get('steps')) is not int or state['steps'] != expected:
            raise AssertionError('Engine update accounting differs from calls')
        if state.get('cumulative_gradient_passes') != 2 * expected:
            raise AssertionError('Engine gradient-pass accounting differs from calls')
        if state.get('sam_protocol', {}).get('method') != method:
            raise AssertionError('Engine method differs from the requested method')
        if state.get('source_hashes') != original_source_hashes:
            raise AssertionError('Engine changed its concrete source binding')
        if state.get('device_type') != 'cpu' or state.get('torch_cuda_rng') is not None:
            raise AssertionError('Isolation check must use CPU engines only')
        return state

    def train_two(engine, method):
        for expected in range(1, UPDATES_PER_TRAJECTORY + 1):
            # Count the explicit attempted call before execution so this local
            # instrumentation does not hide a partially failed engineering call.
            counts['optimizer_updates'] += 1
            counts['FIT_forward_backward_passes'] += 2
            row = engine.update()
            if not isinstance(row, dict) or row.get('step') != expected \
                    or row.get('optimizer_updates_this_step') != 1 \
                    or row.get('FIT_forward_backward_passes_this_step') != 2:
                raise AssertionError('An update did not report one step and two passes')
            checked_state(engine, expected, method)
        return checked_state(engine, UPDATES_PER_TRAJECTORY, method)

    def inference_checks(engine, local_packet, method):
        state_before = tree_hash(checked_state(engine, UPDATES_PER_TRAJECTORY, method))
        qx = local_packet['query_x22'][:min(7, len(local_packet['query_ids']))]
        if len(qx) < 1:
            raise AssertionError('At least one legal query feature row is required')
        grouped = engine.predict_z(qx)
        singleton = torch.cat([engine.predict_z(qx[i:i+1]) for i in range(len(qx))])
        permuted = engine.predict_z(qx.flip(0)).flip(0)
        predictions = (grouped, singleton, permuted)
        if any(not torch.is_tensor(value) or value.dtype != torch.float64
               or value.device.type != 'cpu' or tuple(value.shape) != (len(qx), 2)
               or not bool(torch.isfinite(value).all()) for value in predictions):
            raise AssertionError('Query inference must return finite CPU FP64 pairs')
        if not torch.allclose(grouped, singleton, atol=1e-9, rtol=1e-9) \
                or not torch.allclose(grouped, permuted, atol=1e-9, rtol=1e-9):
            raise AssertionError('Singleton grouping or row permutation changed inference')
        physical = engine.predict()
        if not isinstance(physical, np.ndarray) or physical.dtype != np.float64 \
                or physical.shape != (len(local_packet['query_ids']), 2) \
                or not np.isfinite(physical).all() or not (physical > 0).all():
            raise AssertionError('Physical decoder must return positive finite FP64 pairs')
        state_after = tree_hash(checked_state(engine, UPDATES_PER_TRAJECTORY, method))
        if state_after != state_before:
            raise AssertionError('Inference changed complete model/optimizer/RNG/mode state')
        return dict(query_feature_rows_compared=len(qx),
                    query_singleton_max_abs_error=float((grouped-singleton).abs().max()),
                    query_permutation_max_abs_error=float((grouped-permuted).abs().max()),
                    normalized_prediction_atol=1e-9, normalized_prediction_rtol=1e-9,
                    complete_state_exact_after_inference=True,
                    physical_decoder_positive_finite=True,
                    physical_decoder_rows=len(local_packet['query_ids']))

    records = {}
    for method in METHODS:
        schema_rejected = {}
        for prohibited_name in ('query_y', 'query_y_z', 'query_y_physical'):
            malformed = copy.deepcopy(packet)
            malformed[prohibited_name] = torch.zeros((len(packet['query_ids']), 2),
                                                     dtype=torch.float64)
            schema_rejected[prohibited_name] = reject_unchanged(
                malformed, method, 'extra dummy query target field ' + prohibited_name)

        malformed = copy.deepcopy(packet)
        malformed['fit_ids'] = list(reversed(malformed['fit_ids']))
        ids_rejected = reject_unchanged(malformed, method, 'FIT ID order with original metadata')
        malformed = copy.deepcopy(packet)
        malformed['fit_ids'] = list(reversed(malformed['fit_ids']))
        for key in ('fit_x22', 'fit_y_z', 'fit_y_physical'):
            malformed[key] = malformed[key].flip(0)
        aligned_rejected = reject_unchanged(
            malformed, method, 'aligned FIT row reorder with original metadata')

        # Run sequentially with the same constructor seed. The second cold
        # constructor restores the same global CPU RNG initialization before
        # its own updates; comparing states while two engines interleave would
        # instead compare a shared global Torch RNG at different moments.
        baseline_packet = copy.deepcopy(packet)
        baseline = construct(baseline_packet, method)
        initial_baseline = checked_state(baseline, 0, method)
        initial_baseline_hash = tree_hash(initial_baseline)
        final_baseline = train_two(baseline, method)
        final_baseline_hash = tree_hash(final_baseline)
        inference = inference_checks(baseline, baseline_packet, method)

        changed_packet = copy.deepcopy(packet)
        qx = changed_packet['query_x22'].clone()
        qx[:, :21] = -qx[:, :21]
        if torch.equal(qx[:, :21], packet['query_x22'][:, :21]):
            # All numeric query features were zero; choose one small valid
            # clipped numeric value. The categorical column remains unchanged.
            qx[0, 0] = .125
        changed_packet['query_x22'] = qx
        if torch.equal(qx, packet['query_x22']) \
                or not torch.equal(qx[:, 21], packet['query_x22'][:, 21]):
            raise AssertionError('Counterfactual must change numeric features only')
        for key in packet:
            if key != 'query_x22' and tree_hash(changed_packet[key]) != tree_hash(packet[key]):
                raise AssertionError('Counterfactual changed a FIT/identity/metadata field')
        changed_packet_hash = tree_hash(changed_packet)
        changed = construct(changed_packet, method)
        initial_changed = checked_state(changed, 0, method)
        if tree_hash(initial_changed) != initial_baseline_hash:
            raise AssertionError('Query features changed complete cold initialization')
        final_changed = train_two(changed, method)
        if tree_hash(final_changed) != final_baseline_hash:
            raise AssertionError('Query features changed complete paired training state')
        if tree_hash(baseline_packet) != original_packet_hash:
            raise AssertionError('Engine mutated its legitimate packet')
        if tree_hash(changed_packet) != changed_packet_hash:
            raise AssertionError('Engine mutated its in-memory counterfactual packet')
        records[method] = dict(
            extra_dummy_query_target_schema_rejected=schema_rejected,
            rejected_packet_metadata_exact=True,
            FIT_ID_reorder_rejected_without_rebinding_metadata=ids_rejected,
            aligned_FIT_row_reorder_rejected_without_rebinding_metadata=aligned_rejected,
            same_seed=seed, updates_per_trajectory=UPDATES_PER_TRAJECTORY,
            initial_complete_state_sha256=initial_baseline_hash,
            final_complete_state_sha256=final_baseline_hash,
            initial_complete_state_exact_under_query_change=True,
            final_complete_state_exact_under_query_change=True,
            counterfactual_retains_original_input_digest=True,
            counterfactual_is_new_hash_verified_packet=False,
            inference=inference, optimizer_updates=2*UPDATES_PER_TRAJECTORY,
            FIT_forward_backward_passes=4*UPDATES_PER_TRAJECTORY)

    if tree_hash(packet) != original_packet_hash or source_hashes != original_source_hashes:
        raise AssertionError('Isolation checker changed caller packet or source hashes')
    if counts != {'optimizer_updates': 8, 'FIT_forward_backward_passes': 16}:
        raise AssertionError('Unexpected engineering update/pass total')
    return dict(schema='cold_sam_isolation_engineering_v1', scope=packet['scope'],
                methods=records, optimizer_updates=counts['optimizer_updates'],
                FIT_forward_backward_passes=counts['FIT_forward_backward_passes'],
                research_updates=0, GPU_used=False, query_truth_read=False,
                row_level_prediction_values_returned=False, writes_files=False,
                caller_packet_exact_after_checks=True, source_binding_exact=True,
                interpretation='CPU engineering isolation only; no score or research result')
