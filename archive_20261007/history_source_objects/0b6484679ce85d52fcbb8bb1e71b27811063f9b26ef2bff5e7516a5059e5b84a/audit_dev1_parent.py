"""Zero-fit root audit of reused parent metadata; never decode X/y or load models."""
import collections
import datetime
import hashlib
import json
import pathlib

H = pathlib.Path(__file__).resolve().parent
R = H.parents[2]
M = R / 'data/parents_w07/dev1/metadata.json'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def main():
    meta = json.loads(M.read_text(encoding='utf-8-sig'))
    protocol = json.loads((R / 'data/protocol.json').read_text(encoding='utf-8-sig'))
    checks = []
    stages = []

    def check(name, condition):
        checks.append({'name': name, 'pass': bool(condition)})

    def indices(values, name):
        result = set(values)
        check(name + '/unique', len(result) == len(values))
        check(name + '/integer', all(type(v) is int and v >= 0 for v in values))
        return result

    def raw(detail, fit, query, name):
        canonical = detail['canonical_fit']
        check(name + '/nineteen_unique_graph', detail['member_count'] == 19)
        check(name + '/canonical_sizes', canonical['train_rows'] == len(fit) and canonical['eval_rows'] == len(query))
        check(name + '/fit_only', canonical['fit_labels_only'] is True)
        check(name + '/no_query_targets', canonical['query_target_fields'] is False)
        check(name + '/no_full_model', canonical['fitted_full_data_model_loaded'] is False)
        check(name + '/no_official_reward', canonical['official_score'] is None)
        check(name + '/stored_additional_members', len(detail['members']) == 13)
        for i, member in enumerate(detail['members']):
            prefix = name + '/extra_member' + str(i)
            mf = indices(member['fit_idx'], prefix + '/fit')
            tr = indices(member['inner_train_global_idx'], prefix + '/inner_train')
            stop = indices(member['inner_stop_global_idx'], prefix + '/inner_stop')
            check(prefix + '/fit_matches', mf == fit)
            check(prefix + '/internal_partition', not tr & stop and tr | stop == fit)
            check(prefix + '/query_not_selection', member['evaluation_labels_used'] is False)
            check(prefix + '/member_identity', member['identity'] == fingerprint({
                'job': member['job'], 'fit_indices': member['fit_idx'],
                'data': protocol['dataset_sha256'], 'source': meta['source_contract']['w07_recipe']['source_sha256'],
            }))

    check('top/no_full_training_weights', meta['full_training_weights_used'] is False)
    check('top/no_official_score', meta['official_score'] is None)
    check('top/eight_stages', len(meta['fit_trace']) == 8)
    for i, trace in enumerate(meta['fit_trace']):
        name = trace['stage']
        fit = indices(trace['fit_idx'], name + '/fit')
        query = indices(trace['eval_idx'], name + '/query')
        check(name + '/fit_query_disjoint', not fit & query)
        detail = trace['detail']
        check(name + '/calibrated_identity', detail['identity'] == fingerprint({
            'kind': meta['kind'], 'recipe': meta['parent_recipe_hash'],
            'data': protocol['dataset_sha256'], 'train': trace['fit_idx'],
            'query': trace['eval_idx'], 'calibration_oof_seed': protocol['parent_oof_seed'],
        }))
        calibration = indices(detail['calibration_fit_idx'], name + '/calibration_fit')
        check(name + '/calibration_fit_local', calibration == fit)
        check(name + '/no_full_calibration', detail['full_data_calibration_used'] is False)
        raw(detail['outer_fit'], fit, query, name + '/raw')
        check(name + '/canonical_identity', detail['outer_fit']['canonical_fit']['identity'] == fingerprint({
            'fit': trace['fit_idx'], 'query': trace['eval_idx'],
            'dataset': protocol['dataset_sha256'], 'recipe': meta['source_contract']['canonical_recipe_hash'],
        }))
        held = []
        for j, inner in enumerate(detail['calibration_trace']):
            inner_name = name + '/calibration' + str(j)
            inner_fit = indices(inner['fit_idx'], inner_name + '/fit')
            inner_query = indices(inner['eval_idx'], inner_name + '/query')
            check(inner_name + '/partition', not inner_fit & inner_query and inner_fit | inner_query == fit)
            check(inner_name + '/no_outer_queries', not (inner_fit | inner_query) & query)
            raw(inner['detail'], inner_fit, inner_query, inner_name + '/raw')
            check(inner_name + '/canonical_identity', inner['detail']['canonical_fit']['identity'] == fingerprint({
                'fit': inner['fit_idx'], 'query': inner['eval_idx'],
                'dataset': protocol['dataset_sha256'], 'recipe': meta['source_contract']['canonical_recipe_hash'],
            }))
            held.extend(inner['eval_idx'])
        check(name + '/calibration_oof_exact_cover', set(held) == fit and len(held) == len(fit))
        stages.append({'stage': name, 'fit_rows': len(fit), 'query_rows': len(query), 'calibration_blocks': len(detail['calibration_trace'])})

    grouped = collections.defaultdict(list)
    for trace in meta['fit_trace']:
        if '/inner' in trace['stage']:
            grouped[trace['stage'].split('/inner')[0]].append(trace)
    for group, entries in grouped.items():
        union = set(entries[0]['fit_idx']) | set(entries[0]['eval_idx'])
        held = [v for t in entries for v in t['eval_idx']]
        check(group + '/oof_exact_cover', set(held) == union and len(held) == len(union))
        for t in entries:
            check(t['stage'] + '/oof_common_partition', set(t['fit_idx']) | set(t['eval_idx']) == union)
    contract = meta['contract']
    check('bindings/dataset_bytes', sha(R / 'data/dataset.npz') == contract['dataset_sha256'])
    check('bindings/protocol_bytes', sha(R / 'data/protocol.json') == contract['protocol_sha256'])
    check('bindings/prediction_bytes', sha(R / 'data/parents_w07/dev1/predictions.npz') == meta['prediction_sha256'])
    old = R.parent / '20261001_until20'
    source_contract = meta['source_contract']
    source_hash_checks = {}
    for name, digest in source_contract['canonical_source_hashes'].items():
        path = old / 'parent_engine/canonical/canonical_source' / name
        source_hash_checks[str(path)] = sha(path)
        check('sources/canonical/' + name, source_hash_checks[str(path)] == digest)
    for name, path in {
        'canonical_wrapper_sha256': old / 'parent_engine/canonical/canonical_parent.py',
        'legacy_bundle_engine_sha256': old / 'parent_engine/canonical/legacy_parent_protocol.py',
        'baseline_interface_sha256': old / 'baseline_protocol.py',
    }.items():
        source_hash_checks[str(path)] = sha(path)
        check('sources/' + name, source_hash_checks[str(path)] == source_contract[name])
    path = old / 'parent_engine/w07/source/distribution.py'
    source_hash_checks[str(path)] = sha(path)
    check('sources/w07_extra_distribution', source_hash_checks[str(path)] == source_contract['w07_recipe']['source_sha256'])
    expected={'selection_valid':(1100,276),'outer_valid':(1376,689)}
    for name,counts in expected.items():
        found=[t for t in stages if t['stage']==name]
        check('canonical/'+name,len(found)==1 and (found[0]['fit_rows'],found[0]['query_rows'])==counts)
    fail = [c for c in checks if not c['pass']]
    report = {
        'status': 'ROOT_METADATA_BOUNDARY_VERIFIED' if not fail else 'BLOCKED',
        'time_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'auditor_sha256': sha(pathlib.Path(__file__)),
        'metadata_sha256': sha(M),
        'parent_recipe_hash': meta['parent_recipe_hash'],
        'check_count': len(checks), 'failed': fail, 'stages': stages,
        'all_checks': checks,
        'read_only_ancestor_source_hashes': source_hash_checks,
        'official_labels_decoded': False, 'actual_models_loaded': False,
        'new_fits': 0,
        'scope': 'Metadata nested fit/query, current-fit calibration and member inner selection boundaries; reconstruct canonical/member/calibrated identities and verify ancestor source plus immutable input byte hashes. Does not independently replay training or model predictions.',
        'limitations': ['Historical hyperparameter choices and all dev folds reused. Row exclusion at fitted model/calibration level is not untouched whole-pipeline LOO.', 'Source/metadata ancestry consistency does not independently regenerate old fitted weights.'],
    }
    out = H / 'DEV1_PARENT_BOUNDARY_AUDIT.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'check_count': len(checks), 'failed': fail, 'report': str(out)}, ensure_ascii=False))
    if fail:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
