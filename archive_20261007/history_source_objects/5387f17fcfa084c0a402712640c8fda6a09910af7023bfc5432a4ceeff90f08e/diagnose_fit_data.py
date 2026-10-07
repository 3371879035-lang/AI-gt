"""Bounded read-only data-quality diagnostics: 1468 authorized FIT labels only.

Does not train, infer hidden labels, load query labels, or alter source data.
Writes aggregate evidence only, no row IDs or original row values.
"""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import hashlib
import json
from datetime import datetime, timezone
from collections import Counter
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist

OUT = Path(__file__).resolve().parent
PROBE = OUT.parent / 'gpu_concept_probe'
TRAIN = Path(r'D:\AI+钢铁\复赛_train')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def summary(v):
    v = np.asarray(v, dtype=float)
    finite = v[np.isfinite(v)]
    if not len(finite):
        return {'count': len(v), 'finite_count': 0}
    q = np.quantile(finite, [0, .01, .05, .25, .5, .75, .95, .99, 1])
    result = dict(zip(['min', 'p01', 'p05', 'p25', 'median', 'p75', 'p95', 'p99', 'max'], map(float, q)))
    result.update(count=int(len(v)), finite_count=int(len(finite)), mean=float(finite.mean()), std_population=float(finite.std()))
    return result

def data_checks(frame, fields):
    a = frame[fields].to_numpy(dtype=float)
    return {
        'rows': len(frame),
        'columns': len(fields),
        'missing_by_field': {name: int(frame[name].isna().sum()) for name in fields},
        'nonfinite_by_field': {name: int((~np.isfinite(a[:, i])).sum()) for i, name in enumerate(fields)},
        'constant_fields': [fields[i] for i in range(len(fields)) if len(np.unique(a[:, i])) <= 1],
        'duplicate_feature_rows_including_first': int(frame[fields].duplicated(keep=False).sum()),
        'duplicate_feature_rows_beyond_first': int(frame[fields].duplicated().sum()),
    }

def neighbor_diagnostics(x, y, category):
    std = x.std(0)
    z = (x - x.mean(0)) / np.where(std > 0, std, 1.)
    dist = cdist(z, z, 'euclidean')
    same = category[:, None] == category[None, :]
    dist[~same] = np.inf
    np.fill_diagonal(dist, np.inf)
    nearest = np.argsort(dist, axis=1)[:, :5]
    nearest_d = np.take_along_axis(dist, nearest, axis=1)
    absdiff = np.abs(y[:, None, :] - y[nearest])
    rng = np.random.default_rng(1004)
    random_peer = np.empty(len(y), dtype=int)
    for cat in np.unique(category):
        idx = np.flatnonzero(category == cat)
        perm = rng.permutation(idx)
        random_peer[perm] = np.roll(perm, 1)
    random_diff = np.abs(y - y[random_peer])
    result = {
        'method': 'Euclidean distance on 21 numeric fields standardized using this FIT only; nearest peers constrained to same spout; diagonal excluded; no label used to choose distance or neighbors.',
        'units': {'tap_iron': 't', 'tap_time_len': 'min'},
        'nearest_distance': summary(nearest_d[:, 0]),
        'fifth_neighbor_distance': summary(nearest_d[:, 4]),
        'mutual_nearest_pairs': int(sum(nearest[nearest[i, 0], 0] == i for i in range(len(x))) // 2),
        'exact_zero_distance_directed_pairs': int((nearest_d[:, 0] == 0).sum()),
        'comparisons': {},
        'distance_quartiles': []
    }
    for j, target in enumerate(('tap_iron', 'tap_time_len')):
        result['comparisons'][target] = {
            'nearest_abs_target_difference': summary(absdiff[:, 0, j]),
            'five_neighbors_abs_target_difference': summary(absdiff[:, :, j].reshape(-1)),
            'random_same_spout_abs_target_difference': summary(random_diff[:, j]),
            'nearest_mean_over_random_mean': float(absdiff[:, 0, j].mean() / random_diff[:, j].mean()),
            'nearest_mean_over_FIT_target_mean': float(absdiff[:, 0, j].mean() / y[:, j].mean()),
        }
    bounds = np.quantile(nearest_d[:, 0], [0, .25, .5, .75, 1])
    for k in range(4):
        mask = (nearest_d[:, 0] >= bounds[k]) & ((nearest_d[:, 0] < bounds[k + 1]) if k < 3 else (nearest_d[:, 0] <= bounds[k + 1]))
        result['distance_quartiles'].append({
            'quartile': k + 1, 'rows': int(mask.sum()),
            'distance_lower': float(bounds[k]), 'distance_upper': float(bounds[k + 1]),
            'mean_abs_difference_iron_t': float(absdiff[mask, 0, 0].mean()),
            'mean_abs_difference_time_min': float(absdiff[mask, 0, 1].mean()),
        })
    result['interpretation'] = 'Nonzero neighbor target differences combine deterministic response slope, unmeasured or compressed information, metric inadequacy and possible stochastic noise. High-dimensional unequal inputs are not replicate measurements. This is neither a noise-floor estimate nor a criterion for deleting rows.'
    return result

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    contract = json.loads((PROBE / 'CONTRACT.json').read_text(encoding='utf-8'))
    prep = json.loads((PROBE / 'ACTUAL_FIT_PREPARATION.json').read_text(encoding='utf-8'))
    fit_path = PROBE / 'private_packets' / 'FIT.pt'
    assert sha(fit_path) == contract['packet_sha256']['FIT.pt'] == prep['artifacts']['FIT.pt']['sha256']
    packet = torch.load(fit_path, weights_only=True, map_location='cpu')
    assert set(packet) == {'schema', 'scope', 'ids', 'concepts', 'category', 'targets', 'statistics'}
    assert packet['scope'] == contract['scope'] == 'repeat_f0_inner'
    ids = [str(x) for x in packet['ids']]
    y = packet['targets'].detach().numpy().astype(float)
    category = packet['category'].detach().numpy().astype(int)
    assert len(ids) == len(y) == len(category) == prep['FIT_rows'] == 1468
    assert y.shape == (1468, 2) and len(ids) == len(set(ids))
    assert set(category.tolist()) <= {0, 1}
    dictionary_path = TRAIN / 'dictionary.json'
    manifest_path = TRAIN / 'manifest.json'
    guide_path = TRAIN / 'ROUND2_MIGRATION_GUIDE.txt'
    dictionary = json.loads(dictionary_path.read_text(encoding='utf-8'))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    features_path = Path(prep['official_features'])
    assert sha(features_path) == prep['official_features_sha256'] == manifest['files']['train/train_features.csv']['sha256']
    assert sha(dictionary_path) == manifest['files']['dictionary.json']['sha256']
    assert sha(guide_path) == manifest['files']['ROUND2_MIGRATION_GUIDE.txt']['sha256']
    declared = {r['field']: r for r in dictionary['fields']}
    fields = prep['source_feature_order'][:-1]
    full = pd.read_csv(features_path, dtype={'sample_id': str})
    expected_cols = ['sample_id'] + fields
    columns_correct_set = set(full.columns) == set(expected_cols)
    assert columns_correct_set and len(full.columns) == len(expected_cols)
    assert full['sample_id'].is_unique and not full['sample_id'].isna().any()
    missing_keys = sorted(set(ids) - set(full['sample_id']))
    assert not missing_keys
    fit = full.set_index('sample_id').loc[ids].copy()
    x = fit[fields].to_numpy(dtype=float)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    stats = packet['statistics']
    target_units = stats['units'].detach().numpy() if hasattr(stats['units'], 'detach') else np.asarray(stats['units'])
    assert np.array_equal(target_units, y.mean(0)) or np.allclose(target_units, y.mean(0), rtol=0, atol=1e-12)
    provenance = {
        'schema': 'FIT_only_data_quality_v1',
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': sha(__file__),
        'contract_sha256': sha(PROBE / 'CONTRACT.json'),
        'actual_preparation_sha256': sha(PROBE / 'ACTUAL_FIT_PREPARATION.json'),
        'FIT_packet_sha256': sha(fit_path),
        'official_features_sha256': sha(features_path),
        'dictionary_sha256': sha(dictionary_path),
        'manifest_sha256': sha(manifest_path),
        'guide_sha256': sha(guide_path),
        'paths': {'FIT_packet': str(fit_path), 'features': str(features_path), 'dictionary': str(dictionary_path), 'manifest': str(manifest_path), 'guide': str(guide_path)},
        'label_scope': 'Only 1468 FIT labels in the hash-bound FIT.pt. No train_samples, original689 labels, inner/query labels, outer labels or test labels opened.',
        'feature_scope': '2754 official training rows for features-only schema/key/finite/duplicate checks; quantitative labeled/neighbor diagnostics restricted to ordered 1468 FIT.',
        'source_data_modified': False, 'models_trained': 0, 'rows_deleted': 0,
        'raw_rows_ids_or_labels_in_public_report': False,
        'restriction': 'This bounded review cannot independently rejoin FIT target values to the original full label CSV without reading another source; it verifies current packet SHA, scope, count and target normalization, not fresh original-label provenance.'
    }
    join = {
        'feature_rows': len(full), 'expected_official_rows': dictionary['counts']['train'],
        'feature_id_unique': bool(full['sample_id'].is_unique),
        'feature_id_missing': int(full['sample_id'].isna().sum()),
        'feature_id_blank_or_padded': int((full['sample_id'].str.strip().eq('') | full['sample_id'].ne(full['sample_id'].str.strip())).sum()),
        'feature_id_prefix_invalid': int((~full['sample_id'].str.startswith('R2S2_TRAIN_')).sum()),
        'FIT_id_unique': len(ids) == len(set(ids)), 'FIT_ids_missing_in_official_features': len(missing_keys),
        'join_cardinality': '1468-to-1468 one-to-one by sample_id, reindexed to FIT packet order; no row-position join.',
        'feature_column_set_exact': columns_correct_set,
        'native_csv_order_same_as_model_order': list(full.columns) == expected_cols,
        'column_order_interpretation': 'Native CSV order may differ legitimately; the diagnostic and production preparation explicitly select named fields in contract order.',
        'FIT_labels_included_as_features': bool(set(fields) & set(prep['target_order'])),
        'anonymous_id_used_as_feature': 'sample_id' in fields,
        'category_values': sorted(int(a) for a in np.unique(category)),
        'canonical_category_mapping': 'FIT packet category0/1 represents declared spout1/2; original sample CSV not reopened in this diagnostic.',
        'target_means_match_FIT_statistics': bool(np.allclose(target_units, y.mean(0), rtol=0, atol=1e-12)),
    }
    unique_x, inv, counts = np.unique(np.column_stack([x, category]), axis=0, return_inverse=True, return_counts=True)
    repeated = np.flatnonzero(counts > 1)
    conflicting = []
    for g in repeated:
        members = y[inv == g]
        if np.any(np.ptp(members, axis=0) > 0):
            conflicting.append(int(g))
    duplicates = {
        'definition': 'Exact numeric equality on all21 original numeric fields and spout category, excluding sample_id.',
        'unique_input_vectors': len(unique_x), 'duplicate_input_groups': len(repeated),
        'rows_in_duplicate_input_groups': int(counts[repeated].sum()),
        'duplicate_input_groups_with_unequal_targets': len(conflicting),
        'evidence_limit': 'No exact repeats means observation-noise variance or irreducible noise floor cannot be estimated from repeated identical inputs here. Unequal labels on exactly identical inputs would still require provenance review rather than automatic deletion.'
    }
    target_stats = {}
    for j, target in enumerate(prep['target_order']):
        v = y[:, j]
        q1, med, q3 = np.quantile(v, [.25, .5, .75]); iqr = q3 - q1
        mad = np.median(np.abs(v - med))
        target_stats[target] = {
            'official_unit': declared[target]['unit'], 'distribution': summary(v),
            'nonfinite_count': int((~np.isfinite(v)).sum()), 'nonpositive_count': int((v <= 0).sum()),
            'Tukey_1p5_IQR_flag_count': int(((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).sum()),
            'robust_abs_z_gt5_count': int((np.abs(v - med) > 5 * 1.4826 * mad).sum()) if mad > 0 else None,
            'flag_interpretation': 'Descriptive tails only, no official invalidity cutoff and no rows removed.'
        }
    feature_stats = {}
    for j, name in enumerate(fields):
        v = x[:, j]
        q1, med, q3 = np.quantile(v, [.25, .5, .75]); iqr = q3 - q1
        feature_stats[name] = {
            'official_unit': declared[name]['unit'], 'distribution': summary(v),
            'negative_count': int((v < 0).sum()), 'zero_count': int((v == 0).sum()),
            'Tukey_1p5_IQR_flag_count': int(((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).sum()),
            'official_numeric_bounds': None,
        }
    corr = np.corrcoef(x, rowvar=False)
    highly_correlated = [{'a': fields[i], 'b': fields[j], 'pearson_r': float(corr[i, j])} for i in range(len(fields)) for j in range(i + 1, len(fields)) if abs(corr[i, j]) >= .98]
    groups = {}
    for c in sorted(np.unique(category)):
        mask = category == c
        groups['spout_' + str(int(c) + 1)] = {
            'rows': int(mask.sum()), 'fraction': float(mask.mean()),
            'targets': {t: summary(y[mask, j]) for j, t in enumerate(prep['target_order'])}
        }
    near = neighbor_diagnostics(x, y, category)
    report = {
        'provenance': provenance,
        'summary': {
            'hard_error_found': False,
            'interpretation': 'No confirmed key/schema/missing/nonfinite/exact-duplicate-label conflict found in this bounded FIT packet and authorized feature checks. This does not prove labels noiseless or every historical pipeline clean.',
            'cleaning_decision': 'Do not delete, winsorize, smooth, impute or relabel samples from these diagnostics. There is no measured hard defect to repair in this scope. Retain schema/hash/key guards; investigate model/representation and validation mismatch separately.',
            'irreducible_noise_floor_established': False,
            'noise_magnitude_estimated': False,
            'new_model_or_score_gain_claimed': False,
        },
        'dictionary': {
            'dataset_version': dictionary['dataset_version'], 'data_mode': dictionary['data_mode'],
            'target_units': {t: declared[t]['unit'] for t in prep['target_order']},
            'units_not_verified_by_organizer': [k for k in fields if '未核定' in declared[k]['unit']],
            'numeric_bounds_supplied': False,
            'no_time_index': True,
            'notes': dictionary['notes'],
            'range_policy': 'Do not infer hard invalid ranges or physical conservation identities from names or empirical min/max. The dictionary specifies synthetic scales, with five feature units unverified.'
        },
        'join_and_schema': join,
        'full_training_features_only': data_checks(full, fields),
        'FIT_features': data_checks(fit, fields),
        'FIT_exact_duplicate_labels': duplicates,
        'FIT_target_distributions': target_stats,
        'FIT_feature_distributions': feature_stats,
        'FIT_same_spout_groups': groups,
        'FIT_abs_feature_correlations_ge_0p98': highly_correlated,
        'FIT_near_neighbor_diagnostic': near,
        'not_done': [
            'No unseen labels or official-score reverse inference.',
            'No raw physical outlier thresholds invented.',
            'No residual-based sample deletion and no model training.',
            'No test-feature distribution or query-label analysis.',
            'No claim that a near-neighbor jump identifies erroneous labels or Bayes-optimal score.',
            'No original full label CSV opened; cross-file original label/category verification remains outside this bounded audit.'
        ]
    }
    mandatory_zero = [join['feature_id_missing'], join['feature_id_blank_or_padded'], join['feature_id_prefix_invalid'], join['FIT_ids_missing_in_official_features']]
    mandatory_zero += list(report['full_training_features_only']['nonfinite_by_field'].values())
    mandatory_zero += list(report['FIT_features']['nonfinite_by_field'].values())
    assert not any(mandatory_zero) and not join['FIT_labels_included_as_features'] and not join['anonymous_id_used_as_feature']
    assert not conflicting and len(full) == dictionary['counts']['train']
    (OUT / 'REPORT.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    nearest = near['comparisons']
    txt = [
        '1468 FIT 数据质量与噪声诊断（有界、无训练、未清洗）',
        '',
        '结论：本次没有找到可确认的错键、缺失、非有限值、特征完全重复而标签不同等硬错误，尚没有依据通过删样本或改标签来提高成绩。不能据此声称没有噪声，也不能证明父模型已到噪声上限。',
        '',
        '边界：只读合同绑定 FIT.pt 的1468行标签；仅官方2754行训练特征可整体检查。没有打开完整train_samples标签CSV、原689标签、inner/outer/query标签或测试标签。没有训练、删行、填充、截尾或修改原始文件；报告不包含原始ID或逐行数据。',
        '',
        f'键与联接：官方特征{len(full)}行；ID唯一、无空键、FIT1468键全部匹配，按sample_id一对一联接并按FIT顺序取特征。模型特征包含21numeric+spout，不包含两个目标或匿名ID。CSV原列序与模型列序相同={join["native_csv_order_same_as_model_order"]}，显式列名选择已处理合法顺序差异。',
        '版本与单位：官方manifest哈希与当前train_features(1).csv、dictionary.json、迁移说明一致；数据为synthetic_round2_v2。tap_iron为吨，tap_time_len为分钟，不是秒。五个特征单位未核定；官方未规定数值上下限，不能按经验物理范围认定错误。',
        f'完全相同输入：FIT的21numeric+spout有{len(unique_x)}个唯一向量，重复组{len(repeated)}、重复输入异标签组{len(conflicting)}。没有重复同条件测量，不能直接估计观测噪声或不可约误差。',
        '铁口分组：' + '；'.join(f'{g}={v["rows"]}行({v["fraction"]:.1%})' for g, v in groups.items()),
        '',
        '近邻诊断只用FIT标准化后的21numeric，同spout、去掉自身，不使用标签挑距离：',
        f'第一近邻距离中位数={near["nearest_distance"]["median"]:.6f}，最小={near["nearest_distance"]["min"]:.6f}，mutual pairs={near["mutual_nearest_pairs"]}。它们不是同输入重复样本。',
        f'铁量：第一近邻平均绝对目标差={nearest["tap_iron"]["nearest_abs_target_difference"]["mean"]:.6f}吨；随机同铁口对照={nearest["tap_iron"]["random_same_spout_abs_target_difference"]["mean"]:.6f}吨。',
        f'时长：第一近邻平均绝对目标差={nearest["tap_time_len"]["nearest_abs_target_difference"]["mean"]:.6f}分钟；随机同铁口对照={nearest["tap_time_len"]["random_same_spout_abs_target_difference"]["mean"]:.6f}分钟。',
        '近邻的目标差可同时来自真实函数变化、距离尺度不适配、遗漏变量与随机噪声；不能区分这些成因，更不能据此标记某行标签错误。',
        '',
        '清洗决定：保留原数据；不按极值或大残差删点。继续保留版本、列名、主键和角色守卫。若要归因噪声，需要独立同条件重复观测、已知生成噪声说明或额外可识别假设，目前没有这些证据。',
        '复核限制：此处核当前FIT包与冻结哈希/目标均值；没有为独立重验1468标签联接而打开原始全标签文件。此限制已在REPORT.json明确。',
    ]
    (OUT / 'REPORT.txt').write_text('\n'.join(txt) + '\n', encoding='utf-8')
    print(json.dumps({'out': str(OUT), 'rows': len(y), 'spout_counts': {k: v['rows'] for k, v in groups.items()}, 'exact_duplicate_groups': len(repeated), 'conflicting_duplicate_groups': len(conflicting), 'hard_error_found': False, 'nearest': {t: {k: nearest[t][k] for k in ['nearest_mean_over_random_mean', 'nearest_mean_over_FIT_target_mean']} for t in nearest}, 'report_sha256': sha(OUT / 'REPORT.json')}, ensure_ascii=False))

if __name__ == '__main__':
    main()
