"""Prepare exactly one full-FIT diagnostic packet; no model or query truth."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from source.packet_contract import validate_packet, hash_text_ids, tensor_sha, atomic_torch_save, write_new, sha

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
GPU = STUDY.parent
EXPORT = GPU.parent / 'full_export_top5_20261001'
TRAIN_SHA = '937bf381b83e99524138664308d75536d0ff7f62dd5513bb13c5e8f3ff0e42ab'
TEST_SHA = 'b6d89dc36c7cde81fcfaf75b27098210b3c3d10714eea6ec06d5e08191b1533b'
FEATURES = ['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp',
    'coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff',
    'lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg',
    'air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def npz(path, keys, digest):
    assert sha(path) == digest
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == set(keys), 'Closed physical data schema; no test labels'
        return {k: data[k].copy() for k in keys}

def main():
    assert not (HERE / 'input_packet.pt').exists()
    release_path = GPU / 'TEST_RELEASE_IDENTITY_REVIEW.json'
    release = read(release_path)
    assert release['synthetic_round2_v2_numbered_binding_confirmed'] is True
    assert release['release_identity_decision']['current_release_sample_id_family'] == 'R2S2_TEST_'
    assert release['release_identity_decision']['requires_user_confirmation_for_this_mapping'] is False
    prior_path = GPU / 'OFFICIAL_ZIP_PROVENANCE_REVIEW.json'
    assert sha(prior_path) == release['prior_provenance_review_sha256']
    prior = read(prior_path)
    for key in ['train_features','train_samples']:
        item = prior['fresh_train'][key]
        assert sha(item['path']) == item['sha256']
    for key in ['test_features(1).csv','test_samples(1).csv']:
        item = prior['fresh_test'][key]
        assert sha(item['path']) == item['sha256']
    train_path = EXPORT / 'data/official_train.npz'
    test_path = EXPORT / 'data/official_test_features.npz'
    train = npz(train_path, ('X','y','ids','names'), TRAIN_SHA)
    test = npz(test_path, ('X','ids','names'), TEST_SHA)
    x = np.asarray(train['X'], dtype=np.float64)
    y = np.asarray(train['y'], dtype=np.float64)
    q = np.asarray(test['X'], dtype=np.float64)
    fit_ids = train['ids'].astype(str).tolist()
    query_ids = test['ids'].astype(str).tolist()
    assert train['names'].tolist() == test['names'].tolist() == FEATURES
    assert x.shape == (2754,22) and y.shape == (2754,2) and q.shape == (322,22)
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(q).all() and (y > 0).all()
    assert len(set(fit_ids)) == 2754 and len(set(query_ids)) == 322 and not set(fit_ids).intersection(query_ids)
    assert all(i.startswith('R2S2_TEST_') for i in query_ids)
    assert hash_text_ids(query_ids) == '1dfcce63f72ad5274e21e0e7c22e71f8dd5dc2d94d861bac2c0b65227735d83c'
    # Refit standard FIT-only transforms on 2754 rows; test X cannot affect them.
    mean = x[:,:21].mean(0)
    raw_std = x[:,:21].std(0, ddof=0)
    skipped = np.flatnonzero(raw_std < 1e-6).tolist()
    std = np.maximum(raw_std, 1e-6)
    def transform(raw):
        result = np.empty(raw.shape, dtype=np.float64)
        result[:,:21] = np.clip((raw[:,:21]-mean)/std, -8, 8)
        result[:,skipped] = 0
        assert set(np.unique(raw[:,21])) <= {1.,2.}
        result[:,21] = raw[:,21]-1
        return result
    fit_x = torch.from_numpy(transform(x))
    query_x = torch.from_numpy(transform(q))
    fit_y = torch.from_numpy(y)
    packet = {'schema':'model_dream_fit_packet_v1','scope':'official_full_train_test',
        'fit_x22':fit_x,'fit_y_physical':fit_y,'query_x22':query_x,'fit_ids':fit_ids,
        'query_ids':query_ids,'feature_names':FEATURES[:21],'target_names':['tap_iron','tap_time_len'],
        'transforms':{'feature_mean':mean.tolist(),'feature_std':std.tolist(),'skipped_indices':skipped,
            'numeric_clip':8,'spout_encoding':'spout_no minus 1','FIT_only':True},
        'provenance':{'parent_packet_sha256':TRAIN_SHA,'official_provenance_review_sha256':sha(prior_path),
            'FIT_ids_sha256':hash_text_ids(fit_ids),
            'FIT_x21_fp32_sha256':hashlib.sha256(np.ascontiguousarray(fit_x[:,:21].numpy(), dtype=np.float32).tobytes()).hexdigest(),
            'FIT_y_physical_sha256':tensor_sha(fit_y),'legacy_state_discarded':True},
        'query_truth_physically_absent':True}
    validate_packet(packet)
    digest = atomic_torch_save(HERE / 'input_packet.pt', packet)
    write_new(HERE / 'DATA_MANIFEST.json', {'schema':'diagnostic_time_mini_fullfit_data_v1',
        'packet_sha256':digest,'scope':packet['scope'],'FIT_rows':2754,'test_rows':322,
        'official_train_npz':{'path':str(train_path),'sha256':TRAIN_SHA},
        'label_free_test_npz':{'path':str(test_path),'sha256':TEST_SHA},
        'test_release':'synthetic_round2_v2_numbered_1','release_identity_review':{'path':str(release_path),'sha256':sha(release_path)},
        'official_provenance_review':{'path':str(prior_path),'sha256':sha(prior_path)},
        'ordered_FIT_ids_sha256':hash_text_ids(fit_ids),'ordered_test_ids_sha256':hash_text_ids(query_ids),
        'FIT_projection_provenance':packet['provenance'],
        'normalization':'2754 FIT mean/population std, std floor1e-6, skip nearconstant <1e-6, clip8; no test feature statistics',
        'test_targets_physically_absent':True,'test_truth_read':False,
        'models_constructed':0,'AdamW_updates':0,'backward_calls':0,'GPU_context_created':False})

if __name__ == '__main__':
    main()
