"""Prepare raw-feature role-separated packets; no model fitting or query truths.

This preparation alone does not admit or start a new scientific experiment.
Only the pre-verified 1468 FIT labels are read. Query input is features only.
"""
from pathlib import Path
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '2'
import hashlib
import json
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)
HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
WORKSPACE = STUDY.parents[1]
SOURCE = WORKSPACE / 'research/gpu_breakthrough_20261003/input_packets/repeat_f0_inner.pt'
FEATURES = WORKSPACE / '复赛_train/train_features(1).csv'
PROBE = STUDY / 'gpu_concept_probe'
OUT = HERE.parent / 'private_raw_packets'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert sha(SOURCE) == 'a812d4f54ea255c2b4ee0277df2dfcbe9c14782ffe7179e265482a98075d1f1b'
    assert sha(FEATURES) == '9d8e243379b2be13da9884750d26c0825da9bb57df4aa1e57f3537d0ec9284c6'
    p = torch.load(SOURCE, map_location='cpu', weights_only=False)
    assert p['schema'] == 'cloud_episode_GPU_risk_v1' and p['scope'] == 'repeat_f0_inner'
    assert p['query_truth_physically_absent'] is True
    assert 'query_y' not in p and 'query_targets' not in p
    fids = list(map(str, p['fit_ids'])); qids = list(map(str, p['query_ids']))
    assert len(fids) == len(set(fids)) == 1468
    assert len(qids) == len(set(qids)) == 368 and not set(fids) & set(qids)
    f0 = torch.load(PROBE / 'private_packets/FIT.pt', map_location='cpu', weights_only=False)
    q0 = torch.load(PROBE / 'private_packets/QUERY_FEATURES.pt', map_location='cpu', weights_only=False)
    assert fids == f0['ids'] and qids == q0['ids']
    assert torch.equal(p['physical_y'].double(), f0['targets'].double())
    names = p['meta']['feature_names']
    assert len(names) == 21 and p['meta']['target_names'] == ['tap_iron', 'tap_time_len']
    table = pd.read_csv(FEATURES).set_index('sample_id')
    assert table.index.is_unique
    def raw(ids, cat):
        assert cat.shape == (len(ids),) and bool(((cat == 0) | (cat == 1)).all())
        z = np.column_stack([table.loc[ids, names].to_numpy(np.float64), cat.numpy()])
        assert z.shape == (len(ids), 22) and np.isfinite(z).all()
        return torch.from_numpy(z)
    fx = raw(fids, p['cat']); qx = raw(qids, p['query_cat'])
    mean = np.asarray(p['meta']['feature_mean'], dtype=np.float64)
    std = np.asarray(p['meta']['feature_std'], dtype=np.float64)
    skip = p['meta']['skipped_auxiliary_nearconstant_indices']
    # Verify raw reconstruction against the historical normalized packet,
    # but preserve raw values rather than attempting to invert clipping.
    for r, old in ((fx, p['x']), (qx, p['query_x'])):
        normalized = np.clip((r.numpy()[:, :21] - mean) / std, -8., 8.)
        normalized[:, skip] = 0.
        assert np.array_equal(normalized.astype(np.float32), old.numpy())
    transforms = dict(feature_mean=torch.from_numpy(mean), feature_std=torch.from_numpy(std),
                      skipped_indices=skip, numeric_clip=8., FIT_only=True,
                      spout_encoding='0/1 from lawful capsule, official spout_no minus 1')
    fit = dict(schema='raw22_FIT_v1', scope=p['scope'], ids=fids, raw22=fx,
               category=p['cat'].clone(), targets=p['physical_y'].double().clone(),
               fit_units=p['fit_mean_y'].double().clone(), transforms=transforms,
               target_log_mean=p['target_mean'].clone(), target_log_std=p['target_std'].clone(),
               feature_names=names + ['spout_no'], target_names=p['meta']['target_names'])
    query = dict(schema='raw22_query_features_v1', scope=p['scope'], ids=qids,
                 raw22=qx, category=p['query_cat'].clone(), feature_names=names + ['spout_no'])
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'FIT.pt').exists() and not (OUT / 'QUERY_FEATURES.pt').exists(), 'No overwrite'
    torch.save(fit, OUT / 'FIT.pt'); torch.save(query, OUT / 'QUERY_FEATURES.pt')
    receipt = dict(status='RAW_INPUT_PREPARED_NO_TRAINING', FIT_rows=1468, query_rows=368,
                   source_packet=str(SOURCE), source_sha256=sha(SOURCE),
                   feature_file=str(FEATURES), feature_sha256=sha(FEATURES),
                   exact_probe_role_and_FIT_targets=True, old_scaled_features_exact=True,
                   query_truth_read=False, labels_from_full_table_read=False,
                   artifacts={x.name:sha(x) for x in OUT.glob('*.pt')},
                   source_file_sha256=sha(__file__))
    (OUT / 'RECEIPT.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
