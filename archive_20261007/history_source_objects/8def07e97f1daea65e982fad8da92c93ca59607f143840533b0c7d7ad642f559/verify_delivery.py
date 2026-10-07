"""Independent read-only package checks; preserve evidence and safe Downloads copies."""
from pathlib import Path
import csv
import datetime
import hashlib
import io
import json
import shutil
import zipfile
import numpy as np

N = Path(__file__).resolve().parents[1]
ROOT = N.parents[1]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def main():
    frozen = read(N/'FINALISTS.json')
    assert sha(N/'FINALISTS.json') == 'aa01962303ce11c8a9cc4cf6231f1a553a4a60d0a612125f0b6b9b4171b61b75'
    best_hash = sha(ROOT/'CURRENT_BEST.json')
    assert best_hash == '0207f0a8fc140c7f7ae97eac1b53e3024ea6614599de24b4f9d70b89bb4ef5ef'
    with (ROOT/'work/v20y_final_20260926/data/test_samples.csv').open(encoding='utf-8-sig', newline='') as f:
        ids = [r['sample_id'] for r in csv.DictReader(f)]
    assert len(ids) == len(set(ids)) == 322
    outputs = []
    for name in ('sparse_half', 'sparse_calibrated_5fold', 'additive_calibrated_3fold'):
        directory = N/'delivery/submissions'/name
        exported = read(directory/'EXPORT.json')
        predictions = []
        for seed in (260929, 260930):
            member = N/'delivery/runs'/name/str(seed)
            done = read(member/'DONE.json')
            meta = read(member/'metadata.json')
            assert meta['seed'] == seed and meta['finalist'] == name
            assert meta['train_rows'] == 2754 and meta['test_rows'] == 322
            assert meta['contract'] == exported['contract']
            assert done['prediction_sha256'] == sha(member/'prediction.npz')
            assert done['metadata_sha256'] == sha(member/'metadata.json')
            for path, digest in meta['contract']['watched_hashes'].items():
                assert sha(Path(path)) == digest, path
            with np.load(member/'prediction.npz', allow_pickle=False) as a:
                assert a['sample_id'].tolist() == ids
                predictions.append(a['pred'].copy())
        assert exported['contract']['seeds'] == frozen['deployment_seeds'] == [260929, 260930]
        mean = (predictions[0] + predictions[1]) / 2
        assert mean.shape == (322, 2) and np.isfinite(mean).all() and (mean > 0).all()
        payload = (directory/'result.csv').read_bytes()
        rows = list(csv.reader(io.StringIO(payload.decode('utf-8'))))
        assert rows[0] == ['sample_id', 'pred_tap_iron', 'pred_tap_time_len']
        assert rows[1:] == [[ident, format(p[0], '.10f'), format(p[1], '.10f')] for ident, p in zip(ids, mean)]
        archive_path = directory/exported['zip_name']
        with zipfile.ZipFile(archive_path) as z:
            assert z.namelist() == ['result.csv'] and z.testzip() is None
            assert z.read('result.csv') == payload
        assert sha(archive_path) == exported['zip_sha256']
        assert sha(directory/'result.csv') == exported['csv_sha256']
        destination = Path('C:/Users/huani/Downloads')/archive_path.name
        if destination.exists():
            assert sha(destination) == sha(archive_path), 'Preserve existing different Downloads file'
        else:
            shutil.copy2(archive_path, destination)
        assert sha(destination) == sha(archive_path)
        outputs.append(dict(finalist=name, rows=322, zip_sha256=sha(archive_path), csv_sha256=sha(directory/'result.csv'), download_path=str(destination), official_score=None))
    report = dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), status='passed',
                  checks=['frozen contract and source/data hashes', 'six worker identities and hashes', 'two fixed seeds arithmetic mean exact CSV formatting', '322 unique ordered IDs, finite positive predictions', 'ZIP sole root result.csv and CRC', 'Downloads copy hash', 'official best unchanged'],
                  official_best=96.4825, official_best_sha256=best_hash, model_weights_saved=False,
                  independent_cold_retrain_verified=False, submissions=outputs)
    (N/'analysis/DELIVERY_VALIDATION.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
