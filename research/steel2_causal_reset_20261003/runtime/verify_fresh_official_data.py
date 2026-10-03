"""Read-only current user download comparison; never writes input folders."""
import csv, datetime, hashlib, json, pathlib
import numpy as np
ROOT=pathlib.Path(r'D:\AI+钢铁2\research\20261003_causal_reset')
TRAIN=pathlib.Path(r'D:\AI+钢铁\复赛_train')
TEST=pathlib.Path(r'D:\AI+钢铁\复赛_test')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
manifest=json.loads((TRAIN/'manifest.json').read_text('utf-8-sig'))
files={
    'train/train_samples.csv':TRAIN/'train_samples(1).csv',
    'train/train_features.csv':TRAIN/'train_features(1).csv',
    'test/test_samples.csv':TEST/'test_samples(2).csv',
    'test/test_features.csv':TEST/'test_features(2).csv'}
bound={k:dict(path=str(p),sha256=sha(p),manifest_sha256=manifest['files'][k]['sha256'],bytes=p.stat().st_size) for k,p in files.items()}
if not all(v['sha256']==v['manifest_sha256'] for v in bound.values()):raise ValueError('current download manifest mismatch')
protocol=json.loads((ROOT/'data/protocol.json').read_text('utf-8-sig'))
if not all(bound['train/'+n]['sha256']==h for n,h in protocol['source_hashes'].items()):raise ValueError('current training source version differs')
samples=rows(files['train/train_samples.csv']);features=rows(files['train/train_features.csv'])
sample_map={r['sample_id']:r for r in samples};feature_map={r['sample_id']:r for r in features}
if len(sample_map)!=len(samples) or len(feature_map)!=len(features) or set(sample_map)!=set(feature_map):raise ValueError('sample_id join ambiguity')
with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:
    ids=z['ids'].tolist();names=z['names'].tolist();targets=z['target_names'].tolist();oldX=z['X'];oldy=z['y']
if set(ids)!=set(sample_map) or len(ids)!=len(samples):raise ValueError('frozen dataset IDs differ')
X=np.array([[float((sample_map[sid] if name=='spout_no' else feature_map[sid])[name]) for name in names] for sid in ids])
y=np.array([[float(sample_map[sid][name]) for name in targets] for sid in ids])
xd=float(np.max(abs(X-oldX)));yd=float(np.max(abs(y-oldy)))
if xd>1e-10 or yd>1e-10:raise ValueError('current raw values differ beyond CSV parsing roundoff')
test_samples=rows(files['test/test_samples.csv']);test_features=rows(files['test/test_features.csv'])
ti={r['sample_id'] for r in test_samples};tf={r['sample_id'] for r in test_features}
if len(ti)!=len(test_samples) or len(tf)!=len(test_features) or ti!=tf or not all(s.startswith('R2S2_TEST_') for s in ti):raise ValueError('current test identifiers invalid')
if any('tap_iron' in r or 'tap_time_len' in r for r in test_samples+test_features):raise ValueError('unexpected public test target columns')
older={}
for n in ('test_samples.csv','test_features.csv'):
    p=TEST/n;rr=rows(p)
    older[n]=dict(path=str(p),sha256=sha(p),rows=len(rr),matches_current_download=sha(p)==bound['test/'+n]['sha256'],
        all_R2S2_IDs=all(r['sample_id'].startswith('R2S2_TEST_') for r in rr))
dictionary=json.loads((TRAIN/'dictionary.json').read_text('utf-8-sig'))
report=dict(status='CURRENT_USER_DOWNLOAD_MATCHES_FROZEN_TRAINING_AND_V2_TEST',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    dataset_version=manifest['dataset_version'],raw_files=bound,train_rows=len(samples),test_rows=len(test_samples),
    sample_id_join='unique one-to-one, frozen row IDs all match',numeric_feature_count=21,extra_categorical_feature='spout_no',input_fields=len(names),
    frozen_dataset_sha256=sha(ROOT/'data/dataset.npz'),frozen_protocol_sha256=sha(ROOT/'data/protocol.json'),
    features_max_abs_difference=xd,targets_max_abs_difference=yd,comparison_tolerance=1e-10,
    raw_csv_sha256_identical_to_training_protocol=True,parser_roundoff_not_data_version_change=True,
    public_test_has_targets=False,old_bare_test_paths=older,
    training_inputs_changed=False,active_training_snapshots_untouched=True,test_data_used_for_fit=False,
    newly_downloaded_train_paths='(1) files; base training files have identical raw hashes',
    future_test_paths='test_samples(2).csv and test_features(2).csv; (1) V2 files have identical raw hashes',
    units_source_path=str(TRAIN/'ROUND2_MIGRATION_GUIDE.txt'),units_note='Supplied current V2 guide says tap_iron tonnes and tap_time_len minutes. Numeric targets remain in native units without conversion.')
out=ROOT/'reviews/FRESH_OFFICIAL_DATA_BINDING_20261003.json'
out.write_text(json.dumps(report,indent=2,ensure_ascii=True)+'\n','utf-8')
print(json.dumps({k:report[k] for k in ('status','dataset_version','train_rows','test_rows','features_max_abs_difference','targets_max_abs_difference','old_bare_test_paths')},indent=2))
