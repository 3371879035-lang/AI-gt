"""Header/metadata-only input coverage; no numeric imports or data-row decoding."""
from pathlib import Path
from datetime import datetime,timezone
import csv,hashlib,io,json,zipfile
R=Path(__file__).resolve().parents[1]
OLD=Path(r'D:\AI+钢铁')
protocol_path=R/'data/protocol.json'
binding_path=R/'reviews/FRESH_OFFICIAL_DATA_BINDING_20261003.json'
protocol=json.loads(protocol_path.read_text('utf-8-sig'))
binding=json.loads(binding_path.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def header(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:return next(csv.reader(f))
def lines(path,start,end):
    # Only explanatory TXT/source metadata, never any CSV data rows.
    value=Path(path).read_text('utf-8-sig').splitlines()
    return '\n'.join(value[start-1:end])
def csv_schema(path):
    h=header(path)
    return dict(path=str(path),bytes=path.stat().st_size,header=h,
      timestamp_columns=[c for c in h if c in ('clock','cal_time','reference_time','tap_end_time')],
      target_columns=[c for c in h if c in ('tap_iron','tap_time_len')],
      header_only=True,data_rows_read=0,numeric_values_decoded=0)
current=[]
for folder in ['复赛_train','复赛_test']:
    for p in sorted((OLD/folder).rglob('*.csv')):
        if p.name.startswith(('train_samples','train_features','test_samples','test_features')):current.append(csv_schema(p))
original=[]
for p in sorted((OLD/'初赛数据集').rglob('*.csv')):
    if p.name in ['operation_hourly.csv','burden_change.csv','tap_history_train.csv','train_samples.csv','test_a_samples.csv','test_b_samples.csv','test_c_samples.csv']:original.append(csv_schema(p))
archives=[]
for p in [OLD/'复赛_train.zip',OLD/'复赛_test.zip']:
    with zipfile.ZipFile(p) as z:
        members=[]
        for item in z.infolist():
            row=dict(member=item.filename,bytes=item.file_size,central_directory_CRC32=item.CRC)
            if item.filename.lower().endswith('.csv'):
                with z.open(item) as f:
                    t=io.TextIOWrapper(f,encoding='utf-8-sig',newline='');row['header']=next(csv.reader(t))
                row.update(header_only=True,data_rows_read=0)
            members.append(row)
        archives.append(dict(path=str(p),bytes=p.stat().st_size,members=members,
          provenance='Observed local archive central directory; not an independent organizer signature or fresh download receipt'))
guide=OLD/'复赛_train/ROUND2_MIGRATION_GUIDE.txt'
dictionary=OLD/'复赛_train/dictionary.json'
manifest=OLD/'复赛_train/manifest.json'
readme=OLD/'复赛_test/README(2).txt'
docs=[guide,dictionary,manifest,readme,OLD/'初赛数据集/README.txt',OLD/'初赛数据集/train/README.txt',OLD/'初赛数据集/test/README.txt']
metadata_sources=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in docs]
v2dict=json.loads(dictionary.read_text('utf-8-sig'))
v2manifest=json.loads(manifest.read_text('utf-8-sig'))
assert len(protocol['feature_names'])==22
assert v2dict['dataset_version']==v2manifest['dataset_version']==binding['dataset_version']=='synthetic_round2_v2'
current_time_columns=sorted({c for r in current for c in r['timestamp_columns']})
feature_headers=[r['header'] for r in current if '_features' in Path(r['path']).name]
assert all(h==['sample_id']+protocol['feature_names'][:-1] for h in feature_headers)
report=dict(
 status='READONLY_HEADER_METADATA_COVERAGE_TWO_DISTINCT_DATA_REGIMES',
 completed_utc=datetime.now(timezone.utc).isoformat(),
 question='Does the bound22-field synthetic round2 dataset omit usable raw multi-table time inputs?',
 main_finding='The active bound V2 dataset is synthetic sample-level21numeric+spout_no, with no time/tap identifiers. Original multi-table files physically exist in the initial-stage package, but there is no established legal row mapping to active V2.',
 website=dict(url='https://www.aicomp.cn/tracks/tracks-6/4177.html',checked_utc=datetime.now(timezone.utc).isoformat(),
   title='2026AIC AI+Steel blast-furnace tap prediction',
   description_scope='Website describes original multi-table industrial task: samples/reference_time, hourly operation, burden events, historical taps; joins must use information available by each reference time.',
   advertised_tables=['train_samples.csv','test_a_samples.csv','test_b_samples.csv','test_c_samples.csv','operation_hourly.csv','burden_change.csv','tap_history_train.csv'],
   source_locator='Task/data sections, fetched page lines81-108 and preprocessing line115; those concepts do not establish current V2 identity'),
 current_bound_input=dict(
   dataset_version=binding['dataset_version'],feature_count=22,numeric_features=21,categorical_feature='spout_no',feature_names=protocol['feature_names'],
   target_names=protocol['target_names'],protocol_source_data=protocol['source_data'],
   source_boundary=protocol['data_boundary'],protocol_path=str(protocol_path),protocol_sha256=sha(protocol_path),
   prior_binding_path=str(binding_path),prior_binding_sha256=sha(binding_path),
   prior_binding_status=binding['status'],prior_binding_time=binding['time'],
   raw_identity_status='Prior root binding records current download/raw hashes and frozen numeric agreement; this coverage audit does not repeat that full raw/numeric audit',
   raw_files_identity_from_prior_binding=binding['raw_files'],
   current_headers=current,timestamp_columns_found=current_time_columns,
   legal_current_absolute_time_index='ABSENT_IN_OBSERVED_V2_SCHEMA_AND_EXPLICITLY_ABSENT_IN_SUPPLIED_GUIDE',
   current_sequence_from_sample_id_or_row_order='DISALLOWED_BY_GUIDE_NO_TIME_MEANING',
   sample_level_data_nature='Synthetic features with original field names/scales; cannot call this a proven flattened export of the original real-history rows',
   observed_manifest_csv_members=[k for k in v2manifest['files'] if k.lower().endswith('.csv')]),
 original_multi_table_package=dict(
   root=str(OLD/'初赛数据集'),present=True,
   provenance='On-disk original-package README and CSV schemas corroborate website description; current audit verifies headers only, not organizer signature or timestamp row contents',
   headers=original,
   expected_hourly_timestamp='clock',expected_burden_timestamp='cal_time',expected_sample_reference='reference_time',history_end_timestamp='tap_end_time',
   used_in_active_bound_dataset=False,
   data_rows_read=0,timestamp_value_validity='UNKNOWN_NOT_READ_IN_HEADER_ONLY_AUDIT',
   original_package_temporal_legality='Potentially constructible in its own original sample world after timestamp/availability validation; not certified by header presence alone',
   availability_requirement='Historical taps must have completed/become available by target reference_time; merely an earlier opening time does not certify legal label history'),
 local_archives=archives,
 explanatory_metadata_sources=metadata_sources,
 supplied_guide_evidence=[
   dict(path=str(guide),lines='5-6',observation='Initial stage uses real-history multi-tables; V2 uses synthetic sample-level features, drops absolute time/tap_no and requires paired new samples/features/labels'),
   dict(path=str(guide),lines='10-12',observation='Replace time merges with sample_id one-to-one join; matching names or feature similarity does not establish correspondence to old data; no production-time recovery index'),
   dict(path=str(guide),lines='15-18',observation='Two matching train CSVs and two matching test CSVs;21numeric features plus optional spout_no22nd input'),
   dict(path=str(guide),lines='31-33',observation='Use fixed random holdout/CV; no pseudo time split by sample_id;spout_no is categorical'),
   dict(path=str(guide),lines='51-59',observation='Original operation/burden time merges not needed in V2; original real tap labels are not renamed synthetic answers; synthetic score is not new production evidence'),
   dict(path=str(dictionary),json_keys=['dataset_version','data_mode','fields.sample_id.description','fields.*.description'],observation='Version synthetic_round2_v2, synthetic mode; IDs have no time semantics; feature names/scales follow original nomenclature, units for several fields expressly unverified')],
 cross_version_mapping=dict(
   status='UNKNOWN_NO_VALID_MAP_OR_MATCHED_IDENTITIES_PROVIDED_IN_AUDITED_PACKAGE',
   mapping_artifact_present_in_audited_dirs_or_archives=False,
   official_synthetic_generator_or_target_formula_present=False,
   actual_feature_generation_or_export_rules='UNKNOWN_NOT_PROVIDED_IN_AUDITED_GUIDE_DICTIONARY_MANIFEST_OR_BASELINE; document only says synthetic sample-level indicators with original names/scales',
   old_new_row_identity='UNKNOWN_AND_GUIDE_EXPLICITLY_REJECTS_ASSUMING_CORRESPONDENCE',
   join_of_original_tables_to_V2='NOT_ESTABLISHED_OR_AUTHORIZED_BY_AVAILABLE_MAPPING_EVIDENCE',
   no_join_attempted=True,no_label_matching=True,no_feature_similarity_matching=True),
 implications_for_parent_ceiling=[
   'Active research has fixed22 available input fields; transformations/interactions can expand representation without adding independent raw observations.',
   'Original multi-table data are not physically missing from the disk, but their presence alone gives no legitimate extra time features for the currently bound V2 samples.',
   'The audit cannot establish an information-theoretic or achievable-score ceiling of the frozen parent; negative tested recipes prove only their own finite outcomes.',
   'Next current-V2 mechanisms should honor sample-level synthetic semantics. A genuinely original-time-series experiment is a separate data regime requiring identity/provenance and temporal validation before fitting.',
   'No conclusion about other contestants methods, use of extra data, or achievable score is supported by this audit.'],
 audit_scope=dict(
   allowed_reads='Website text; bound protocol/prior review; official-package filenames/sizes/zip central directory; CSV header only; explanatory README/guide/dictionary/manifest/baseline source',
   csv_data_rows_read=0,official_training_target_values_decoded=0,test_labels_decoded=0,numeric_imports=0,dataset_npz_arrays_read=0,fit_calls=0,model_loads=0,process_launches=0,
   source_directories_modified=False,new_files_only_under_R=True,full_raw_hash_audit_repeated=False,
   limitations=['Original timestamp value formatting/monotonicity and identity uniqueness not checked','Guide/archive provenance is local supplied evidence plus prior root binding, not a new organizer attestation','Search bounded to observed official initial/train/test package directories and two current local archives; no claim all external downloads were exhaustively inventoried'])
)
out=R/'reviews/OFFICIAL_INPUT_COVERAGE_20261004.json'
out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
print(json.dumps(dict(path=str(out),sha256=sha(out),status=report['status'],initial_multi_table_present=True,current_version=report['current_bound_input']['dataset_version'],current_timestamp_columns=current_time_columns,mapping_status=report['cross_version_mapping']['status'],csv_data_rows_read=0),ensure_ascii=False))
