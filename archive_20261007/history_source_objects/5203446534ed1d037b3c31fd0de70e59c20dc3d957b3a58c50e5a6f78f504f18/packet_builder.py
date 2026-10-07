"""Pure raw-packet assembler. No training, query targets, teachers or inverse clip.

Only IDs are parsed from all official rows. Numeric/category features are parsed
only for this fold FIT/query union; physical target parser skips every non-FIT
row before constructing targets. Each scope has three physically separate files.
"""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from packet_contract import FIELDS,COORDINATES,require,sha,ids_sha,tensor_sha,validate,write_new,save_new

ROOT=Path(r'D:\AI+钢铁').resolve()
OLD=ROOT/'research/gpu_breakthrough_20261003/model_dream_cycle_v1'
OFFICIAL=ROOT/'复赛_train'
HERE=Path(__file__).resolve().parent

def selective_frame(path,columns,wanted_ids):
    # First parser requests only sample_id: no category, feature or target values.
    all_ids=pd.read_csv(path,usecols=['sample_id'],dtype={'sample_id':str})['sample_id'].tolist()
    require(len(all_ids)==2754 and len(set(all_ids))==2754,'Exact official ID source')
    require(set(wanted_ids)<=set(all_ids),'Scoped IDs missing from official file')
    permitted_lines={i+1 for i,s in enumerate(all_ids) if s in set(wanted_ids)}
    frame=pd.read_csv(path,usecols=['sample_id']+columns,dtype={'sample_id':str},
        skiprows=lambda line:line!=0 and line not in permitted_lines)
    require(set(frame.sample_id)==set(wanted_ids) and len(frame)==len(wanted_ids),'Selective parser scope')
    return frame.set_index('sample_id').loc[wanted_ids]

def build(scope,out):
    require(scope in [f'repeat_f{i}_inner' for i in range(3)],'Exact sameFIT scopes only')
    freeze_path=OLD/'FREEZE_v3.json';freeze=json.loads(freeze_path.read_text(encoding='utf-8'))
    require(sha(freeze_path)=='afb1bdcf735cf347b28c02557304f01ce981cd1d87bbf6bf7269024475d3e729','Closed parent freeze')
    closed=OLD/'reviews/ROOT_MODEL_DREAM_BATCH_CLOSED.json'
    require(sha(closed)=='2c8907b9a1aba8c6570a5fe44b0db268a6fbe5c561a899cd4d19c53ed15c34b1','Closed parent scientific authority')
    capsule=OLD/'private_capsules_v3'/scope;manifest=capsule/'CAPSULE.json';oldpacket=capsule/'input_packet.pt'
    require(sha(manifest)==freeze['capsules'][scope]['manifest_sha256'] and sha(oldpacket)==freeze['capsules'][scope]['packet_sha256'],'Immutable old ordered-scope packet')
    old=torch.load(oldpacket,map_location='cpu',weights_only=True)
    allowed={'schema','scope','fit_x22','fit_y_physical','query_x22','fit_ids','query_ids','feature_names','target_names','transforms','provenance','query_truth_physically_absent'}
    require(set(old)==allowed and old['query_truth_physically_absent'] is True and old['scope']==scope,'Old scope packet must not contain query labels')
    fit=old['fit_ids'];query=old['query_ids']
    require(len(fit)==1468 and len(query)==368 and len(set(fit))==1468 and len(set(query))==368 and not set(fit)&set(query),'Same unique disjoint ordered FIT/query IDs')
    require(old['feature_names']==FIELDS[:21],'Exact official numeric field order')
    # The old clipped values are never inverted or used as new feature values.
    union=fit+query
    features=selective_frame(OFFICIAL/'train_features.csv',FIELDS[:21],union)
    spout=selective_frame(OFFICIAL/'train_samples.csv',['spout_no'],union)
    target=selective_frame(OFFICIAL/'train_samples.csv',['tap_iron','tap_time_len'],fit)
    feature_values=np.column_stack((features[FIELDS[:21]].to_numpy(np.float64),spout.spout_no.to_numpy(np.float64)-1))
    xf=torch.tensor(feature_values[:1468],dtype=torch.float64);xq=torch.tensor(feature_values[1468:],dtype=torch.float64)
    yf=torch.tensor(target[['tap_iron','tap_time_len']].to_numpy(np.float64),dtype=torch.float64)
    # Literal supervision must match the authoritative old FIT labels exactly.
    require(torch.equal(yf,old['fit_y_physical']),'Raw official FIT physical labels differ from audited source; stop, never overwrite metadata')
    provenance=dict(rootclosed_sha256=sha(closed),parent_freeze_sha256=sha(freeze_path),
        parent_capsule_sha256=sha(manifest),parent_scope_packet_sha256=sha(oldpacket),
        official_train_features_sha256=sha(OFFICIAL/'train_features.csv'),
        official_train_samples_sha256=sha(OFFICIAL/'train_samples.csv'),
        coordinates_rebuilt_from_fresh_official=True,legacy_clip_inverse_used=False,
        query_targets_parsed=False,original689_features_or_targets_parsed=False,
        exact_old_FIT_target_tensor=True,ordered_FIT_ids_sha256=ids_sha(fit),ordered_query_ids_sha256=ids_sha(query))
    packets={
        'features':dict(schema='feature_SSL_raw_FIT_packet_v1',scope=scope,fit_ids=fit,raw_fit_x22=xf,feature_names=FIELDS,coordinate_contract=COORDINATES,ordered_ids_sha256=ids_sha(fit),tensor_sha256=tensor_sha(xf),provenance=provenance),
        'targets':dict(schema='feature_head_FIT_target_packet_v1',scope=scope,fit_ids=fit,fit_y_physical=yf,target_names=['tap_iron','tap_time_len'],ordered_ids_sha256=ids_sha(fit),tensor_sha256=tensor_sha(yf),provenance=provenance),
        'query':dict(schema='feature_saved_query_features_v1',scope=scope,query_ids=query,raw_query_x22=xq,feature_names=FIELDS,coordinate_contract=COORDINATES,ordered_ids_sha256=ids_sha(query),tensor_sha256=tensor_sha(xq),provenance=provenance)}
    out=Path(out).resolve();require(not out.exists(),'Only new private packet output')
    require(out.is_relative_to(HERE),'Output stays in this new production directory')
    for kind,p in packets.items():validate(p,kind)
    out.mkdir(parents=True)
    file_refs={}
    for kind,p in packets.items():
        file=out/(kind+'.pt');file_refs[kind]=dict(path=str(file),sha256=save_new(file,p),ordered_ids_sha256=p['ordered_ids_sha256'],tensor_sha256=p['tensor_sha256'])
    receipt=dict(schema='raw_feature_separated_packet_assembly_v1',at_utc=datetime.now(timezone.utc).isoformat(),
        scope=scope,FIT_rows=1468,query_rows=368,files=file_refs,coordinate_contract=COORDINATES,
        provenance=provenance,targets_physically_absent_from_SSL_features=True,
        target_scope_only_FIT=True,query_truth_physically_absent=True,
        original689_unparsed=True,engineering_or_training_updates=0,
        assembler_source_sha256=sha(__file__),packet_contract_source_sha256=sha(HERE/'packet_contract.py'))
    write_new(out/'MANIFEST.json',receipt)
    return dict(scope=scope,manifest_path=str(out/'MANIFEST.json'),manifest_sha256=sha(out/'MANIFEST.json'),updates=0)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scope',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args()
    try:result=build(args.scope,args.out)
    except Exception as exc:
        failure=HERE/('ASSEMBLY_FAILED_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json')
        write_new(failure,dict(schema='raw_packet_assembly_failure_v1',scope=args.scope,error_type=type(exc).__name__,error=str(exc),updates=0,source_sha256=sha(__file__)))
        raise
    print(json.dumps(result,ensure_ascii=False))
