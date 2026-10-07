"""Signed actual-FIT zero-update CPU fork and separate-process saved decoder.

Reads only the six exact proposal parents and features/targets packets. No
query packet, own-inner truth, score, old worker/driver, GPU or transport.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback
import numpy as np
import torch
import adaptation_engine as e

BASE=Path(__file__).resolve().parent.parent
OLD=BASE.parent/'feature_contrastive_v1'
FEATURE_KEYS={'schema','scope','fit_ids','raw_fit_x22','feature_names','coordinate_contract','ordered_ids_sha256','tensor_sha256','provenance'}
TARGET_KEYS={'schema','scope','fit_ids','fit_y_physical','target_names','ordered_ids_sha256','tensor_sha256','provenance'}
FIELDS=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
COORDINATES={'numeric':'fresh_official_raw_float64','spout':'spout_no_minus_1','clipping':None,'prefit_scaling':None,'model_normalization':'new_FIT_mean_population_std_constant_scale1'}

def ref(path):return {'path':str(path),'sha256':e.file_sha(path)}
def read_ref(value):
    path=Path(value['path'])
    e.require(path.is_file() and not path.is_symlink() and e.file_sha(path)==value['sha256'],'Signed input bytes')
    return path
def json_read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write_new(path,value):
    e.require(path.resolve().is_relative_to(BASE.resolve()) and not path.exists(),'New own-directory artifact only')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    return ref(path)

def runtime():
    e.require(Path(sys.executable).resolve()==Path(r'D:\python\python.exe').resolve(),'Authorized local Python only')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    e.require(not torch.cuda.is_initialized(),'CUDA remains uninitialized')

def proposal():
    path=BASE/'MODEL_SELECTED_FOLLOWUP_MECHANISM_PROPOSAL.json'
    e.require(e.file_sha(path)==e.PROPOSAL_SHA256,'Exact original proposal hash')
    return json_read(path)

def inputs(boundary):
    parent_path=read_ref(boundary['local_terminal_checkpoint'])
    parent=torch.load(parent_path,map_location='cpu',weights_only=False)
    e.require(e.tree_hash(parent)==boundary['complete_state_sha256_in_original_receipt'],'Complete parent state matches signed receipt')
    scope=boundary['scope'];capsule=OLD/'production_v1/stage_capsules_source_v1'/scope/'head'
    features_ref={'path':str(capsule/'features.pt'),'sha256':boundary['original_scope_binding']['FIT_features_sha256']}
    targets_ref={'path':str(capsule/'targets.pt'),'sha256':boundary['original_scope_binding']['FIT_targets_sha256']}
    features=torch.load(read_ref(features_ref),map_location='cpu',weights_only=True)
    targets=torch.load(read_ref(targets_ref),map_location='cpu',weights_only=True)
    for item,keys,schema,tensor_name,width in (
        (features,FEATURE_KEYS,'feature_SSL_raw_FIT_packet_v1','raw_fit_x22',22),
        (targets,TARGET_KEYS,'feature_head_FIT_target_packet_v1','fit_y_physical',2)):
        e.require(set(item)==keys and item['schema']==schema and item['scope']==scope,'Closed FIT-only packet')
        ids=item['fit_ids'];x=item[tensor_name]
        e.require(isinstance(ids,list) and len(ids)==1468 and len(set(ids))==1468 and e.ids_sha(ids)==item['ordered_ids_sha256'],
                  'Exact ordered FIT identities')
        e.require(x.shape==(1468,width) and x.dtype==torch.float64 and x.device.type=='cpu'
                  and bool(torch.isfinite(x).all()) and e.tensor_hash(x)==item['tensor_sha256'],'Exact FIT tensor')
        e.require(item['provenance']['query_targets_parsed'] is False
                  and item['provenance']['original689_features_or_targets_parsed'] is False,'FIT isolation provenance')
    e.require(features['feature_names']==FIELDS and features['coordinate_contract']==COORDINATES,'Official raw coordinate contract')
    e.require(targets['target_names']==['tap_iron','tap_time_len'] and bool((targets['fit_y_physical']>0).all()),'Positive physical FIT targets')
    e.require(features['fit_ids']==targets['fit_ids'],'FIT feature/target ID order equality')
    binding={'proposal_sha256':e.PROPOSAL_SHA256,'source_sha256':e.source_bundle_hash(),'scope':scope,
        'FIT_features_sha256':features_ref['sha256'],'FIT_targets_sha256':targets_ref['sha256'],
        'ordered_FIT_ids_sha256':features['ordered_ids_sha256'],
        'parent_checkpoint_sha256':boundary['local_terminal_checkpoint']['sha256'],
        'parent_complete_state_sha256':boundary['complete_state_sha256_in_original_receipt'],
        'original_study_binding':boundary['original_study_binding'],
        'original_scope_binding':boundary['original_scope_binding'],'parent_source_hashes':parent['source_hashes']}
    return parent,features['raw_fit_x22'],targets['fit_y_physical'],features['fit_ids'],binding

def decode_fit(session):
    before=e.tree_hash(session.snapshot())
    with torch.no_grad():
        prediction=torch.cat([session.head(session.rep.encode(row[None,:])) for row in session.fit_x])
        wmape=(prediction-session.fit_y).abs().sum(0)/session.fit_y.abs().sum(0)
    e.require(e.tree_hash(session.snapshot())==before,'Rowwise FIT decode preserves complete state')
    e.require(bool(torch.isfinite(prediction).all() and (prediction>0).all()),'Finite positive physical decode')
    return prediction,{'FIT_only_WMAPE':wmape.tolist(),'FIT_only_joint_score':float(100*(1-wmape.mean()))}

def guard_updates():
    def forbidden(*args,**kwargs):raise RuntimeError('Actual FIT zero-update audit forbids optimizer/backward')
    torch.optim.AdamW.step=forbidden;torch.Tensor.backward=forbidden

def saved_decode(request_path):
    runtime();guard_updates();p=proposal();request=json_read(request_path)
    e.require(set(request)=={'schema','proposal_sha256','source_sha256','records','output'}
              and request['schema']=='adaptation_CPU_stage0_saved_decode_request_v1'
              and request['proposal_sha256']==e.PROPOSAL_SHA256 and request['source_sha256']==e.source_bundle_hash(),
              'Closed current-source saved decoder request')
    rows=[]
    for record in request['records']:
        e.require(set(record)=={'scope','parent_arm','arm','checkpoint','state_sha256','FIT_prediction'},'Closed saved decode record')
        boundary=next(v for v in p['warm_parent_boundaries'] if v['scope']==record['scope'] and v['parent_arm']==record['parent_arm'])
        values=inputs(boundary)
        checkpoint=torch.load(read_ref(record['checkpoint']),map_location='cpu',weights_only=False)
        e.require(e.tree_hash(checkpoint)==record['state_sha256'],'Saved complete engineering state hash')
        session=e.AdaptationSession(*values,record['arm'],engineering_kind='actual_FIT_zero_update',engineering_update_limit=0)
        session.restore(checkpoint)
        decoded,statistics=decode_fit(session)
        original=np.load(read_ref(record['FIT_prediction']),allow_pickle=False)
        e.require(set(original.files)=={'FIT_ids','FIT_prediction'} and np.array_equal(original['FIT_ids'],np.asarray(values[3]))
                  and np.array_equal(original['FIT_prediction'],decoded.numpy()),'Fresh-process saved FIT decode bitwise exact')
        original.close()
        rows.append({'scope':record['scope'],'arm':record['arm'],'stage_step':session.step,
            'checkpoint_sha256':record['checkpoint']['sha256'],'complete_state_sha256':record['state_sha256'],
            'saved_FIT_decode_byteexact':True,'complete_model_optimizer_RNG_modes_grads_reference_state_exact':True,
            'engineering_ledger':session.engineering_ledger,'FIT_statistics':statistics})
    result={'schema':'adaptation_CPU_stage0_fresh_saved_decoder_v1','passed':True,'rows':rows,
        'new_optimizer_updates':0,'new_backward_calls':0,'research_updates':0,'actual_FIT_updates':0,
        'query_features_read':False,'query_truth_read':False,'official_score_read':False,
        'CUDA_initialized':torch.cuda.is_initialized(),'CUDA_RNG_restoration':'archived_only_not_executed',
        'source_sha256':e.source_bundle_hash()}
    write_new(Path(request['output']),result)
    print(json.dumps({'fresh_saved_decodes':len(rows),'passed':True,'research_updates':0}))

def main_audit(report_path):
    runtime();guard_updates();p=proposal();source_before=e.source_bundle_hash()
    output=report_path.parent/(report_path.stem+'_states');e.require(not output.exists(),'Independent new stage0 output directory')
    output.mkdir();records=[];rows=[]
    for boundary in p['warm_parent_boundaries']:
        values=inputs(boundary);parent,x,y,ids,binding=values
        # CPU legacy function from exact copied class, before restoring parent RNG.
        legacy_rep=e.representation_from_state(parent['session']['representation'])
        legacy_head=e.head_from_state(parent['session']['head'])
        with torch.no_grad():legacy=torch.cat([legacy_head(legacy_rep.encode(row[None,:])) for row in x])
        prefix='marginal' if boundary['parent_arm'].startswith('marginal') else 'identity'
        parent_states=[]
        for suffix in ('tether','plain'):
            arm=prefix+'_'+suffix
            session=e.AdaptationSession(*values,arm,engineering_kind='actual_FIT_zero_update',engineering_update_limit=0)
            decoded,statistics=decode_fit(session)
            e.require(torch.equal(decoded,legacy),'Stage0 inherits exact CPU legacy physical function')
            state=session.snapshot();parent_states.append(state)
            root=output/(boundary['scope']+'__'+arm);root.mkdir()
            checkpoint=root/'stage0.pt';torch.save(state,checkpoint)
            pred=root/'FIT_prediction.npz';np.savez(pred,FIT_ids=np.asarray(ids),FIT_prediction=decoded.numpy())
            records.append({'scope':boundary['scope'],'parent_arm':boundary['parent_arm'],'arm':arm,
                'checkpoint':ref(checkpoint),'state_sha256':e.tree_hash(state),'FIT_prediction':ref(pred)})
            stats_path=Path(boundary['result']['path']).parent/'step_006000_FIT_statistics.json'
            e.require(e.file_sha(stats_path)==boundary['FIT_statistics_sha256_verified_by_root'],'Original FIT-only statistics hash')
            original_stats=json_read(stats_path)
            rows.append({'scope':boundary['scope'],'arm':arm,'parent_checkpoint_sha256':binding['parent_checkpoint_sha256'],
                'parent_complete_state_sha256':binding['parent_complete_state_sha256'],
                'CPU_stage0_vs_CPU_parent_prediction_byteexact':True,'head_moments_and_step6000_preserved':True,
                'encoder_moments_absent':True,'FIT_reference_cache_hash':e.tensor_hash(session.reference_cache),
                'FIT_reference_v0':float(session.v0),'parent_row_generator_preserved':True,
                'parent_CPU_RNG_restored_and_CUDA_bytes_preserved':True,'FIT_statistics':statistics,
                'original_GPU_FIT_statistics':original_stats,
                'CPU_minus_original_GPU_FIT_joint_score':statistics['FIT_only_joint_score']-original_stats['FIT_only_joint_score'],
                'cross_environment_note':'CPU reconstruction is exact against CPU parent function; original CUDA byte identity is not asserted.',
                'engineering_ledger':session.engineering_ledger})
        # Only declared factorial arm identity and objective coefficient may differ.
        a,b=copy.deepcopy(parent_states[0]),copy.deepcopy(parent_states[1])
        for state in (a,b):state.pop('arm');state.pop('lambda_weight')
        e.require(e.tree_hash(a)==e.tree_hash(b),'Same-parent pair full initial state exact except arm/lambda')
    request=write_new(output/'SAVED_DECODER_REQUEST.json',{'schema':'adaptation_CPU_stage0_saved_decode_request_v1',
        'proposal_sha256':e.PROPOSAL_SHA256,'source_sha256':source_before,'records':records,
        'output':str(output/'FRESH_SAVED_DECODER_RESULT.json')})
    child=subprocess.run([r'D:\python\python.exe','-X','utf8','-B',str(Path(__file__).resolve()),
                          '--decode-request',request['path']],capture_output=True,text=True,encoding='utf-8')
    write_new(output/'FRESH_DECODER_PROCESS_LOG.json',{'returncode':child.returncode,'stdout':child.stdout,'stderr':child.stderr})
    e.require(child.returncode==0,'Separate saved decoder failed; preserve log and states')
    fresh=json_read(output/'FRESH_SAVED_DECODER_RESULT.json')
    e.require(e.source_bundle_hash()==source_before and fresh['passed'],'Current source unchanged through actual audit')
    result={'schema':'adaptation_CPU_actual_FIT_stage0_audit_v1','at_utc':datetime.now(timezone.utc).isoformat(),
        'status':'CPU_ENGINEERING_ONLY_NO_SOURCE_FREEZE_NO_RESEARCH_TRAINING','passed':True,
        'source_sha256':source_before,'proposal_sha256':e.PROPOSAL_SHA256,'rows':rows,'parent_count':6,
        'same_state_factorial_forks':12,'fresh_saved_decode':ref(output/'FRESH_SAVED_DECODER_RESULT.json'),
        'main_zero_update_decoded_FIT_rows':12*1468,'main_CPU_parent_reconstructed_FIT_rows':6*1468,
        'fresh_zero_update_decoded_FIT_rows':12*1468,
        'actual_FIT_optimizer_updates':0,'actual_FIT_backward_calls':0,'research_optimizer_updates':0,
        'research_backward_calls':0,'query_features_read':False,'query_truth_read':False,'official_score_read':False,
        'CUDA_initialized':torch.cuda.is_initialized(),'CUDA_RNG_runtime_restoration_verified':False,
        'CUDA_RNG_parent_archive_preserved':True,'new_freeze':False,'new_transfer':False,'new_training':False,
        'CUDA_and_scientific_source_implemented_but_not_executed':True,
        'unimplemented_interfaces':['production worker/controller/scorer/transport integrations'],
        'unverified_interfaces':['actual CUDA execution and full device RNG restore','CUDA cost/determinism gate',
                                 'future signed6000 scientific admission']} 
    write_new(report_path,result)
    print(json.dumps({'passed':True,'parent_count':6,'paired_stage0_states':12,'fresh_saved_decodes':12,
                      'actual_FIT_updates':0,'research_updates':0,'report':str(report_path)},ensure_ascii=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--report');parser.add_argument('--decode-request')
    args=parser.parse_args()
    try:
        if args.decode_request:saved_decode(Path(args.decode_request))
        else:
            e.require(args.report is not None,'Explicit new report path required')
            main_audit(Path(args.report))
    except BaseException as error:
        if args.report:
            path=Path(args.report).with_suffix('.FAILED.json')
            if not path.exists():write_new(path,{'passed':False,'error_type':type(error).__name__,
                'error':str(error),'traceback':traceback.format_exc(),'automatic_retry':False,
                'research_updates':0,'actual_FIT_updates':0})
        raise
