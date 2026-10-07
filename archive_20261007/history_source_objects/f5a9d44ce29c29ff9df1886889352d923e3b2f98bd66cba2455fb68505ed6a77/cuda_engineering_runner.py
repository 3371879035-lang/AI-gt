"""Bounded actual-FIT CUDA engineering, never a scientific worker.

Main24 + fresh step1 replay12 + independent plain MAE oracle6 =42 actual
engineering optimizer/backward calls. Missing file-hash Root guard fails
before torch import or CUDA initialization. The reviewed ef07 core is imported
unchanged. No query capability, SSH, transfer, gate writer or automatic retry.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import engineering_guard as g

FEATURE_KEYS={'schema','scope','fit_ids','raw_fit_x22','feature_names','coordinate_contract','ordered_ids_sha256','tensor_sha256','provenance'}
TARGET_KEYS={'schema','scope','fit_ids','fit_y_physical','target_names','ordered_ids_sha256','tensor_sha256','provenance'}
FIELDS=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
COORDINATES={'numeric':'fresh_official_raw_float64','spout':'spout_no_minus_1','clipping':None,'prefit_scaling':None,'model_normalization':'new_FIT_mean_population_std_constant_scale1'}
REPLAY_KEYS={'schema','manifest','root_guard','record_index','arm','stage1','stage1_state_sha256',
             'expected_stage2','expected_stage2_state_sha256','expected_update','stage0_device_binding',
             'output_directory'}
torch=None;np=None;e=None

def imports(manifest):
    global torch,np,e
    import torch as torch_module
    import numpy as numpy_module
    torch=torch_module;np=numpy_module
    core=Path(manifest['core_directory']).resolve()
    g.require('adaptation_engine' not in sys.modules and 'feature_model' not in sys.modules,'No preimported alternative core')
    sys.path.insert(0,str(core));import adaptation_engine as engine;e=engine
    g.require(Path(e.__file__).resolve()==core/'adaptation_engine.py' and e.source_bundle_hash()==g.CORE_SHA,
              'Exact reviewed ef07 core imported')
    r=manifest['runtime']
    g.require(str(torch.__version__)==r['expected_torch_version'] and str(np.__version__)==r['expected_numpy_version']
              and torch.version.cuda==r['expected_CUDA_runtime_version'],'Root-bound runtime version equality')
    torch.set_num_threads(r['threads']);torch.set_num_interop_threads(r['interop_threads'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    g.require(not torch.cuda.is_initialized(),'No CUDA initialized before admission validation')

def inputs(record):
    parent=torch.load(g.checked_ref(record['parent_checkpoint']),map_location='cpu',weights_only=False)
    g.require(e.tree_hash(parent)==record['parent_complete_state_sha256'],'Exact signed complete parent state')
    features=torch.load(g.checked_ref(record['FIT_features']),map_location='cpu',weights_only=True)
    targets=torch.load(g.checked_ref(record['FIT_targets']),map_location='cpu',weights_only=True)
    for item,keys,schema,name,width in ((features,FEATURE_KEYS,'feature_SSL_raw_FIT_packet_v1','raw_fit_x22',22),
             (targets,TARGET_KEYS,'feature_head_FIT_target_packet_v1','fit_y_physical',2)):
        g.require(set(item)==keys and item['schema']==schema and item['scope']==record['scope'],'Closed actual FIT packet')
        ids=item['fit_ids'];tensor=item[name]
        g.require(isinstance(ids,list) and len(ids)==1468 and len(set(ids))==1468
                  and e.ids_sha(ids)==item['ordered_ids_sha256']==record['ordered_FIT_ids_sha256'],
                  'Exact ordered1468 FIT identities')
        g.require(tensor.shape==(1468,width) and tensor.dtype==torch.float64 and tensor.device.type=='cpu'
                  and bool(torch.isfinite(tensor).all()) and e.tensor_hash(tensor)==item['tensor_sha256'],
                  'FIT tensor shape/dtype/bytes')
        g.require(item['provenance']['query_targets_parsed'] is False
                  and item['provenance']['original689_features_or_targets_parsed'] is False,'FIT-only provenance')
    g.require(features['feature_names']==FIELDS and features['coordinate_contract']==COORDINATES,'Official raw FIT coordinate contract')
    g.require(targets['target_names']==['tap_iron','tap_time_len'] and bool((targets['fit_y_physical']>0).all())
              and features['fit_ids']==targets['fit_ids'],'Physical FIT labels and feature/target alignment')
    binding={'proposal_sha256':g.PROPOSAL_SHA,'source_sha256':g.CORE_SHA,'scope':record['scope'],
             'FIT_features_sha256':record['FIT_features']['sha256'],'FIT_targets_sha256':record['FIT_targets']['sha256'],
             'ordered_FIT_ids_sha256':record['ordered_FIT_ids_sha256'],
             'parent_checkpoint_sha256':record['parent_checkpoint']['sha256'],
             'parent_complete_state_sha256':record['parent_complete_state_sha256'],
             'original_study_binding':record['original_study_binding'],'original_scope_binding':record['original_scope_binding'],
             'parent_source_hashes':parent['source_hashes']}
    return parent,features['raw_fit_x22'],targets['fit_y_physical'],features['fit_ids'],binding

def engine_admission(manifest,scope,arm):
    row=next(v for v in manifest['admissions'] if (v['scope'],v['arm'])==(scope,arm))
    return g.load_json(g.checked_ref(row['admission']))

def session(values,arm,admission):
    # Core validates actual freeze/study/CPU-gate/Root refs before touching CUDA.
    return e.AdaptationSession(*values,arm,engineering_kind='cuda_engineering',
              engineering_update_limit=2,device='cuda:0',admission=admission)

class Timings:
    def __init__(self):self.rows=[]
    def run(self,label,call,sync=True):
        if sync and torch.cuda.is_initialized():torch.cuda.synchronize()
        start=time.perf_counter();result=call()
        if sync and torch.cuda.is_initialized():torch.cuda.synchronize()
        self.rows.append({'operation':label,'wall_seconds':time.perf_counter()-start})
        return result
    def fixed_instrument(self,s):
        original=s._assert_fixed
        def instrumented():return self.run('core_fixed_state_hash_and_flags',original,sync=False)
        s._assert_fixed=instrumented
    def summary(self):
        labels=sorted({v['operation'] for v in self.rows})
        return {label:{'calls':sum(v['operation']==label for v in self.rows),
                'wall_seconds':sum(v['wall_seconds'] for v in self.rows if v['operation']==label)} for label in labels}

class ExecutionCounter:
    def __init__(self,journal):self.journal=journal;self.token=None
    def install(self):
        original_backward=torch.Tensor.backward;original_step=torch.optim.AdamW.step
        def backward(tensor,*args,**kwargs):
            g.require(self.token is not None,'Every actual backward needs an allocated engineering token')
            self.journal.mark(self.token,'backward_started')
            result=original_backward(tensor,*args,**kwargs)
            self.journal.mark(self.token,'backward_completed');return result
        def step(optimizer,*args,**kwargs):
            g.require(self.token is not None,'Every optimizer call needs an allocated engineering token')
            self.journal.mark(self.token,'optimizer_started')
            result=original_step(optimizer,*args,**kwargs)
            self.journal.mark(self.token,'optimizer_completed');return result
        torch.Tensor.backward=backward;torch.optim.AdamW.step=step
    def run(self,scope,arm,purpose,index,call):
        g.require(self.token is None,'No nested engineering allocation')
        self.token=self.journal.reserve(scope,arm,purpose,index)
        try:return call()
        finally:self.token=None

def save_state(path,state,timing):
    timing.run('checkpoint_save_CPU_canonical',lambda:torch.save(state,path),sync=False)
    return g.file_ref(path),timing.run('complete_state_structural_hash',lambda:e.tree_hash(state),sync=False)

def decode(rep,head,x):
    # No per-row Session.predict/_assert_fixed. Same fixed128 chunk shapes on
    # both sides; surrounding complete-state checks account for all invariants.
    with torch.no_grad():
        prediction=torch.cat([head(rep.encode(chunk)) for chunk in x.split(128)])
    g.require(bool(torch.isfinite(prediction).all() and (prediction>0).all()),'Finite positive FIT-only GPU decode')
    return prediction

def stage0_binding(s,parent,legacy_prediction,timing):
    before=timing.run('stage0_snapshot',s.snapshot)
    prediction=timing.run('GPU_stage0_same_chunk_FIT_decode',lambda:decode(s.rep,s.head,s.fit_x))
    after=timing.run('stage0_snapshot_after_decode',s.snapshot)
    g.require(torch.equal(prediction,legacy_prediction),'Same-GPU inherited parent endpoint decode must be bitwise exact')
    g.require(e.tree_hash(before)==e.tree_hash(after),'Stage0 decode preserves complete state/RNG')
    g.require(e.tree_hash(before['rng'])==e.tree_hash(parent['session']['rng'])
              and torch.equal(before['row_rng'],parent['session']['row_rng']), 'Exact original parent RNG/row generator')
    g.require(e.tree_hash(s.opt.state_dict()['param_groups'][:1])==e.tree_hash(parent['session']['optimizer']['param_groups'])
              and e.tree_hash(s.opt.state_dict()['state'])==e.tree_hash(parent['session']['optimizer']['state']),
              'Exact parent head group/moments6000 before adaptation')
    device_binding={'schema':'actual_GPU_stage0_reference_binding_v1','device':'cuda:0',
         'core_source_sha256':g.CORE_SHA,'parent_checkpoint_sha256':s.binding['parent_checkpoint_sha256'],
         'GPU_reference_cache_sha256':e.tensor_hash(s.reference_cache),
         'GPU_v0_sha256':e.tensor_hash(s.v0),'GPU_v0':float(s.v0),
         'GPU_fixed_hashes':copy.deepcopy(s.fixed_hashes),'GPU_parent_decode_sha256':e.tensor_hash(legacy_prediction),
         'GPU_stage0_decode_sha256':e.tensor_hash(prediction),'stage0_rng_sha256':e.tree_hash(before['rng']),
         'stage0_row_rng_sha256':e.tensor_hash(before['row_rng']),
         'reference_origin':'new actual same-device whole-FIT forward from exact parent; no CPU reference cache reused',
         'decode_chunk_rows':128,'FIT_rows':1468,'inherited_parent_GPU_decode_byteexact':True}
    return before,device_binding

def next_indices(state,n=1468):
    generator=torch.Generator(device='cpu');generator.set_state(state['row_rng'])
    return torch.randperm(n,generator=generator)[:128]

def update_checks(s,result,stage0_fixed):
    g.require(s.fixed_hashes==stage0_fixed and s._fixed_state_hashes()==stage0_fixed,'Fixed statistics/cache/reference/projection unchanged')
    g.require(result['engineering_only'] is True and result['purpose']=='cuda_engineering'
              and result['encoder_optimizer_step']==s.step and result['head_optimizer_step']==6000+s.step,
              'Engineering clocks retain old head6000 and new encoder clocks')
    active=list(s.rep.encoder.parameters())
    g.require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in active)
              and any(bool((p.grad!=0).any()) for p in active),'Supervised finite nonzero encoder gradients')
    g.require(all(bool(torch.isfinite(p).all()) for p in s.parameters),'Finite updated model parameters')
    return {'encoder_gradient_nonzero':True,'active_gradients_finite':True,'parameters_finite':True,
            'fixed_reference_cache_statistics_unchanged':True,'head_counter':6000+s.step,'encoder_counter':s.step}

def oracle_plain(stage0,expected_stage1,fit_x,fit_y,expected_update,timing):
    """Independent literal MAE computation, no core physical_loss or tether.

    One new oracle optimizer step uses exactly the same inherited head state,
    fresh encoder AdamW group, fixed batch, clipping, and RNG. These6 calls are
    separately counted engineering operations, never science or arm progress.
    """
    rep=e.representation_from_state(stage0['model']).to('cuda:0')
    head=e.head_from_state(stage0['head']).to('cuda:0')
    e.apply_runtime({'representation':rep,'head':head},
       {k:{n:v for n,v in values.items() if not n.startswith('reference.')} for k,values in stage0['runtime_state'].items()})
    opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001,foreach=False,fused=False)
    head_opt=copy.deepcopy(stage0['optimizer']);head_opt['param_groups']=head_opt['param_groups'][:1]
    opt.load_state_dict(head_opt)
    group=copy.deepcopy(opt.param_groups[0]);group['params']=list(rep.encoder.parameters());opt.add_param_group(group)
    parameters=list(head.parameters())+list(rep.encoder.parameters())
    generator=torch.Generator(device='cpu');generator.set_state(stage0['row_rng'])
    idx=torch.randperm(len(fit_x),generator=generator)[:128];device_idx=idx.to('cuda:0')
    e.restore_rng(stage0['rng'],'cuda:0')
    rep.train();rep.projection.eval();head.train();opt.zero_grad(set_to_none=True)
    h=rep.encode(fit_x[device_idx]);logits=head.linear(h).double()+head.log_base
    prediction=torch.exp(torch.clamp(logits,min=-6.,max=6.))*head.units
    loss=torch.mean(torch.abs(prediction-fit_y[device_idx].double())/head.units)
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(parameters,5.);opt.step()
    g.require(torch.equal(idx,expected_update['batch_indices']),'Independent oracle matched exact next batch')
    g.require(float(loss.detach())==expected_update['physical_loss'] and float(norm)==expected_update['gradient_norm'],
              'Lambda0 objective and clipped gradient oracle exact')
    g.require(e.tree_hash(rep.state_dict())==e.tree_hash(expected_stage1['model'])
              and e.tree_hash(head.state_dict())==e.tree_hash(expected_stage1['head'])
              and e.tree_hash(opt.state_dict())==e.tree_hash(expected_stage1['optimizer']),
              'Lambda0 independent MAE model/head/AdamW oracle exact')
    oracle_runtime=e.runtime_state({'representation':rep,'head':head})
    expected_runtime={k:{n:v for n,v in values.items() if not n.startswith('reference.')}
                      for k,values in expected_stage1['runtime_state'].items()}
    g.require(e.tree_hash(oracle_runtime)==e.tree_hash(expected_runtime)
              and torch.equal(generator.get_state(),expected_stage1['row_rng'])
              and e.tree_hash(e.capture_rng(device='cuda:0'))==e.tree_hash(expected_stage1['rng']),
              'Independent oracle modes/gradients/next-row-generator/all-RNG exact')
    return {'passed':True,'optimizer_updates':1,'backward_calls':1,'stage0_to_stage1':True,
            'matched_batch_model_head_optimizer_gradients_RNG_exact':True,'independent_literal_MAE':True}

def replay(request_path,request_sha,manifest_path,root_path,root_sha):
    manifest,_=g.guard(manifest_path,root_path,root_sha,'fresh_replay');imports(manifest)
    request=g.load_json(g.checked_ref({'path':str(request_path),'sha256':request_sha}))
    g.require(set(request)==REPLAY_KEYS and request['schema']=='actual_FIT_CUDA_fresh_step1_replay_request_v1',
              'Closed fresh replay request')
    g.require(request['manifest']==g.file_ref(manifest_path) and request['root_guard']==g.file_ref(root_path),
              'Fresh child binds original Root manifest and authorization')
    record=manifest['inputs'][request['record_index']];arm=request['arm']
    g.require(e.ARMS[arm][0]==record['parent_arm'],'Replay exact parent/arm')
    output=Path(request['output_directory'])
    g.require(output.resolve().is_relative_to(Path(manifest['output_directory']).resolve()) and output.is_dir()
              and output.name==record['scope']+'__'+arm,'Fresh decoder writes only same exact allocated arm directory')
    timing=Timings();values=inputs(record)
    admission=engine_admission(manifest,record['scope'],arm)
    e.validate_admission(admission,'cuda_engineering',arm,'cuda:0',values[4],2)
    s=timing.run('fresh_GPU_constructor_reference',lambda:session(values,arm,admission),sync=False);timing.fixed_instrument(s)
    g.require(s._fixed_state_hashes()==request['stage0_device_binding']['GPU_fixed_hashes'],
              'Fresh same-GPU cache/statistics recomputation exact; CPU cache forbidden')
    stage1=torch.load(g.checked_ref(request['stage1']),map_location='cpu',weights_only=False)
    stage2=torch.load(g.checked_ref(request['expected_stage2']),map_location='cpu',weights_only=False)
    g.require(e.tree_hash(stage1)==request['stage1_state_sha256'] and stage1['step']==1
              and e.tree_hash(stage2)==request['expected_stage2_state_sha256'] and stage2['step']==2,'Saved nonzero-state replay clocks/hash')
    timing.run('fresh_complete_step1_restore',lambda:s.restore(stage1))
    restored=timing.run('fresh_restored_step1_snapshot',s.snapshot)
    g.require(e.tree_hash(restored)==e.tree_hash(stage1),'Complete nonzero model/head/optimizer/gradients/RNG exact after restore')
    # Saved snapshots are CPU-canonical; validate LIVE CUDA optimizer moments
    # against LIVE CUDA parameters. Complete saved digest equality above and
    # core.restore's CPU-descriptor checks independently bind saved moments.
    e.validate_adam_state(s.opt.state_dict(),[list(s.head.named_parameters()),list(s.rep.encoder.named_parameters())],[6001,1])
    expected_indices=next_indices(stage1)
    counter=ExecutionCounter(g.BudgetJournal(manifest['output_directory']));counter.install()
    result=timing.run('fresh_replayed_step2_update',lambda:counter.run(record['scope'],arm,'fresh_replay',1,s.update))
    g.require(torch.equal(result['batch_indices'],expected_indices)
              and e.tree_hash(e.cpu_tree(result))==request['expected_update']['tree_sha256'],'Fresh next batch/update diagnostic exact')
    checks=update_checks(s,result,request['stage0_device_binding']['GPU_fixed_hashes'])
    actual=timing.run('fresh_step2_snapshot',s.snapshot)
    g.require(e.tree_hash(actual)==e.tree_hash(stage2),'Fresh nextstep complete model/optimizer/RNG/runtime/ledger byteexact')
    actual_ref,actual_sha=save_state(output/'fresh_replay_step2.pt',actual,timing)
    report={'schema':'actual_FIT_CUDA_fresh_step1_replay_result_v1','passed':True,'scope':record['scope'],'arm':arm,
            'step1_complete_restore_exact':True,'nonzero_encoder_moments_restored':True,
            'next_batch_update_model_head_optimizer_RNG_reference_grads_exact':True,
            'checkpoint':actual_ref,'state_sha256':actual_sha,'checks':checks,'timing':timing.summary(),
            'actual_new_engineering_optimizer_updates':1,'actual_new_engineering_backward_calls':1,'research_updates':0}
    g.write_new(output/'FRESH_REPLAY_RESULT.json',report)
    print(json.dumps({'passed':True,'arm':arm,'fresh_replay_updates':1,'research_updates':0}))

def main(manifest_path,root_path,root_sha):
    manifest,root=g.guard(manifest_path,root_path,root_sha,'main');imports(manifest)
    output=Path(manifest['output_directory']);g.require(not output.exists(),'One new Root-bound engineering attempt; existing outputs cannot relaunch')
    output.mkdir(parents=True);journal=g.BudgetJournal(output);counter=ExecutionCounter(journal);counter.install()
    started=time.perf_counter();rows=[];gpu_identity=None
    try:
        # Validate all engine admission refs before the first CUDA initialization.
        input_values=[inputs(record) for record in manifest['inputs']]
        for record,values in zip(manifest['inputs'],input_values):
            prefix=record['parent_arm'].split('_')[0]
            for suffix in ('tether','plain'):
                arm=prefix+'_'+suffix
                e.validate_admission(engine_admission(manifest,record['scope'],arm),'cuda_engineering',arm,'cuda:0',values[4],2)
        g.require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Actual single CUDA device; no CPU fallback')
        torch.cuda.set_device(0)
        gpu_identity={'name':torch.cuda.get_device_name(0),'capability':list(torch.cuda.get_device_capability(0)),
                      'torch_version':str(torch.__version__),'numpy_version':str(np.__version__),
                      'CUDA_runtime_version':torch.version.cuda,'visible_devices':torch.cuda.device_count()}
        for record_index,(record,values) in enumerate(zip(manifest['inputs'],input_values)):
            parent=values[0];prefix=record['parent_arm'].split('_')[0];pair=[]
            timing_parent=Timings()
            legacy_rep=e.representation_from_state(parent['session']['representation']).to('cuda:0')
            legacy_head=e.head_from_state(parent['session']['head']).to('cuda:0')
            e.apply_runtime({'representation':legacy_rep,'head':legacy_head},parent['runtime_state'])
            legacy_prediction=timing_parent.run('same_GPU_parent_endpoint_FIT_decode',lambda:decode(legacy_rep,legacy_head,values[1].to('cuda:0')))
            for suffix in ('tether','plain'):
                arm=prefix+'_'+suffix;arm_dir=output/(record['scope']+'__'+arm);arm_dir.mkdir();timing=Timings()
                s=timing.run('GPU_constructor_and_actual_reference_cache',lambda:session(values,arm,
                         engine_admission(manifest,record['scope'],arm)),sync=False);timing.fixed_instrument(s)
                stage0,device_binding=stage0_binding(s,parent,legacy_prediction,timing);pair.append(copy.deepcopy(stage0))
                g.write_new(arm_dir/'GPU_STAGE0_BINDING.json',device_binding)
                stage0_ref,stage0_sha=save_state(arm_dir/'stage0.pt',stage0,timing)
                result1=timing.run('main_step1_update',lambda:counter.run(record['scope'],arm,'main',1,s.update))
                checks1=update_checks(s,result1,device_binding['GPU_fixed_hashes'])
                stage1=timing.run('main_step1_snapshot',s.snapshot)
                stage1_ref,stage1_sha=save_state(arm_dir/'stage1.pt',stage1,timing)
                result2=timing.run('main_step2_update',lambda:counter.run(record['scope'],arm,'main',2,s.update))
                checks2=update_checks(s,result2,device_binding['GPU_fixed_hashes'])
                stage2=timing.run('main_step2_snapshot',s.snapshot)
                stage2_ref,stage2_sha=save_state(arm_dir/'stage2.pt',stage2,timing)
                oracle=None
                if suffix=='plain':
                    oracle=timing.run('independent_lambda0_MAE_oracle_step',lambda:counter.run(record['scope'],arm,'plain_oracle',1,
                         lambda:oracle_plain(stage0,stage1,s.fit_x,s.fit_y,result1,timing)))
                request={'schema':'actual_FIT_CUDA_fresh_step1_replay_request_v1','manifest':g.file_ref(manifest_path),
                         'root_guard':g.file_ref(root_path),'record_index':record_index,'arm':arm,'stage1':stage1_ref,
                         'stage1_state_sha256':stage1_sha,'expected_stage2':stage2_ref,'expected_stage2_state_sha256':stage2_sha,
                         'expected_update':{'tree_sha256':e.tree_hash(e.cpu_tree(result2))},
                         'stage0_device_binding':device_binding,'output_directory':str(arm_dir)}
                request_ref=g.write_new(arm_dir/'FRESH_REPLAY_REQUEST.json',request)
                command=[sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),'--manifest',str(manifest_path),
                         '--root-guard',str(root_path),'--root-guard-sha256',root_sha,
                         '--replay-request',request_ref['path'],'--replay-request-sha256',request_ref['sha256']]
                process=timing.run('fresh_subprocess_restore_replay_total',lambda:subprocess.run(command,
                                  capture_output=True,text=True,encoding='utf-8'),sync=False)
                g.write_new(arm_dir/'FRESH_PROCESS_LOG.json',{'returncode':process.returncode,'stdout':process.stdout,'stderr':process.stderr})
                g.require(process.returncode==0,'Fresh process restore/replay failed; preserve state and log, no automatic retry')
                fresh=g.load_json(arm_dir/'FRESH_REPLAY_RESULT.json');g.require(fresh['passed'] is True,'Fresh process actual result')
                # Oracle used different global RNG; restore terminal main state
                # explicitly before checking main invariants and further decode.
                timing.run('restore_main_terminal_after_oracle',lambda:s.restore(stage2))
                row={'scope':record['scope'],'arm':arm,'passed':True,'parent_checkpoint':record['parent_checkpoint'],
                     'GPU_stage0_binding':g.file_ref(arm_dir/'GPU_STAGE0_BINDING.json'),
                     'stage0_checkpoint':stage0_ref,'stage0_state_sha256':stage0_sha,
                     'stage1_checkpoint':stage1_ref,'stage1_state_sha256':stage1_sha,
                     'stage2_checkpoint':stage2_ref,'stage2_state_sha256':stage2_sha,
                     'main_checks':[checks1,checks2],'independent_plain_MAE_oracle':oracle,
                     'fresh_replay':g.file_ref(arm_dir/'FRESH_REPLAY_RESULT.json'),'timing':timing.summary(),
                     'parent_decode_timing':timing_parent.summary(),'main_actual_updates':2,'fresh_actual_replay_updates':1,
                     'oracle_actual_updates':1 if suffix=='plain' else 0,
                     'main_terminal_ledger':stage2['engineering_ledger'],
                     'receipt_warning':'Instance max_updates2; main2 plus counterfactual fresh replay1 are3 actual operations for this arm.'}
                g.write_new(arm_dir/'ARM_ENGINEERING_RECEIPT.json',row);rows.append(row)
            for state in pair:
                state.pop('arm');state.pop('lambda_weight');state.pop('admission_sha256')
            g.require(e.tree_hash(pair[0])==e.tree_hash(pair[1]),'Same-parent 2x2 initial state exact except declared arm/lambda/admission identity')
        counts=journal.summary()
        g.require(counts['reserve']==counts['backward_started']==counts['backward_completed']
                  ==counts['optimizer_started']==counts['optimizer_completed']==42
                  and counts['by_purpose']=={'main':24,'fresh_replay':12,'plain_oracle':6},'Actual aggregate42 engineering counts exact')
        g.require(e.source_bundle_hash()==g.CORE_SHA and g.bundle_sha()==root['runner_source_sha256'],'Sources remain exact throughout engineering')
        elapsed=time.perf_counter()-started
        report={'schema':'bounded_actual_FIT_CUDA_engineering_result_v1','passed':True,
                'status':'ACTUAL_CUDA_ENGINEERING_ONLY_NO_SCIENTIFIC_TRAINING','at_utc':datetime.now(timezone.utc).isoformat(),
                'proposal_sha256':g.PROPOSAL_SHA,'core_source_sha256':g.CORE_SHA,'runner_source_sha256':g.bundle_sha(),
                'manifest':g.file_ref(manifest_path),'root_guard':g.file_ref(root_path),'rows':rows,'gpu_runtime':gpu_identity,
                'budget':g.BUDGET,'actual_operation_ledger':counts,'budget_journal':g.file_ref(journal.journal),
                'wall_seconds':elapsed,'aggregate_engineering_updates_per_wall_second':42/elapsed,
                'main_update_wall_seconds':sum(v['timing'].get(label,{}).get('wall_seconds',0.) for v in rows
                     for label in ('main_step1_update','main_step2_update')),
                'truth_reads':0,'query_features_read':False,'query_truth_read':False,'official_score_read':False,
                'CPU_reference_cache_used_as_GPU_evidence':False,'research_updates':0,'new_freeze_written':False,
                'scientific_admission_written':False,'CUDA_passed_gate_written':False,
                'model_performance_conclusion':None,'automatic_retry':False}
        # This is an engineering result, never a gate/admission. Root evaluates
        # actual artifacts independently before creating any future CUDA gate.
        g.write_new(output/'CUDA_ENGINEERING_RESULT.json',report)
        print(json.dumps({'passed':True,'actual_engineering_updates':42,'research_updates':0,'output':str(output)}))
    except BaseException as error:
        failure={'schema':'bounded_actual_FIT_CUDA_engineering_failed_v1','passed':False,
                 'status':'ENGINEERING_FAILURE_NOT_MODEL_NEGATIVE_RESULT','error_type':type(error).__name__,
                 'error':str(error),'traceback':traceback.format_exc(),'completed_arm_receipts':len(rows),
                 'actual_operation_ledger':journal.summary(),'research_updates':0,'automatic_retry':False,
                 'gpu_runtime':gpu_identity,'wall_seconds':time.perf_counter()-started,'model_performance_conclusion':None}
        g.write_new(output/'CUDA_ENGINEERING_FAILED.json',failure);raise

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',required=True);parser.add_argument('--root-guard',required=True)
    parser.add_argument('--root-guard-sha256',required=True)
    parser.add_argument('--replay-request');parser.add_argument('--replay-request-sha256')
    args=parser.parse_args()
    if args.replay_request:
        g.require(args.replay_request_sha256 is not None,'Fresh replay request actual file hash required')
        replay(Path(args.replay_request),args.replay_request_sha256,Path(args.manifest),Path(args.root_guard),args.root_guard_sha256)
    else:
        g.require(args.replay_request_sha256 is None,'No orphan replay hash')
        main(Path(args.manifest),Path(args.root_guard),args.root_guard_sha256)
