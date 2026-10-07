"""Pure local config/mirror/projection assembly; no SSH, runtime or model.

An initial source contract may deliberately lack late Root admission refs.
After Root admission, supply the final contract in a new assembly directory.
The native projection excludes that final contract's file hash, so it stays
identical and avoids a Root -> final-contract -> Root byte-hash cycle.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath

import control_schema as s
from warm_runtime_adapter import CORE_NAMES, NATIVE_NAMES, runtime_projection, write_once

HERE=Path(__file__).resolve().parent
INPUT_KEYS={'schema','source_contract','final_contract','allowed_workspace','remote_root',
    'remote_python','remote_freeze','task_remote','run_directory','metric_bindings',
    'T2_reference_records','explicit_files'}


def assemble(input_value,output_dir):
    s.closed(input_value,INPUT_KEYS,'pure native assembly input')
    s.require(input_value['schema']=='warm_native_assembly_input_v1','Assembly input schema')
    workspace=Path(input_value['allowed_workspace']).resolve()
    output=Path(output_dir).resolve();run=Path(input_value['run_directory']).resolve()
    s.require(output.is_relative_to(HERE) and not output.exists(),'Only new controller-owned assembly output')
    s.require(run.is_relative_to(HERE) and run.name.startswith('runtime_warm_') and not run.exists(),'Unique future runtime directory')
    remote=PurePosixPath(input_value['remote_root'])
    s.require(remote.is_absolute() and '..' not in remote.parts,'Canonical remote root')
    remote_freeze=PurePosixPath(input_value['remote_freeze'])
    s.require(remote_freeze.is_relative_to(remote) and '..' not in remote_freeze.parts,'Own immutable remote freeze path')
    for name in ('source_contract','task_remote','metric_bindings','T2_reference_records'):
        s.ref(input_value[name],name,True)
    source=s.read_json(input_value['source_contract']['path'])
    s.require(source.get('schema')=='warm_adaptation_study_contract_v1'
              and source.get('simulation_only') is False,'Production source contract preview required; no synthetic promotion')
    s.hash_map(source['study_binding'],s.STUDY_KEYS,'preview study binding')
    s.require(input_value['metric_bindings']['sha256']==source['local_metric_bindings_sha256'],'Only frozen local metric metadata')
    chosen=input_value['final_contract'] or input_value['source_contract']
    s.ref(chosen,'chosen contract',True)
    contract=s.read_json(chosen['path'])
    # Only the late Root/engine refs may differ between preview and final body.
    ignored={'root_live_admission','engine_admissions'}
    s.require({k:v for k,v in source.items() if k not in ignored}
              =={k:v for k,v in contract.items() if k not in ignored}, 'Final contract changed nonlate training/runtime facts')
    s.require(isinstance(input_value['explicit_files'],list) and input_value['explicit_files'],'Explicit named remote/local artifacts')
    fixed={};expected={}
    for item in input_value['explicit_files']:
        s.closed(item,{'remote_path','local_path','sha256'},'explicit artifact mirror entry')
        logical=PurePosixPath(item['remote_path']);local=Path(item['local_path']).resolve()
        s.require(logical.is_absolute() and '..' not in logical.parts and logical.is_relative_to(remote),'Original logical artifact outside own phase')
        s.require(local.is_relative_to(workspace) and local.is_file() and not Path(item['local_path']).is_symlink()
            and 'metric_only' not in local.parts,'Mirror list may not contain local truth or escaped paths')
        s.require(s.hash64(item['sha256']) and s.file_sha(local)==item['sha256'],'Explicit mirror artifact bytes')
        key=str(logical)
        if key in fixed:s.require(fixed[key]==str(local) and expected[key]==item['sha256'],'Conflicting duplicate alias')
        fixed[key]=str(local);expected[key]=item['sha256']
    s.require(str(remote_freeze) in fixed and expected[str(remote_freeze)]==source['study_binding']['freeze_sha256'],'Actual WholeFREEZE mapped bytes')
    freeze=s.read_json(fixed[str(remote_freeze)])
    s.require(freeze.get('schema')=='warm_adaptation_source_freeze_v1' and freeze.get('status')=='valid'
        and freeze.get('simulation_only') is False and 'freeze_sha256' not in freeze['study_binding']
        and 'root_live_admission' not in freeze and 'engine_admissions' not in freeze
        and dict(freeze['study_binding'],freeze_sha256=expected[str(remote_freeze)])==source['study_binding'], 'WholeFREEZE nonself exact preview identity')
    controller_hashes={n:s.file_sha(HERE/n) for n in CORE_NAMES}
    s.require(controller_hashes=={n:r['sha256'] for n,r in source['controller_source_files'].items()},'Strict controller source drift')
    native_hashes={n:s.file_sha(HERE/n) for n in NATIVE_NAMES}
    policy={'schema':'warm_artifact_mirror_policy_v1','remote_root':str(remote),'local_mirror':str(run/'mirror'),
        'allowed_workspace':str(workspace),'fixed_paths':fixed}
    output.mkdir(parents=True,exist_ok=False)
    policy_ref=write_once(output/'MIRROR_POLICY.json',policy)
    config={'schema':'warm_native_runtime_config_v1','contract':chosen,'source_hashes':controller_hashes,
        'native_source_hashes':native_hashes,'mirror_policy':policy_ref,
        'transport':{'remote_root':str(remote),'remote_python':input_value['remote_python'],
            'remote_freeze':str(remote_freeze),'task_remote':input_value['task_remote'],'device':'cuda:0'},
        'metric_bindings':input_value['metric_bindings'],'T2_reference_records':input_value['T2_reference_records'],
        'run_directory':str(run)}
    projection=runtime_projection(config,contract)
    config_ref=write_once(output/('CONFIG.json' if input_value['final_contract'] else 'CONFIG_PREVIEW.json'),config)
    projection_ref=write_once(output/'NATIVE_PROJECTION.json',projection)
    # These expected hashes are not in the path-only policy, avoiding a late Root
    # file hash inside the admission's own projection. Every actual read still
    # checks the expected SHA supplied by its canonical original ref.
    inventory_ref=write_once(output/'MAPPED_FILE_INVENTORY.json',{'schema':'warm_explicit_mirror_inventory_v1',
        'files':input_value['explicit_files'],'query_truth_included':False,'remote_transfers':0})
    receipt={'schema':'warm_native_pure_config_assembly_v1',
        'status':'final_config_created_no_runtime_construction' if input_value['final_contract'] else 'preview_ready_waiting_late_Root_final_contract',
        'source_contract':input_value['source_contract'],'chosen_contract':chosen,
        'config':config_ref,'mirror_policy':policy_ref,'native_projection':projection_ref,
        'native_runtime_projection_sha256':s.digest(projection),'native_source_hashes':native_hashes,
        'mapped_file_inventory':inventory_ref,'mapped_file_count':len(fixed),
        'actual_model_constructions':0,'actual_updates':0,'actual_backward_calls':0,
        'SSH_calls':0,'actual_child_launches':0,'truth_array_reads':0,
        'final_config_requires_Root_production_preflight':True,'runtime_directory_created':False,
        'Root_required_fields':{'native_source_hashes':native_hashes,'native_runtime_projection_sha256':s.digest(projection)},
        'DAG':'WholeFREEZE -> model views and native projection -> oneRoot -> final contract/config. native projection excludes final contract file SHA and late Root/engine admission hashes.'}
    return write_once(output/'ASSEMBLY_RECEIPT.json',receipt)


def main():
    p=argparse.ArgumentParser(description='Pure local mirror/config assembly; never starts runtime')
    p.add_argument('--input-json',required=True);p.add_argument('--input-sha256',required=True);p.add_argument('--output-dir',required=True)
    args=p.parse_args();s.ref({'path':args.input_json,'sha256':args.input_sha256},'assembly input',True)
    print(json.dumps(assemble(s.read_json(args.input_json),args.output_dir),ensure_ascii=False))


if __name__=='__main__':main()
