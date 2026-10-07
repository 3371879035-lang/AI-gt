"""Actual scoped packet/preprocessing checks, zero model optimizer/inference."""
from pathlib import Path
from datetime import datetime,timezone
import copy,json
import torch
from packet_contract import load,validate,sha,require,ids_sha
from feature_model import FitPreprocessor,state_hash,tensor_hash

torch.set_num_threads(1);torch.set_num_interop_threads(1)
HERE=Path(__file__).resolve().parent
amend=json.loads((HERE/'RAW_COORDINATE_AMENDMENT.json').read_text(encoding='utf-8'))
assert sha(HERE/'RAW_COORDINATE_AMENDMENT.json')=='04ef3a782073c6b993af44a115e5a12b69831e120811e1a422492c1728e74c45'
rows=[];negative=[]
def reject(name,fn):
    try:fn()
    except ValueError as e:negative.append(dict(name=name,passed=True,reason=str(e)));return
    raise AssertionError('Packet negative accepted: '+name)
for scope,ref in amend['separated_packets'].items():
    assert sha(ref['path'])==ref['sha256'];m=json.loads(Path(ref['path']).read_text(encoding='utf-8'))
    packets={k:load(v['path'],v['sha256'],k) for k,v in m['files'].items()}
    f,t,q=packets['features'],packets['targets'],packets['query']
    assert f['fit_ids']==t['fit_ids'] and not set(f['fit_ids'])&set(q['query_ids'])
    before_file={k:sha(v['path']) for k,v in m['files'].items()}
    prep=FitPreprocessor(f['raw_fit_x22']);before_state=state_hash(prep.state_dict())
    fit_transformed=prep(f['raw_fit_x22']);query_transformed=prep(q['raw_query_x22'])
    assert fit_transformed.shape==(1468,23) and query_transformed.shape==(368,23)
    assert bool(torch.isfinite(fit_transformed).all() and torch.isfinite(query_transformed).all())
    assert bool((fit_transformed[:,-2:].sum(1)==1).all() and (query_transformed[:,-2:].sum(1)==1).all())
    assert state_hash(prep.state_dict())==before_state
    # Query transforms neither fit statistics nor update module buffers.
    assert before_file=={k:sha(v['path']) for k,v in m['files'].items()}
    leaked=copy.deepcopy(f);leaked['fit_y_physical']=torch.zeros(1468,2)
    reject(scope+'_target_extra_in_SSL_feature_packet',lambda:validate(leaked,'features'))
    leaked_query=copy.deepcopy(f);leaked_query['query_x22']=q['raw_query_x22']
    reject(scope+'_query_extra_in_SSL_feature_packet',lambda:validate(leaked_query,'features'))
    wrong=copy.deepcopy(f);wrong['fit_ids']=wrong['fit_ids'][::-1]
    reject(scope+'_ordered_FIT_ID_drift',lambda:validate(wrong,'features'))
    clipped=copy.deepcopy(f);clipped['coordinate_contract']['clipping']=8
    reject(scope+'_legacy_clipped_coordinate_alias',lambda:validate(clipped,'features'))
    mislabeled=copy.deepcopy(t);mislabeled['query_targets']=torch.zeros(368,2)
    reject(scope+'_querytruth_extra_in_head_targets',lambda:validate(mislabeled,'targets'))
    wrongscope=copy.deepcopy(q);wrongscope['scope']='original689'
    reject(scope+'_outer_query_scope',lambda:validate(wrongscope,'query'))
    rows.append(dict(scope=scope,manifest_sha256=ref['sha256'],FIT_rows=1468,query_rows=368,
        ordered_FIT_ids_sha256=f['ordered_ids_sha256'],ordered_query_ids_sha256=q['ordered_ids_sha256'],
        preprocessing_FIT_only_state_sha256=before_state,constant_FIT_fields=int(prep.constant.sum()),
        query_transform_state_unchanged=True,all_three_packet_files_unchanged=True,
        features_contain_only_declared_feature_keys=True,head_targetIDs_sameorderedFIT=True,
        official_target_exact_to_prior_source=m['provenance']['exact_old_FIT_target_tensor'],
        querytruth_parsed=False,original689_values_parsed=False,
        model_encoder_or_head_constructed=False,optimizer_updates=0))
gate=dict(schema='actual_raw_FIT_separated_packet_preprocessing_gate_v1',at_utc=datetime.now(timezone.utc).isoformat(),
    passed=True,raw_coordinate_amendment_sha256=sha(HERE/'RAW_COORDINATE_AMENDMENT.json'),
    rows=rows,negative_checks=negative,sources={n:sha(HERE/n) for n in ('packet_builder.py','packet_contract.py','feature_model.py','check_raw_packets.py')},
    actual_optimizer_updates=0,actual_backward_calls=0,CUDA_calls=0,
    raw_packet_only_gate_not_full_worker_resume_or_admission=True,query_labels_read=False,
    production_worker_controller_or_saved_audit_executed=False)
out=HERE/'RAW_PACKET_GATE.json';require(not out.exists(),'Preserve old gate')
out.write_text(json.dumps(gate,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(path=str(out),sha256=sha(out),passed=True,negative_checks=len(negative),updates=0),ensure_ascii=False))
