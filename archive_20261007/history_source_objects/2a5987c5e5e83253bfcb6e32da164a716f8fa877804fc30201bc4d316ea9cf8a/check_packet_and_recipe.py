"""Necessary full-FIT constructor/load/isolation check, zero optimizer updates."""
import ast
import copy
import json
from pathlib import Path
import torch
from source.engine import FreshTraining, configure
from source.packet_contract import validate_packet, sha, tree_hash, write_new

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent

def must_reject(packet, label):
    try:
        validate_packet(packet)
    except ValueError:
        return label
    raise AssertionError('Invalid packet accepted: ' + label)

def main():
    assert not (HERE/'PACKET_AND_RECIPE_GATE.json').exists()
    sources = {('source/'+name):sha(HERE/'source'/name)
               for name in ['__init__.py','model.py','engine.py','packet_contract.py']}
    for name in ['__init__.py','model.py','engine.py']:
        assert (HERE/'source'/name).read_bytes() == (STUDY/'source'/name).read_bytes()
    before = (STUDY/'source/packet_contract.py').read_text(encoding='utf-8')
    after = (HERE/'source/packet_contract.py').read_text(encoding='utf-8')
    old = "    require(p['scope'] in {f'repeat_f{i}_inner' for i in range(3)}, 'Own-inner scope only')"
    new = "    require(p['scope'] == 'official_full_train_test' and len(p['fit_ids']) == 2754 and len(p['query_ids']) == 322, 'Explicit official full-FIT diagnostic scope only')"
    assert before.count(old) == 1 and after == before.replace(old,new)
    for name in sources: ast.parse((HERE/name).read_text(encoding='utf-8'))
    manifest = json.loads((HERE/'DATA_MANIFEST.json').read_text(encoding='utf-8'))
    assert sha(HERE/'input_packet.pt') == manifest['packet_sha256']
    packet = torch.load(HERE/'input_packet.pt',map_location='cpu',weights_only=False)
    validate_packet(packet)
    refused = []
    altered = copy.deepcopy(packet); altered['query_y'] = torch.ones((322,2),dtype=torch.float64)
    refused.append(must_reject(altered,'extra query target field'))
    altered = copy.deepcopy(packet); altered['fit_ids'] = list(reversed(altered['fit_ids']))
    refused.append(must_reject(altered,'FIT ID metadata overwrite'))
    altered = copy.deepcopy(packet); altered['fit_y_physical'][0,0] *= 1.01
    refused.append(must_reject(altered,'FIT label drift'))
    configure(2)
    model = FreshTraining(packet,'tabm_mini_deepen',seed=263103,device='cpu',
        packet_sha256=manifest['packet_sha256'],source_hashes=sources)
    state = model.state(); digest = tree_hash(state)
    restored = FreshTraining(packet,'tabm_mini_deepen',seed=263103,device='cpu',
        packet_sha256=manifest['packet_sha256'],source_hashes=sources,resume=state)
    assert tree_hash(restored.state()) == digest and restored.steps == 0
    prediction = restored.predict()
    reverse = restored.predict(packet['query_x22'].flip(0)).flip(0)
    singleton = restored.predict(packet['query_x22'][:1])
    assert torch.allclose(prediction,reverse,rtol=2e-5,atol=2e-6)
    assert torch.allclose(prediction[:1],singleton,rtol=2e-5,atol=2e-6)
    assert tree_hash(restored.state()) == digest
    # In-memory counterfactual query X, not a differently hash-validated release.
    altered = copy.deepcopy(packet); altered['query_x22'][:,:21] *= .5
    changed = FreshTraining(altered,'tabm_mini_deepen',seed=263103,device='cpu',
        packet_sha256=manifest['packet_sha256'],source_hashes=sources)
    assert tree_hash(changed.state()) == digest
    assert not torch.cuda.is_initialized()
    write_new(HERE/'PACKET_AND_RECIPE_GATE.json',{'schema':'diagnostic_time_mini_packet_recipe_gate_v1',
        'passed':True,'source_hashes':sources,'packet_sha256':manifest['packet_sha256'],
        'data_manifest_sha256':sha(HERE/'DATA_MANIFEST.json'),
        'model_and_engine_byteexact_to_completed_inner_recipe':True,
        'only_source_difference':'packet scope/count guard for official full2754/test322',
        'cold_parameter_sha256':model.initial_parameter_sha256,'complete_step0_state_sha256':digest,
        'complete_state_restore_byteexact':True,'query_X_change_leaves_initial_training_state_exact':True,
        'inference_grouping_tolerance_passed':True,'inference_training_state_unchanged':True,
        'schema_rejections':refused,'models_constructed_CPU':3,
        'actual_AdamW_updates':0,'actual_backward_calls':0,'GPU_context_created':False,
        'test_targets_read':False,'research_score_computed':False,
        'fullfit_launch_authorized_by_this_gate':False})

if __name__ == '__main__': main()
