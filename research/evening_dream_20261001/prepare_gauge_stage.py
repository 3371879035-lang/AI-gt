"""Open an independent finite gauge-invariant function-profile hypothesis."""
from pathlib import Path
import shutil,json
ROOT=Path(__file__).resolve().parent
cache=ROOT/'gauge_signature_cache_v16';stage=ROOT/'gauge_context_v16'
for d in (cache,stage):
    if d.exists():raise FileExistsError('Preserve existing stage')
    d.mkdir();shutil.copy2(ROOT/'SETTINGS.json',d/'SETTINGS.json')
prior=ROOT/'channel_signature_cache_v15'
for name in ('common.py','resource_runner.py'):shutil.copy2(prior/name,cache/name)
text=(prior/'cache.py').read_text('utf-8').replace('INNER_CHANNEL_SIGNATURE_READY','INNER_GAUGE_SIGNATURE_READY')
text=text.replace("jid='effect_'","jid='gauge_'").replace("script='effect_worker.py'","script='gauge_worker.py'")
text=text.replace('lawful_expert_channel_signature_cache','lawful_expert_gauge_signature_cache').replace('ready_for_independent_frozen_channel_context_model','ready_for_independent_frozen_gauge_context_model')
(cache/'cache.py').write_text(text,'utf-8')
text=(prior/'effect_worker.py').read_text('utf-8')
text=text.replace('from common import read,write,sha,block_network,disjoint','from common import read,write,sha,block_network,disjoint\nfrom gauge_profile import centered_profile')
needle='outputs.append(yy.numpy());pieces.append(channel.numpy())'
replacement='''outputs.append(yy.numpy())
                def channels(a):
                    with torch.no_grad():
                        hidden=model.backbone(a)
                        return torch.einsum('bfh,fho->bfo',hidden,model.median_head.weight)[:,:,0]/np.sqrt(hidden.shape[1])
                pair_positions=[(p['input_features'].index(a),p['input_features'].index(b)) for a,b in p['pair_names']]
                profile=centered_profile(xx,channels,len(p['input_features']),pair_positions)
                if not torch.equal(centered_profile(torch.zeros_like(xx[:1]),channels,len(p['input_features']),pair_positions),torch.zeros_like(profile[:1])):raise ValueError('Zero-origin effect invariant failed')
                pieces.append(profile.numpy())'''
if text.count(needle)!=1:raise ValueError('Worker modification not unique')
text=text.replace(needle,replacement).replace("named_channels=len(signature_names),elapsed_seconds=","named_channels=len(signature_names),representation='zero-centered main effects and ANOVA pair effects',zero_origin_exact=True,elapsed_seconds=")
(cache/'gauge_worker.py').write_text(text,'utf-8')
prior=ROOT/'channel_context_v15'
for p in prior.glob('*.py'):shutil.copy2(p,stage/p.name)
text=(prior/'controller.py').read_text('utf-8')
text=text.replace("prior=ROOT.parent/'sensitivity_context_v14';cache=ROOT.parent/'channel_signature_cache_v15'","prior=ROOT.parent/'channel_context_v15';cache=ROOT.parent/'gauge_signature_cache_v16'")
text=text.replace('INNER_CHANNEL_SIGNATURE_READY','INNER_GAUGE_SIGNATURE_READY').replace('channel_context_structural_search','gauge_context_structural_search').replace('NEW_CHANNEL_CONTEXT_BATCH_COMPLETED','NEW_GAUGE_CONTEXT_BATCH_COMPLETED').replace('CHANNEL_CONTEXT_COMPLETED_NEEDS_SUPERVISOR','GAUGE_CONTEXT_COMPLETED_NEEDS_SUPERVISOR')
(stage/'controller.py').write_text(text,'utf-8')
text=(prior/'check_actual_control.py').read_text('utf-8').replace('channel_signature_cache_v15/READY.json','gauge_signature_cache_v16/READY.json')
(stage/'check_actual_control.py').write_text(text,'utf-8')
print('V16 source prepared, cache and model not yet started')
