"""Prepare label-blind function-profile refits; never choose from outer labels."""
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parent
cache=ROOT/'channel_outer_cache_v15';verify=ROOT/'channel_verification_v15'
for p in (cache,verify):
    if p.exists():raise FileExistsError('Preserve existing outer preparation')
    p.mkdir();shutil.copy2(ROOT/'SETTINGS.json',p/'SETTINGS.json')
prior=ROOT/'sensitivity_outer_cache_v14'
for name in ('common.py','resource_runner.py'):shutil.copy2(prior/name,cache/name)
shutil.copy2(ROOT/'channel_signature_cache_v15/effect_worker.py',cache/'effect_worker.py')
text=(prior/'cache.py').read_text('utf-8')
inner=(ROOT/'channel_signature_cache_v15/cache.py').read_text('utf-8')
assembly=inner[inner.index('def assemble(s):'):inner.index('\ndef run():')]
assembly=assembly.replace('INNER_CHANNEL_SIGNATURE_READY','OUTER_CHANNEL_SIGNATURE_BLIND_READY').replace('outer_and_confirmation_absent=True','outer_query_targets_absent=True,confirmation_not_opened=True')
text=text[:text.index('def assemble(s):')]+assembly+text[text.index('\ndef run():'):]
text=text.replace("jid='jac_'","jid='effect_'").replace("script='gradient_worker.py'","script='effect_worker.py'").replace('lawful_expert_input_sensitivity_cache','lawful_expert_channel_outer_cache').replace('ready_for_independent_frozen_sensitivity_model','ready_for_independent_frozen_channel_refits')
(cache/'cache.py').write_text(text,'utf-8')
prior=ROOT/'sensitivity_verification_v14'
for p in prior.glob('*.py'):shutil.copy2(p,verify/p.name)
for name in ('channel_context_model.py','test_channel.py'):shutil.copy2(ROOT/'channel_context_v15'/name,verify/name)
text=(prior/'verify.py').read_text('utf-8')
for old,new in [('from sensitivity_context_model import','from channel_context_model import'),("SEARCH=ROOT.parent/'sensitivity_context_v14'","SEARCH=ROOT.parent/'channel_context_v15'"),('SENSITIVITY_CONTEXT_COMPLETED_NEEDS_SUPERVISOR','CHANNEL_CONTEXT_COMPLETED_NEEDS_SUPERVISOR'),('sensitivity_outer_cache_v14/READY.json','channel_outer_cache_v15/READY.json'),('OUTER_SENSITIVITY_BLIND_READY','OUTER_CHANNEL_SIGNATURE_BLIND_READY'),('SENSITIVITY_CONTEXT_MATCHED_OUTER_COMPLETED','CHANNEL_CONTEXT_MATCHED_OUTER_COMPLETED')]:text=text.replace(old,new)
(verify/'verify.py').write_text(text,'utf-8')
text=(prior/'verification_worker.py').read_text('utf-8')
text=text.replace('from sensitivity_context_model import SensitivityModel,optimize as optimize_sensitivity','from channel_context_model import ChannelModel,optimize as optimize_channel')
text=text.replace("FIELDS.add('episode_count')","FIELDS.update(('episode_count','signature_names'))")
text=text.replace("prefix+'_sensitivity'","prefix+'_signature'").replace("'geometry' in graph","'view' in graph").replace("'geometry' in j['graph']","'view' in j['graph']").replace('SensitivityModel(graph','ChannelModel(graph').replace('optimize_sensitivity(m','optimize_channel(m').replace('query_sensitivity','query_signature')
(verify/'verification_worker.py').write_text(text,'utf-8')
text=(prior/'test_blind_local.py').read_text('utf-8').replace('from sensitivity_context_model import DEFAULT','from channel_context_model import DEFAULT').replace('from test_sensitivity import fixture','from test_channel import fixture').replace('query_sensitivity','query_signature')
(verify/'test_blind_local.py').write_text(text,'utf-8')
print('Prepared independent outer cache and frozen-refit source; choices not yet selected')
