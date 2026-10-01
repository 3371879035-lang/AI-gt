"""Prepare a distinct differentiable FIT-support adaptation origin."""
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parent
stage=ROOT/'support_adaptation_v17';prior=ROOT/'channel_context_v15'
if stage.exists():raise FileExistsError('Preserve existing adaptation source')
stage.mkdir();shutil.copy2(ROOT/'SETTINGS.json',stage/'SETTINGS.json')
for name in ('common.py','resource_runner.py','residual.py','expert_model.py','factor_model.py','pair_model.py','local_context_model.py','test_pair.py'):shutil.copy2(prior/name,stage/name)
text=(prior/'policy_program.py').read_text('utf-8').replace('from channel_context_model import','from support_adaptation_model import')
(stage/'policy_program.py').write_text(text,'utf-8')
text=(prior/'controller.py').read_text('utf-8')
for old,new in [('from channel_context_model import','from support_adaptation_model import'),("dict(DEFAULT,view='raw')","dict(DEFAULT,adaptation='fixed')"),("dict(DEFAULT,family='table_attention')","dict(DEFAULT,family='meta_attention')"),("prior=ROOT.parent/'sensitivity_context_v14';cache=ROOT.parent/'channel_signature_cache_v15'","prior=ROOT.parent/'gauge_context_v16';cache=ROOT.parent/'channel_signature_cache_v15'"),('channel_context_structural_search','support_adaptation_structural_search'),('NEW_CHANNEL_CONTEXT_BATCH_COMPLETED','NEW_SUPPORT_ADAPTATION_BATCH_COMPLETED'),('CHANNEL_CONTEXT_COMPLETED_NEEDS_SUPERVISOR','SUPPORT_ADAPTATION_COMPLETED_NEEDS_SUPERVISOR'),('8 Product/Attention, residual/Time, raw/named-channel representations; no layer/seed sweep','8 Product/Attention, residual/Time, fixed/differentiable FIT-support head adaptation graphs; no layer/seed sweep'),('Frozen eight channel-context structures with audited FIT-only effects','Frozen eight support-adaptation structures with audited nested FIT memory')]:text=text.replace(old,new)
(stage/'controller.py').write_text(text,'utf-8')
text=(prior/'worker.py').read_text('utf-8').replace('channel_context_model','support_adaptation_model').replace('ChannelModel','SupportModel').replace(",d['query_signature']",'')
(stage/'worker.py').write_text(text,'utf-8')
print(stage)
