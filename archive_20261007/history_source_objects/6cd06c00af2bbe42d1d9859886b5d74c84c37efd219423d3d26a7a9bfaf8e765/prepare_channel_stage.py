"""Prepare a new, independent named-channel context stage; never edit snapshots."""
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parent
dest=ROOT/'channel_context_v15'
if dest.exists():raise FileExistsError('Preserve existing channel implementation')
dest.mkdir()
prior=ROOT/'sensitivity_context_v14'
for name in ('common.py','resource_runner.py','residual.py','expert_model.py','factor_model.py','pair_model.py','local_context_model.py','test_pair.py'):
    shutil.copy2(prior/name,dest/name)
shutil.copy2(ROOT/'SETTINGS.json',dest/'SETTINGS.json')
text=(prior/'policy_program.py').read_text('utf-8').replace('from sensitivity_context_model import','from channel_context_model import')
(dest/'policy_program.py').write_text(text,'utf-8')
text=(prior/'controller.py').read_text('utf-8')
for old,new in [('from sensitivity_context_model import','from channel_context_model import'),("dict(DEFAULT,geometry='uniform')","dict(DEFAULT,view='raw')"),("prior=ROOT.parent/'task_context_v13';cache=ROOT.parent/'sensitivity_cache_v14'","prior=ROOT.parent/'sensitivity_context_v14';cache=ROOT.parent/'channel_signature_cache_v15'"),('INNER_SENSITIVITY_READY','INNER_CHANNEL_SIGNATURE_READY'),('sensitivity_context_structural_search','channel_context_structural_search'),('NEW_SENSITIVITY_CONTEXT_BATCH_COMPLETED','NEW_CHANNEL_CONTEXT_BATCH_COMPLETED'),('SENSITIVITY_CONTEXT_COMPLETED_NEEDS_SUPERVISOR','CHANNEL_CONTEXT_COMPLETED_NEEDS_SUPERVISOR'),('Frozen eight sensitivity-context structures with audited FIT-only derivatives','Frozen eight channel-context structures with audited FIT-only effects'),('8 Product/Attention, residual/Time, uniform/sensitivity geometry graphs; no layer/seed sweep','8 Product/Attention, residual/Time, raw/named-channel representations; no layer/seed sweep')]:text=text.replace(old,new)
(dest/'controller.py').write_text(text,'utf-8')
text=(prior/'worker.py').read_text('utf-8').replace('sensitivity_context_model','channel_context_model').replace('SensitivityModel','ChannelModel').replace('query_sensitivity','query_signature')
(dest/'worker.py').write_text(text,'utf-8')
print(dest)
