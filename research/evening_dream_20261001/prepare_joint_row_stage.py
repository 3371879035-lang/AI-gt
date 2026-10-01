"""Prepare joint label-conditioned row interaction with a topology-only control."""
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parent
stage=ROOT/'joint_row_context_v18';prior=ROOT/'support_adaptation_v17'
if stage.exists():raise FileExistsError('Preserve existing joint-row source')
stage.mkdir();shutil.copy2(ROOT/'SETTINGS.json',stage/'SETTINGS.json')
for name in ('common.py','resource_runner.py','residual.py','expert_model.py','factor_model.py','pair_model.py','local_context_model.py','test_pair.py'):shutil.copy2(prior/name,stage/name)
text=(prior/'policy_program.py').read_text('utf-8').replace('from support_adaptation_model import','from joint_row_model import')
(stage/'policy_program.py').write_text(text,'utf-8')
text=(prior/'controller.py').read_text('utf-8')
for old,new in [('from support_adaptation_model import','from joint_row_model import'),("dict(DEFAULT,adaptation='fixed')","dict(DEFAULT,row_program='query_only')"),("dict(DEFAULT,family='meta_attention')","dict(DEFAULT,family='joint_attention')"),("prior=ROOT.parent/'gauge_context_v16';cache=ROOT.parent/'channel_signature_cache_v15'","prior=ROOT.parent/'support_adaptation_v17';cache=ROOT.parent/'channel_signature_cache_v15'"),('support_adaptation_structural_search','joint_row_context_structural_search'),('NEW_SUPPORT_ADAPTATION_BATCH_COMPLETED','NEW_JOINT_ROW_BATCH_COMPLETED'),('SUPPORT_ADAPTATION_COMPLETED_NEEDS_SUPERVISOR','JOINT_ROW_CONTEXT_COMPLETED_NEEDS_SUPERVISOR'),('8 Product/Attention, residual/Time, fixed/differentiable FIT-support head adaptation graphs; no layer/seed sweep','8 Product/Attention, residual/Time, identical-parameter query-only/joint labeled-support row topologies; no layer/seed sweep')]:text=text.replace(old,new)
(stage/'controller.py').write_text(text,'utf-8')
text=(prior/'worker.py').read_text('utf-8').replace('support_adaptation_model','joint_row_model').replace('SupportModel','JointRowModel')
(stage/'worker.py').write_text(text,'utf-8')
print(stage)
