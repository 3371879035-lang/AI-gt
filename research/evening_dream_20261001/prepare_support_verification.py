"""Use original lawful blind raw cache for frozen support-adaptation refits."""
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parent
stage=ROOT/'support_verification_v17';prior=ROOT/'channel_verification_v15'
if stage.exists():raise FileExistsError('Preserve existing verifier')
stage.mkdir();shutil.copy2(ROOT/'SETTINGS.json',stage/'SETTINGS.json')
for p in prior.glob('*.py'):shutil.copy2(p,stage/p.name)
for name in ('support_adaptation_model.py','test_support.py'):shutil.copy2(ROOT/'support_adaptation_v17'/name,stage/name)
text=(prior/'verify.py').read_text('utf-8').replace('from channel_context_model import','from support_adaptation_model import').replace("SEARCH=ROOT.parent/'channel_context_v15'","SEARCH=ROOT.parent/'support_adaptation_v17'").replace('CHANNEL_CONTEXT_COMPLETED_NEEDS_SUPERVISOR','SUPPORT_ADAPTATION_COMPLETED_NEEDS_SUPERVISOR').replace("cache=read(ROOT.parent/'channel_outer_cache_v15/READY.json')","cache=read(HISTORY/'pair_teacher_cache_v8/READY.json')")
text=text.replace("if cache['status']!='OUTER_CHANNEL_SIGNATURE_BLIND_READY':raise ValueError('Outer gradient cache incomplete')","if not cache['folds']:raise ValueError('Original lawful nested outer cache incomplete')")
text=text.replace('CHANNEL_CONTEXT_MATCHED_OUTER_COMPLETED','SUPPORT_ADAPTATION_MATCHED_OUTER_COMPLETED')
(stage/'verify.py').write_text(text,'utf-8')
text=(prior/'verification_worker.py').read_text('utf-8').replace('from channel_context_model import ChannelModel,optimize as optimize_channel','from support_adaptation_model import SupportModel,optimize as optimize_support')
text=text.replace("FIELDS.update(('episode_count','signature_names'))","FIELDS.add('episode_count')")
line="FIELDS.update(prefix+'_signature' for prefix in ('fit','aug','query','e0_query','e0_memory','e1_query','e1_memory','e2_query','e2_memory'))"
if text.count(line)!=1:raise ValueError('Nonunique signature field removal')
text=text.replace(line,'')
text=text.replace("'view' in graph","'adaptation' in graph").replace('ChannelModel(graph','SupportModel(graph').replace('optimize_channel(m','optimize_support(m').replace(",d['query_signature']",'')
text=text.replace("        if 'view' in j['graph']:args.append(d['query_signature'])",'')
(stage/'verification_worker.py').write_text(text,'utf-8')
text=(prior/'test_blind_local.py').read_text('utf-8').replace('from channel_context_model import DEFAULT','from support_adaptation_model import DEFAULT').replace('from test_channel import fixture','from test_pair import fixture').replace(",d['query_signature']",'')
(stage/'test_blind_local.py').write_text(text,'utf-8')
print('Support-adaptation blind verifier prepared from original lawful nested cache')
