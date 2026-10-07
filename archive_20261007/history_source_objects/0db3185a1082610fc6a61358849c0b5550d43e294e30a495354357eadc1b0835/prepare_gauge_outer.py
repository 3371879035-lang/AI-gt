"""Independently freeze lawful outer gauge-coordinate cache and refit sources."""
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parent
cache=ROOT/'gauge_outer_cache_v16';verify=ROOT/'gauge_verification_v16'
for p in (cache,verify):
    if p.exists():raise FileExistsError('Preserve existing preparation')
    p.mkdir();shutil.copy2(ROOT/'SETTINGS.json',p/'SETTINGS.json')
prior=ROOT/'channel_outer_cache_v15'
for name in ('common.py','resource_runner.py'):shutil.copy2(prior/name,cache/name)
for name in ('gauge_worker.py','gauge_profile.py'):shutil.copy2(ROOT/'gauge_signature_cache_v16'/name,cache/name)
text=(prior/'cache.py').read_text('utf-8').replace("jid='effect_'","jid='gauge_'").replace("script='effect_worker.py'","script='gauge_worker.py'").replace('OUTER_CHANNEL_SIGNATURE_BLIND_READY','OUTER_GAUGE_SIGNATURE_BLIND_READY')
(cache/'cache.py').write_text(text,'utf-8')
prior=ROOT/'channel_verification_v15'
for p in prior.glob('*.py'):shutil.copy2(p,verify/p.name)
text=(prior/'verify.py').read_text('utf-8').replace("SEARCH=ROOT.parent/'channel_context_v15'","SEARCH=ROOT.parent/'gauge_context_v16'").replace('CHANNEL_CONTEXT_COMPLETED_NEEDS_SUPERVISOR','GAUGE_CONTEXT_COMPLETED_NEEDS_SUPERVISOR').replace('channel_outer_cache_v15/READY.json','gauge_outer_cache_v16/READY.json').replace('OUTER_CHANNEL_SIGNATURE_BLIND_READY','OUTER_GAUGE_SIGNATURE_BLIND_READY').replace('CHANNEL_CONTEXT_MATCHED_OUTER_COMPLETED','GAUGE_CONTEXT_MATCHED_OUTER_COMPLETED')
(verify/'verify.py').write_text(text,'utf-8')
print('Prepared independent gauge outer sources; no choices read from outer')
