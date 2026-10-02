"""Guard only; launcher uses native Hidden process, never launches duplicates."""
from pathlib import Path
from common import ROOT,read,sha
p=ROOT/'weight_distribution_origin_v39'
if not (p/'REPORT.json').exists() or not read(p/'PRE_METRIC_GATE.json')['passed']:raise ValueError('Phase not complete')
for name in ('AUDIT_DRIVER.json','AUDIT_COMPLETED.json','AUDIT_FAILED.json'):
    if (p/name).exists():raise FileExistsError('Do not duplicate or blindly restore audit: '+name)
print('Single audit launch guard passed')
