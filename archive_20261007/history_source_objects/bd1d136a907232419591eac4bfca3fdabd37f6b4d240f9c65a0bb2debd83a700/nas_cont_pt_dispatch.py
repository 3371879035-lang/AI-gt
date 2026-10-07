from pathlib import Path
import argparse, json
import deploy as d

ROOT = d.ROOT / 'architecture_learning'
REMOTE = d.REMOTE + '/architecture_learning'
SRC = ROOT / 'continuation_source/continuation_extract.py'
SRC_SHA = d.sha(SRC)
SEG = 'search500_to2000_v1'

ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True, choices=['L','U']); arm = ap.parse_args().arm
contract = ROOT / f'continuation/{SEG}/{arm}/CONTRACT.json'
audit = ROOT / f'remote_results/continuation/{SEG}/{arm}/AUDIT_COMPLETED.json'
report = ROOT / f'remote_results/continuation/{SEG}/{arm}/COMPLETED.json'
assert contract.exists() and audit.exists() and report.exists()
old = ROOT / f'remote_results/research_actor/pt_stability/{arm}/COMPLETED.json'
adm = ROOT / f'continuation/{SEG}/{arm}/PT_ADMISSION.json'
assert not adm.exists()
d.write(adm, {'pass': True, 'mode': 'probe', 'arm': arm,
    'contract_sha256': d.sha(contract), 'probe_source_sha256': SRC_SHA,
    'source_audit_sha256': d.sha(audit), 'checkpoints': [1000,1500,2000],
    'baseline_probe': {'path': f'research_actor/pt_stability/{arm}/COMPLETED.json', 'sha256': d.sha(old)},
    'query_features_read': False, 'query_truth_present': False})
d.remote.upload(SRC, REMOTE + '/continuation_source/continuation_extract.py')
d.remote.upload(adm, REMOTE + f'/continuation/{SEG}/{arm}/PT_ADMISSION.json')
args = [d.PY, '-X', 'utf8', '-B', REMOTE + '/continuation_source/continuation_extract.py',
        'probe', '--contract', f'continuation/{SEG}/{arm}/CONTRACT.json', '--arm', arm,
        '--admission', f'continuation/{SEG}/{arm}/PT_ADMISSION.json']
receipt = ROOT / 'launches' / f'{SEG}_{arm}_pt_probe.json'; assert not receipt.exists()
code = '''from pathlib import Path
import subprocess,psutil,json,time
p=Path(REMOTE);name=NAME;rp=p/'launches'/name;assert not rp.exists()
log=open(p/(name+'.log'),'wb');c=subprocess.Popen(ARGS,cwd=p,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);v=psutil.Process(c.pid)
rp.write_text(json.dumps({'mode':'continuation_pt_probe','arm':ARM,'run_id':RUN,'pid':v.pid,'created':v.create_time(),'exe':v.exe(),'cmdline':v.cmdline(),'time':time.time()},indent=2));print(rp.read_text())
'''.replace('REMOTE', repr(REMOTE)).replace('NAME', repr(f'{SEG}_{arm}_pt_probe.json')).replace('ARGS', repr(args)).replace('ARM', repr(arm)).replace('RUN', repr(f'{SEG}_{arm}_pt'))
receipt.write_bytes(d.call(code)); print(receipt.read_text())
