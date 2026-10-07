import paramiko,os
from pathlib import Path
host='connect.nmb1.seetacloud.com'; c=paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy()); c.connect(host,port=13945,username='root',password=os.environ['CLOUD_PW'],timeout=20); s=c.open_sftp(); out=Path(r'D:/AI+钢铁4/research/overnight_cpu_20261005/strict_program_residual_proto_v1');
for d in (0,1,2): s.get(f'/root/strict_program_residual_proto_v1/runs/cloud_dev{d}/RESULT.json',str(out/f'CLOUD_RESULT_dev{d}.json'))
s.close(); c.close(); print('FETCHED')
