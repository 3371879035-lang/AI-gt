import os,paramiko,sys
host='connect.nmb1.seetacloud.com'; port=13945; pw=os.environ['CLOUD_PW']
c=paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy()); c.connect(host,port=port,username='root',password=pw,timeout=20)
cmd=sys.argv[1] if len(sys.argv)>1 else 'true'
_,o,e=c.exec_command(cmd,timeout=30); print(o.read().decode('utf8','ignore')); print(e.read().decode('utf8','ignore')); c.close()
