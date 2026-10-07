"""Private task-specific SSH transport. No password, no shared host config edits."""
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SSH_OPTIONS = [
    '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'IdentitiesOnly=yes',
    '-o', 'StrictHostKeyChecking=yes',
    '-o', 'UserKnownHostsFile=C:/Users/huani/.ssh/known_hosts_ai_gt_ucloud_20261003',
    '-i', 'C:/Users/huani/.ssh/id_ed25519_ai_gt_ucloud_20261003',
]
HOST = 'ubuntu@117.50.220.91'

def run(command, script=None, timeout=120):
    r = subprocess.run(['ssh', *SSH_OPTIONS, HOST, command],
        input=None if script is None else script.replace('\r\n', '\n').encode('utf-8'),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    print(r.stdout.decode('utf-8', 'replace'), end='')
    print(r.stderr.decode('utf-8', 'replace'), end='')
    if r.returncode:
        raise SystemExit(r.returncode)
    return r.stdout

def upload(local, remote):
    subprocess.run(['scp', *SSH_OPTIONS, str(local), HOST + ':' + remote], check=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--command', default='python3 -')
    p.add_argument('--script')
    p.add_argument('--timeout', type=int, default=120)
    p.add_argument('--upload')
    p.add_argument('--destination')
    a = p.parse_args()
    if a.upload:
        upload(a.upload, a.destination)
    else:
        run(a.command, Path(a.script).read_text(encoding='utf-8') if a.script else None, a.timeout)
