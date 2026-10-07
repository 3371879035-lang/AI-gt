"""Download archive assets from a PRIVATE release using Git's existing credential helper."""
import argparse,os,subprocess,json,hashlib
from pathlib import Path
import urllib.request
REPO='3371879035-lang/AI-gt';TAG='archive-round2-20261007'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    env=os.environ.copy();env.update(GIT_TERMINAL_PROMPT='0',GCM_INTERACTIVE='Never')
    r=subprocess.run(['git','credential','fill'],input='protocol=https\nhost=github.com\n\n',capture_output=True,text=True,env=env,timeout=30)
    token=dict(line.split('=',1) for line in r.stdout.splitlines() if '=' in line).get('password');assert token
    headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json','User-Agent':'SteelArchiveRestore'}
    url=f'https://api.github.com/repos/{REPO}/releases/tags/{TAG}'
    release=json.load(urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=30))
    a.output.mkdir(parents=True,exist_ok=True)
    for asset in release['assets']:
        target=a.output/asset['name'];expected=asset.get('digest')
        if target.exists():
            h=hashlib.sha256()
            with target.open('rb') as f:
                while data:=f.read(4*1024*1024):h.update(data)
            if target.stat().st_size==asset['size'] and expected=='sha256:'+h.hexdigest():continue
            raise FileExistsError('Existing download differs; choose a fresh output directory: '+str(target))
        request=urllib.request.Request(asset['url'],headers={**headers,'Accept':'application/octet-stream'})
        tmp=target.with_suffix(target.suffix+'.partial');h=hashlib.sha256();size=0
        with urllib.request.urlopen(request,timeout=900) as response,tmp.open('wb') as f:
            while data:=response.read(4*1024*1024):f.write(data);h.update(data);size+=len(data)
        assert size==asset['size'] and expected=='sha256:'+h.hexdigest()
        tmp.replace(target);print('download verified',target.name,flush=True)
    print('DOWNLOAD_COMPLETE',release['html_url'])
if __name__=='__main__':main()
