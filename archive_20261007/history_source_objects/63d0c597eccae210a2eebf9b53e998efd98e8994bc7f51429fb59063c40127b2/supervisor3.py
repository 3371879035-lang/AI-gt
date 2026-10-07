"""Local supervisor: keeps the research lines alive, verifies frozen candidates, ranks them
locally (LOCAL-ONLY comparisons), writes a dashboard, raises desktop notifications.
It never uploads anything and never edits the frozen parent kit."""
import os, sys, time, json, subprocess, hashlib, zipfile, traceback
from pathlib import Path
Z = Path('Z:/')
LOG = Z/'logs'; LOG.mkdir(parents=True, exist_ok=True)
DASH = Z/'DASHBOARD.md'; ALERTS = LOG/'ALERTS.log'
DEADLINE = time.mktime(time.strptime('2026-09-30 12:00:00', '%Y-%m-%d %H:%M:%S'))
LINES = [
    dict(name='A3', script=Z/'driver'/'overnight_a3.py', root=Z/'research'/'overnight_a3', out=Z/'logs'/'a3.out.log'),
    dict(name='A4', script=Z/'driver'/'a4.py', root=Z/'research'/'a4', out=Z/'logs'/'a4.out.log'),
    dict(name='A5', script=Z/'driver'/'a5.py', root=Z/'research'/'a5', out=Z/'logs'/'a5.out.log'),
]
PY = sys.executable
def stamp(): return time.strftime('%F %T')
def alert(kind, msg):
    line = '[%s] %-10s %s' % (stamp(), kind, msg)
    print(line, flush=True)
    ALERTS.open('a', encoding='utf-8').write(line + '\n')
    notify(line)
def notify(text):
    try:
        ps = ("[reflection.assembly]::LoadWithPartialName('System.Windows.Forms')|Out-Null;"
              "$i=New-Object System.Windows.Forms.NotifyIcon;"
              "$i.Icon=[System.Drawing.SystemIcons]::Information;"
              "$i.Visible=$true;$i.ShowBalloonTip(8000,'AI+steel monitor','%s',"
              "[System.Windows.Forms.ToolTipIcon]::Info);Start-Sleep -Seconds 9;$i.Dispose()" % text.replace("'", ' ')[:200])
        subprocess.Popen(['powershell','-NoProfile','-Command',ps], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
def running(script):
    try:
        out = subprocess.run(['wmic','process','where',"name='python.exe'",'get','CommandLine'],
                             capture_output=True, text=True, timeout=40).stdout
    except Exception:
        return True
    return str(script).replace('/', '\\') in out or str(script) in out
def last_cand(root):
    h = root/'history.jsonl'
    if not h.exists(): return None
    lines = [l for l in h.read_text(encoding='utf-8').splitlines() if 'CAND' in l]
    return json.loads(lines[-1])['msg'] if lines else None
def verify_zip(zp):
    try:
        kits = list(Z.glob('research/**/' + zp.stem.split('_322')[0] + '_kit'))
        if not kits: return 'no-kit'
        kit = kits[0]; tmp = kit/'supervisor_check.csv'
        r = subprocess.run([PY, str(kit/'code'/'assemble.py'), str(tmp)], capture_output=True, text=True, timeout=600)
        if r.returncode != 0: return 'kit-error'
        ok = tmp.read_bytes() == zipfile.ZipFile(zp).read('result.csv')
        return 'BYTE-EXACT' if ok else 'MISMATCH'
    except Exception as e:
        return 'err:' + str(e)[:40]
seen = set()
alert('START', 'supervisor up; deadline %s' % time.strftime('%F %T', time.localtime(DEADLINE)))
while time.time() < DEADLINE and not (Z/'SUPERVISOR3_STOP').exists():
    try:
        rows = []
        for L in LINES:
            alive = running(L['script'])
            if not alive:
                alert('RELAUNCH', '%s died -> restarting' % L['name'])
                subprocess.Popen([PY, str(L['script'])], stdout=open(L['out'], 'a', encoding='utf-8'),
                                 stderr=subprocess.STDOUT, creationflags=0x00000008)
            rows.append((L['name'], 'RUNNING' if alive else 'restarted', last_cand(L['root']) or '-'))
        cands = sorted(Z.glob('*_322_submission.zip'))
        new = [p for p in cands if p.name not in seen]
        for p in new:
            seen.add(p.name)
            v = verify_zip(p)
            alert('CANDIDATE', '%s  kit=%s  sha=%s' % (p.name, v, hashlib.sha256(p.read_bytes()).hexdigest()[:16]))
        with DASH.open('w', encoding='utf-8') as f:
            f.write('# Dashboard (auto)\n\n> LOCAL-ONLY: all deltas are paired dev-fold MAE (s) vs the local parent; official receipts never enter.\n\n')
            f.write('updated: %s\n\n## lines\n\n' % stamp())
            for n, st, c in rows: f.write('- **%s**: %s\n  - last: `%s`\n' % (n, st, c[:150]))
            f.write('\n## submission-ready zips (kit verified)\n\n')
            for p in cands:
                f.write('- `%s` (%d B) — kit: %s\n' % (p.name, p.stat().st_size, verify_zip(p)))
            f.write('\n## no auto-upload: submit manually\n')
    except Exception:
        alert('ERROR', traceback.format_exc().splitlines()[-1][:160])
    time.sleep(60)
alert('DONE', 'deadline reached; lines left running until they stop themselves')
