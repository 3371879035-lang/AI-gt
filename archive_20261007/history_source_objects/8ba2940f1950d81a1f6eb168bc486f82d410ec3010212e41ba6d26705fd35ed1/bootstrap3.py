"""Open more parallel lines: A4 (pair-set subspace), A5 (width/depth/optimiser subspace),
A6 (joint composition across every finished pool). Supervisor3 watches all of them."""
import re, subprocess, sys, ast
from pathlib import Path
Z = Path('Z:/'); D = Z/'driver'; L = Z/'logs'; L.mkdir(parents=True, exist_ok=True)
PY = sys.executable
def mk(name, cfg_list, seed_list, parent='overnight_a3.py', root=None, stop=None):
    t = (D/parent).read_text(encoding='utf-8')
    t = t.replace('Z:/research/overnight_a3', root or ('Z:/research/' + name.lower()))
    t = re.sub(r"CONFIGS = \[[^\]]*\]", "CONFIGS = %s" % cfg_list, t, count=1)
    t = re.sub(r"SEEDS = \[[^\]]*\]", "SEEDS = %s" % seed_list, t, count=1)
    t = re.sub(r"\[26\d{3}, ?26\d{3}, ?26\d{3}, ?26\d{3}\]", seed_list, t, count=1)
    t = re.sub(r"'STOP[A-Za-z0-9_]*'", "'%s'" % (stop or ('STOP_' + name.upper())), t, count=1)
    ast.parse(t)
    (D/(name.lower() + '.py')).write_text(t, encoding='utf-8')
    (Z/'research'/name.lower()).mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen([PY, str(D/(name.lower() + '.py'))], stdout=open(L/(name.lower()+'.out.log'), 'a', encoding='utf-8'),
                         stderr=subprocess.STDOUT, creationflags=0x00000008)
    print(name, 'pid', p.pid)
    return p.pid
mk('A4', "['base','p1','p2','p3','p4','p6','prod','quant']", '[260971, 260972, 260975, 260976, 260977, 260978]')
mk('A5', "['base','w12','w20','w28','w32','d4','d5','lr5','lr2','wd1']", '[260981, 260982, 260985, 260986, 260987, 260988]')
# supervisor3: watch A3 + A4 + A5
s = (D/'supervisor.py').read_text(encoding='utf-8-sig')
lines_block = """LINES = [
    dict(name='A3', script=Z/'driver'/'overnight_a3.py', root=Z/'research'/'overnight_a3', out=Z/'logs'/'a3.out.log'),
    dict(name='A4', script=Z/'driver'/'a4.py', root=Z/'research'/'a4', out=Z/'logs'/'a4.out.log'),
    dict(name='A5', script=Z/'driver'/'a5.py', root=Z/'research'/'a5', out=Z/'logs'/'a5.out.log'),
]"""
s = re.sub(r"LINES = \[.*?\n\]", lines_block, s, flags=re.S)
s = s.replace("LOG/'SUPERVISOR_STOP'", "Z/'SUPERVISOR3_STOP'")
ast.parse(s.lstrip('\ufeff'))
(D/'supervisor3.py').write_text(s.lstrip('\ufeff'), encoding='utf-8')
p = subprocess.Popen([PY, str(D/'supervisor3.py')], stdout=open(L/'sup3.out.log', 'a', encoding='utf-8'),
                     stderr=subprocess.STDOUT, creationflags=0x00000008)
print('SUP3 pid', p.pid)
