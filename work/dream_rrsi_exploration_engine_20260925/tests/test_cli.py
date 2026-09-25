import json, os, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def run_cli(*args):
    env=os.environ.copy(); env['PYTHONPATH']=str(ROOT)
    return subprocess.run([sys.executable,'-m','engine.cli',*map(str,args)],cwd=ROOT,env=env,text=True,capture_output=True,check=True)


def test_dream_cli_keeps_incumbent(tmp_path):
    pool=tmp_path/'pool.json'; dream=tmp_path/'dream.json'
    run_cli('import-history','--source',ROOT/'config/history_sources.json','--output',pool)
    run_cli('dream','--pool',pool,'--output',dream,'--seed','260925','--candidates','32')
    data=json.loads(dream.read_text())
    ids=[x['policy']['policy_id'] for x in data['candidates']]
    assert data['incumbent_policy_id'] in ids
    assert data['simulator_tree_count'] >= 3


def test_verify_cli_reports_ok():
    p=run_cli('verify')
    data=json.loads(p.stdout)
    assert data['ok'] is True
