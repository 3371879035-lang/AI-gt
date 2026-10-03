"""Publish only this isolated source and aggregate evidence, never raw rows.

Transport only: no collection, publication, branch mutation, or entry point. No
other worktree, index, branch, or working file is modified. Credentials remain
in memory and are never printed or written to disk.
"""
import base64
import json
import os
import subprocess
from urllib.request import Request, urlopen
from urllib.error import HTTPError

REPO = '3371879035-lang/AI-gt'
TOKEN = None


def credential():
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='never')
    result = subprocess.run(['git', 'credential', 'fill'],
                            input='protocol=https\nhost=github.com\n\n',
                            text=True, capture_output=True, env=env, timeout=30)
    values = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    if result.returncode or not values.get('password'):
        raise RuntimeError('Authenticated GitHub credential unavailable; no other directory modified')
    return 'Basic ' + base64.b64encode((values.get('username', 'git') + ':' + values['password']).encode()).decode()


def api(endpoint, payload=None, method=None, missing_ok=False):
    request = Request('https://api.github.com/repos/' + REPO + '/' + endpoint,
                      data=None if payload is None else json.dumps(payload).encode(),
                      method=method or ('GET' if payload is None else 'POST'),
                      headers={'Authorization': TOKEN, 'Accept': 'application/vnd.github+json',
                               'Content-Type': 'application/json', 'User-Agent': 'Codex-isolated-steel2',
                               'X-GitHub-Api-Version': '2022-11-28'})
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as error:
        if error.code == 404 and missing_ok:
            return None
        raise RuntimeError('GitHub request failed with HTTP ' + str(error.code)) from None
