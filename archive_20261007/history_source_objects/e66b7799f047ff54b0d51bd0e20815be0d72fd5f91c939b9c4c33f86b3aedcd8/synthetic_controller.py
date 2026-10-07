"""Authorized synthetic engineering only, no ROOT actual gate or official IO."""
import anchor_common as c
from replay_controller import launch
if __name__=='__main__':
    import sys
    if sys.argv[1:]:raise ValueError('No arguments or official path accepted')
    d=c.H/'SYNTHETIC';launch('synthetic_worker.py',[],d/'START.json',d/'TEST.log')
    report=c.read(d/'REPORT.json')
    print(__import__('json').dumps(dict(status=report['status'],generated_fit_calls=report['generated_fit_calls'],official_fits=0,report_sha256=c.sha(d/'REPORT.json')),indent=2))
