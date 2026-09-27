import importlib,sys
import pytest


def module():
    try:return importlib.import_module('isolated_execution')
    except ModuleNotFoundError:pytest.fail('isolated_execution missing')


def test_isolation_records_success_failure_and_timeout(tmp_path):
    m=module()
    jobs=[{'id':'ok','argv':['/bin/sh','-c','printf ready']},
          {'id':'bad','argv':['/bin/sh','-c','exit 2']},
          {'id':'late','argv':['/bin/sh','-c','printf begun; sleep 5']}]
    r=m.run_jobs(jobs,tmp_path,tmp_path/'logs',max_workers=2,timeout_seconds=.5)
    assert r['peak_workers']<=2
    records={x['id']:x for x in r['jobs']}
    assert records['ok']['status']=='completed'
    assert records['bad']['status']=='failed'
    assert records['late']['status']=='timeout'
    assert 'begun' in (tmp_path/'logs/late.log').read_text()


def test_existing_log_cannot_be_silently_overwritten(tmp_path):
    m=module();ld=tmp_path/'logs';ld.mkdir();(ld/'job.log').write_text('old')
    with pytest.raises(FileExistsError):m.run_jobs([{'id':'job','argv':[sys.executable,'-c','pass']}],tmp_path,ld)
