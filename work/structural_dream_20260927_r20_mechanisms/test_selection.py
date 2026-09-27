import importlib.util
from pathlib import Path
import pytest
s=importlib.util.spec_from_file_location('_r20_selection',Path(__file__).with_name('research.py'))
r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def test_only_real_selected_subset_can_finish():
    batch={'jobs':[{'id':'ref','kind':'reference'},{'id':'a'},{'id':'deferred'}]}
    plan={'plans':[{'job_provenance':[{'batch_path':'batch','frozen_job_id':k} for k in ('ref','a')]}]}
    assert [j['id'] for j in r.selected_jobs(batch,{'job_ids':['ref','a']},plan,'batch')]==['ref','a']
    for ids in (['ref','a','deferred'],['a'],['ref','a','a']):
        with pytest.raises(ValueError):r.selected_jobs(batch,{'job_ids':ids},plan,'batch')
