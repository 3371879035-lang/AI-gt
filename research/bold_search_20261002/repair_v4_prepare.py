from pathlib import Path
from common import ROOT,write
target=(ROOT/'t2_offset_v4').resolve()
expected=Path('D:/AI+钢铁/research/bold_search_20261002/t2_offset_v4').resolve()
if target!=expected:
    raise ValueError('Unexpected task-owned preparation target')
# rmdir fails on any nonempty directory; no recursive deletion or file removal.
(target/'data').rmdir()
target.rmdir()
write(ROOT/'V4_PREPARE_SCHEMA_REPAIR.json',dict(error='canonical bank field is X, not x',
    happened_before_snapshot_or_training=True,empty_task_owned_directories_only_removed=True,
    model_effectiveness_failure=False))
