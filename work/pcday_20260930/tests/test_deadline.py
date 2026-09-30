from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def test_daytime_deadline():
    from contracts import check_time
    assert check_time('2026-09-30T17:59:59+08:00', new=True)
    assert not check_time('2026-09-30T18:00:00+08:00', new=True)
    assert check_time('2026-09-30T18:59:59+08:00')
    assert not check_time('2026-09-30T19:00:00+08:00')
