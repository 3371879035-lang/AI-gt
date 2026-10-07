"""One-command reproduction: python run.py  ->  result.csv (322 rows).
Expected sha256 of the submitted result: see code/assemble.py EXPECTED_SHA256."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent/'code'))
import assemble
p = assemble.assemble()
print('result.csv written at', p)
