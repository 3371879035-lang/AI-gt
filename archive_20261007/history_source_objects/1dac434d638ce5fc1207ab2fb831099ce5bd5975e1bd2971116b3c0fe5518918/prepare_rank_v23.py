"""Build an isolated FIT-only rank geometry implementation; no old source edits."""
import shutil
from common import ROOT, read, write, sha
dest=ROOT/'rank_geometry_v23'; old=ROOT/'shared_origin_v22'
if dest.exists(): raise FileExistsError('Independent source already exists')
review=read(old/'FEEDBACK_REVIEW.json')
if not review['all_checks_passed'] or not review['root_interpretation_complete']:raise ValueError('Actual prior review required')
dest.mkdir()
for name in ('field_model.py','soft_model.py','posterior_model.py'):
    shutil.copy2(old/'snapshot'/name,dest/name)
for oldname,newname in [('test_field.py','test_field.py'),('test_soft.py','test_soft.py'),('test_posterior.py','test_posterior.py')]:
    shutil.copy2(old/oldname,dest/newname)
write(dest/'DEPENDENCIES.json',{name:sha(dest/name) for name in ('field_model.py','soft_model.py','posterior_model.py')})
print(str(dest))
