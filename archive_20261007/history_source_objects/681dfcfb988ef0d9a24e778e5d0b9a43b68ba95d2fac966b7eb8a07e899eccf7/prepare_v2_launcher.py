"""Preserve failed v1 launcher, make precise v2 review/bytecode correction."""
from pathlib import Path
import ast
import hashlib
import sys
HERE=Path(__file__).resolve().parent
if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
old=HERE/'stage_preflight_and_launch_recovery.py'
new=HERE/'stage_preflight_and_launch_recovery_v2.py'
if new.exists():raise FileExistsError('Preserve generated v2 source')
source=old.read_text(encoding='utf-8')
replacements={
 'RECOVERY_STAGING.json':'RECOVERY_STAGING_v2.json',
 'ROOT_RECOVERY_SOURCE_REVIEW.json':'ROOT_RECOVERY_SOURCE_REVIEW_v2.json',
 'ROOT_RECOVERY_AUTHORIZATION.json':'ROOT_RECOVERY_AUTHORIZATION_v2.json',
 'ad69ed074681d452b442074b6b8aa07194e5ca2c0b4ddcbf380e440965143630':'f1df044ce4b8a3a94933a36d681a8c81f0e156aa5948a11182e50957a8a8f4c6',
 'ed6b76187ef3dd0622c5e3ef070cd7b9eb807676abf6ba8ae4f5d9f2a30c951e':'761d32237a9c1c6202fa8fc557035814cb1c4ea244dd7164902e80ed5d093c3e',
 "run('python3 -',":"run(RPY+' -X utf8 -B -',",
 'ROOT_RECOVERY_SOURCE_REVIEW=staging':'ROOT_RECOVERY_SOURCE_REVIEW_v2=staging',
 'ROOT_RECOVERY_AUTHORIZATION=staging':'ROOT_RECOVERY_AUTHORIZATION_v2=staging',
 'DERIVED_EXECUTION_AUTHORIZATION.json':'DERIVED_EXECUTION_AUTHORIZATION_v2.json',
 'RECOVERY_DISPATCH_FAILED.json':'RECOVERY_DISPATCH_FAILED_v2.json',
}
for old_text,new_text in replacements.items():
 if old_text not in source:raise ValueError('Expected exact v1 correction token missing: '+old_text)
 source=source.replace(old_text,new_text)
source=source.replace("source=HERE/'instrumented_sam_worker.py';controller=HERE/'recovery_controller.py'",
 "source=HERE/'instrumented_sam_worker.py';controller=HERE/'recovery_controller.py'\n    if c.sha(controller)!='be0fc747c66e9a95d60f8b225d59fd5d5f7941a857eb50c4210f7efce8fa2a57':raise ValueError('Reviewed controller differs')")
ast.parse(source)
new.write_text(source,encoding='utf-8')
print('Generated v2 launcher; failed source/staging preserved, all remote entries -X utf8 -B, approved observer/controller exact.')
