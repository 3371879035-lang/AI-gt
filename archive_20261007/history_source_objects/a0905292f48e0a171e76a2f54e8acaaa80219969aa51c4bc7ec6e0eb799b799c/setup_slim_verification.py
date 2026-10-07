from pathlib import Path
import json,shutil,hashlib,os
BASE=Path(r'D:\AI+钢铁5\材料精简_20261007')
S=json.loads((BASE/'ACTIVE_SLIM_RUN.json').read_text(encoding='utf-8'))
ROOT=Path(S['root']);OLD=Path(r'D:\AI+钢铁5\评审复现_最新包全重训_20261007_143700_12f52c')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for name in ('data',):
    shutil.copytree(OLD/name,ROOT/name)
guard=(OLD/'guard/sitecustomize.py').read_text(encoding='utf-8')
guard=guard.replace("_prefix = os.path.normcase('D:\\\\AI+钢铁')","_prefix = os.path.normcase('D:\\\\AI+钢铁')\n_runtime = os.path.normcase(os.path.abspath(os.environ['COLD_RUNTIME_ROOT']))")
guard=guard.replace("and not (p == _root or p.startswith(_root + os.sep))","and not (p == _root or p.startswith(_root + os.sep) or p == _runtime or p.startswith(_runtime + os.sep))")
assert "_runtime = " in guard
(ROOT/'guard/sitecustomize.py').write_text(guard,encoding='utf-8')
launcher=(OLD/'run_independent.py').read_text(encoding='utf-8')
launcher=launcher.replace("PY = ROOT/'venv'/'Scripts'/'python.exe'","PY = Path(paths['python'])")
launcher=launcher.replace("COLD_AUDIT_ROOT=str(ROOT), OMP_NUM_THREADS","COLD_AUDIT_ROOT=str(ROOT), COLD_RUNTIME_ROOT=str(Path(paths['python']).parents[2]), OMP_NUM_THREADS")
(ROOT/'run_independent.py').write_text(launcher,encoding='utf-8')
verify=(OLD/'verify_actual.py').read_text(encoding='utf-8')
verify=verify.replace("gates['original_materials_unchanged']=not changed and not added","gates['candidate_zip_unchanged']=not changed and not added\norig=Path(P['original_package'])\noriginal_now={f.relative_to(orig).as_posix():{'sha256':digest(f),'size':f.stat().st_size} for f in orig.rglob('*') if f.is_file()}\noriginal_before=json.loads((ROOT/'evidence'/'pre_slim_state.json').read_text(encoding='utf-8'))['original_files']\ngates['original_source_zip_unchanged']=digest(P['original_zip'])==P['original_sha256']\ngates['original_source_folder_unchanged']=original_now==original_before")
(ROOT/'verify_actual.py').write_text(verify,encoding='utf-8')
for name in ('probe_new_iron.py','snapshot_progress.py','check_expert_progress.py'):
    shutil.copyfile(OLD/name,ROOT/name)
(ROOT/'evidence/runtime_environment.json').write_text(json.dumps({'python':str(OLD/'venv/Scripts/python.exe'),'environment_source':str(OLD/'evidence/environment_freeze.txt'),'note':'Reuses the already validated CPU dependency environment; package and all training outputs are new.'},ensure_ascii=False,indent=2),encoding='utf-8')
print(str(ROOT))

