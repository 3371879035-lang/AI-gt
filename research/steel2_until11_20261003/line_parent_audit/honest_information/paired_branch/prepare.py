import pathlib,shutil,json
B=pathlib.Path(r'D:\AI+钢铁2\research\20261003_until11');F=B/'line_parent_audit/full19';O=B/'line_parent_audit/honest_information/paired_branch'
for n in ['cache','data']:shutil.copytree(F/n,O/n,dirs_exist_ok=True)
for n in ['model_common.py','common_exp_decoder.py','full19_decoder.py','fit_metric_update.py','worker_template.py']:shutil.copyfile(F/n,O/n)
b=(F/'bindings.json').read_text().replace(str(F).replace('\\','\\\\'),str(O).replace('\\','\\\\'));(O/'bindings.json').write_text(b,'utf-8')
for fold in ['dev0','dev1']:
 for stage in ['selection','refit']:shutil.copyfile(O.parent/f'{fold}_{stage}_fit_components.npz',O/f'{fold}_{stage}_fit_components.npz')
