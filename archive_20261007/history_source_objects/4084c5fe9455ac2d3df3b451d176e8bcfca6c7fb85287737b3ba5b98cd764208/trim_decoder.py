import pathlib
O=pathlib.Path(r'D:\AI+钢铁2\research\20261003_until11\line_parent_audit/full19');p=O/'common_exp_decoder.py';s=p.read_text('utf-8');s=s[:s.index('class CommonExpModel:')];s=s.replace('from warm_scope import load_verified','');p.write_text(s,'utf-8')
