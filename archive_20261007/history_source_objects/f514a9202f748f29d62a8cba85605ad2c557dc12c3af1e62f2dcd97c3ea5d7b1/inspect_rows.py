import json,pathlib,pprint
p=pathlib.Path(r'D:\AI+钢铁\research\overnight_20260929')
for f in ['round24_fresh_ratio32_portfolio.json','round25_fresh_ratio32_portfolio.json']:
 d=json.loads((p/f).read_text()); print('\n'+f,'rows',len(d['rows'])); pprint.pp(d['rows'][0]); print('summary',d['summary'])
