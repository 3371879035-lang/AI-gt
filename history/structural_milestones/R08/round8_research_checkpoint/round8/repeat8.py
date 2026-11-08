from common8 import *
from warp_search import run as warp
from shared_search import run as shared
from pursuit_search import run as pursuit

jobs=[]
# Keep a short, structurally diverse frontier instead of every noisy max.
for target,kind,strength in [('iron','all2',20),('iron','self2',1),('time','self2',20),('time','sum4',1)]:
 c=dict(target=target,warp=kind,strength=strength,center_reg=3 if target=='time' else 30,scale_prior=3 if target=='time' else 0,weight=0)
 jobs.append(('warp',c))
for c in [dict(target='time',center_method='harrell',tie=10,anchor=30,kind='base',amplitude=0),dict(target='time',center_method='trim0.15',tie=0,anchor=0,kind='base',amplitude=0),dict(target='iron',center_method='harrell',tie=0,anchor=0,kind='base',amplitude=0)]:jobs.append(('shared',c))
(ROOT/'frontier.json').write_text(json.dumps(jobs,indent=2))
def one(f,c,s,n):
 with threadpool_limits(limits=1):
  (warp if f=='warp' else shared)(c,s,n)
if __name__=='__main__':
 Parallel(n_jobs=3)(delayed(one)(f,c,s,5) for f,c in jobs for s in SEEDS[1:])
