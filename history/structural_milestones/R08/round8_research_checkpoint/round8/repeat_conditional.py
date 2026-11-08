from common8 import *
from conditional_search import run
if __name__=='__main__':
 configs=[dict(target='iron',gate='spout',strength=.3,kind='joint'),dict(target='iron',gate='spout',strength=1,kind='shape')]
 Parallel(n_jobs=3)(delayed(run)(c,s) for c in configs for s in [42,20261101])
