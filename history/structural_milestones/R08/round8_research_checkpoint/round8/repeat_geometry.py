from common8 import *
from geometry_search import run
if __name__=='__main__':
 Parallel(n_jobs=2)(delayed(run)('gaussian',16,8,s) for s in [42,20261101])
