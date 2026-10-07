from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
old_start=t.index("class Policy:")
old_end=t.index("# ---------------- data ----------------")
new_policy='''class Policy:
    """UCB1 exploration controller (Dream-RSI: improved from replay, deployed to real search).
    Per gene-value bandit: mean reward + c*sqrt(log N / n). eps-greedy floor keeps new directions alive."""
    def __init__(self,space,seed=0,c=0.6,eps=0.15):
        self.space=space; self.keys=list(space)
        self.n={k:np.zeros(len(space[k])) for k in self.keys}
        self.s={k:np.zeros(len(space[k])) for k in self.keys}
        self.N=0; self.c=c; self.eps=eps
        self.rng=np.random.default_rng(seed)
    def sample(self,temp=1.0):
        cfg={}
        for k in self.keys:
            m=len(self.space[k])
            if self.N<m*2 or self.rng.random()<self.eps:
                cfg[k]=int(self.rng.integers(m)); continue
            n=np.maximum(self.n[k],1); mu=self.s[k]/n
            ucb=mu+self.c*np.sqrt(np.log(self.N+2)/n)
            cfg[k]=int(np.argmax(ucb))
        return cfg
    def update(self,samples,advs):
        """online bandit update: attribute the group-relative advantage to each chosen value"""
        self.N+=1
        for cfg,a in zip(samples,advs):
            for k in self.keys:
                self.n[k][cfg[k]]+=1
                self.s[k][cfg[k]]+=float(a)

'''
t=t[:old_start]+new_policy+t[old_end:]
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("UCB policy installed (was GRPO)")