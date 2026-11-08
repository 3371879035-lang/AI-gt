"""Joint finite scale/amplitude search with shared span lower bounds."""
import numpy as np
from posterior_grammar import PosteriorGrammar

class CompressedGrammar(PosteriorGrammar):
    def __init__(self,amplitude_grid=.01,amplitude_radius=1,offset=False,max_nodes=200000):
        super().__init__(grid=.2,radius=2,offset=offset)
        self.amplitude_grid=amplitude_grid;self.amplitude_radius=amplitude_radius;self.max_nodes=max_nodes

    def fit(self,X,y,reference,context,training_offset=None):
        super().fit(X,y,reference,context,training_offset)
        yy=np.asarray(y).copy()
        if self.offset:yy-=np.asarray(training_offset)-reference.predict(X)
        a=self.design(X);am=a.mean(0);ym=float(yy.mean());yc=yy-ym;ac=a-am
        primitive_groups=[[1]]+self.groups
        options=[];states=[]
        for j,group in enumerate(primitive_groups):
            row=[]
            for column in group:
                eligible=np.flatnonzero(self.indices[:,j]==column)
                best=eligible[np.argmin(self.rss[eligible])]
                estimate=self.component_coefficients[best,j]/self.shrink
                anchor=np.rint(estimate/self.amplitude_grid)*self.amplitude_grid
                for shift in range(-self.amplitude_radius,self.amplitude_radius+1):
                    amplitude=float(anchor+shift*self.amplitude_grid)
                    row.append((int(column),amplitude))
            states.append(row)
        u,s,vh=np.linalg.svd(ac[:,1:],full_matrices=False);keep=s>1e-11*s[0]
        compressed=np.zeros((sum(keep),a.shape[1]));compressed[:,1:]=s[keep,None]*vh[keep]
        yp=u[:,keep].T@yc;orthogonal=max(0.,float(yc@yc-yp@yp))
        values=[np.column_stack([compressed[:,col]*amp for col,amp in group]) for group in states]
        order=sorted(range(len(states)),key=lambda j:-float(np.std(values[j],axis=1).sum()))
        projections=[]
        for depth in range(len(order)+1):
            cols=[col for j in order[depth:] for col in primitive_groups[j]]
            if cols:
                uu,ss,_=np.linalg.svd(compressed[:,cols],full_matrices=False)
                q=uu[:,ss>1e-11*ss[0]];p=np.eye(len(yp))-q@q.T
            else:p=np.eye(len(yp))
            projections.append(p)
        mapidx=int(np.argmin(self.rss));selected=[]
        for j,group in enumerate(states):
            col=int(self.indices[mapidx,j]);amp=self.component_coefficients[mapidx,j]/self.shrink
            eligible=[k for k,item in enumerate(group) if item[0]==col]
            selected.append(min(eligible,key=lambda k:abs(group[k][1]-amp)))
        residual=yp-sum(values[j][:,selected[j]] for j in range(len(states)))
        best_loss=orthogonal+float(residual@residual);best=selected.copy();selected=[0]*len(states)
        nodes=0;leaves=0;pruned=0;limit=False;margin=1e-9*(1+float(yc@yc))
        projected_options=[projections[d+1]@values[j] for d,j in enumerate(order)]

        def search(depth,residual):
            nonlocal nodes,leaves,pruned,best_loss,best,limit
            if nodes>=self.max_nodes:limit=True;return
            nodes+=1
            if depth==len(order):
                leaves+=1;loss=orthogonal+float(residual@residual)
                if loss<best_loss:best_loss=loss;best=selected.copy()
                return
            j=order[depth];r=projections[depth+1]@residual
            residuals=r[:,None]-projected_options[depth]
            bounds=orthogonal+np.sum(residuals*residuals,axis=0)
            for choice in np.argsort(bounds):
                if bounds[choice]>best_loss+margin:pruned+=1;continue
                selected[j]=int(choice)
                search(depth+1,residual-values[j][:,choice])
                if limit:return
        search(0,yp)
        self.compressed_coefficients=np.zeros(a.shape[1]);chosen=[]
        for j,index in enumerate(best):
            col,amp=states[j][index];self.compressed_coefficients[col]=amp;chosen.append(dict(column=col,amplitude=amp,scale=(None if j==0 else float(self.options[j-1][primitive_groups[j].index(col)]))))
        self.compressed_coefficients[0]=ym-am@self.compressed_coefficients
        replay=float(np.sum((a@self.compressed_coefficients-yy)**2))
        self.search_states=states
        self.diagnostics.update(amplitude_grid=self.amplitude_grid,amplitude_radius=self.amplitude_radius,joint_states=int(np.prod([len(q) for q in states])),visited_nodes=nodes,leaves=leaves,pruned_branches=pruned,complete=not limit,compressed_loss=best_loss,replayed_loss=replay,loss_difference=abs(replay-best_loss),chosen=chosen,bound_scope='Numerical span relaxation with roundoff margin; no exact rational certificate. Every reported complete search covers its generated finite joint scale/amplitude state space.')
        return self

    def predict(self,X,temperature=None):return self.design(X)@self.compressed_coefficients
