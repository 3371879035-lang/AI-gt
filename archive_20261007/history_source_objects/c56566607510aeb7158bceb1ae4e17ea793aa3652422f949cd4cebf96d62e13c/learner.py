"""Original E235 network/SAM, paired FIT-only fixed-clock loss. Lazy numerical imports."""
import copy,hashlib,json
import anchor_common as c
def warm_module():
    sharp=c.load(c.H/'sealed/sharpness.py','sharpness')
    return c.load(c.H/'sealed/warm_sharpness.py','_anchor_original_E235'),sharp
def state_hash(network):
    h=hashlib.sha256()
    for name,tensor in sorted(network.state_dict().items()):
        a=tensor.detach().cpu().contiguous().numpy();h.update(json.dumps([name,str(a.dtype),list(a.shape)],separators=(',',':')).encode());h.update(a.tobytes(order='C'))
    return h.hexdigest()
def construct(stage,names):
    import torch
    m,_=warm_module();bundle=c.read(c.H.parent/'BUNDLE_INVENTORY.json')['stages']['selection' if stage=='selected' else 'refit']
    entries=bundle['mutable13'];checkpoints=[];sources=[]
    for entry in entries:
        for k in ('checkpoint','source','metadata'):
            if c.sha(entry[k]['path'])!=entry[k]['sha256']:raise ValueError('Initial component hash')
        checkpoints.append(torch.load(entry['checkpoint']['path'],map_location='cpu',weights_only=True))
        sources.append(__import__('pathlib').Path(entry['source']['path']).read_text('utf-8-sig'))
    config=dict(coefficients=[e['coefficient'] for e in entries],freeze_bodies=False,objective='pooled',max_epochs=20,batch_size=128,learning_rate=.0003,weight_decay=0.,sharp_radius=.05)
    model=m.JointExperts(config,names,c.SEED,checkpoints,sources)
    return model
class FitOnly:
    def __init__(self,model,fit_x,fit_time,fit_base):
        import numpy as np,torch
        _,self.sharp=warm_module();self.np,self.torch=np,torch;self.model=model
        self.model.loss_scale=float(fit_time.mean());self.inputs=model.network.inputs(fit_x)
        with torch.no_grad():self.anchor=model.anchor_network.values(self.inputs)
        self.truth=torch.tensor(fit_time,dtype=torch.float64);self.base=torch.tensor(fit_base,dtype=torch.float64)
        self.optimizer=torch.optim.AdamW([p for p in model.network.parameters() if p.requires_grad],lr=.0003,weight_decay=0.)
        self.rng=np.random.default_rng(c.SEED)
        # Original E235 consumes this unused bag draw before minibatch order.
        self.rng.random((len(fit_x),13));self.updates=0;self.training_vjps=0;self.sharpness_vjps=0;self.order_sha256=[]
    def epoch(self,epoch,callback):
        np=self.np;model=self.model;callback();model.network.train();order=self.rng.permutation(len(self.truth))
        self.order_sha256.append(hashlib.sha256(order.astype('<i8').tobytes()).hexdigest());rows=[]
        for start in range(0,len(order),128):
            callback();ids=order[start:start+128]
            def closure():
                pred=self.base[ids]+model.network.delta([a[ids] for a in self.inputs],self.anchor[ids],model.loss_scale)
                return abs(pred-self.truth[ids]).mean()/model.loss_scale
            step=self.sharp.sharpness_step(model.network.parameters(),self.optimizer,closure,.05)
            self.updates+=1;self.training_vjps+=1
            self.sharpness_vjps+=int(step['gradient_norm']!=0)
            rows.append(step)
        model.epochs=epoch
        model.network.eval()
        with self.torch.no_grad():pred=self.base+model.network.delta(self.inputs,self.anchor,model.loss_scale)
        return dict(epoch=epoch,training_base_objective=float(np.mean([r['base_loss'] for r in rows])),
            training_perturbed_objective=float(np.mean([r['sharp_loss'] for r in rows])),train_time_mae=float(abs(pred-self.truth).mean()),
            optimizer_updates=self.updates,training_vjps=self.training_vjps,sharpness_vjps=self.sharpness_vjps,query_metrics_absent=True)
def restore(path):
    m,_=warm_module();return m.JointExperts.load(path)
