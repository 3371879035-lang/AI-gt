"""Fit-local tabular preprocessing and inner-only epoch selection.

All implementations are architecture-inspired, trained from scratch on supplied
official fit rows. No downloads, external weights, or official-score rewards.
"""
import copy
import numpy as np
import torch


def threads():
    torch.set_num_threads(1)


class Preprocessor:
    def __init__(self, x, names, n_bins=8):
        if len(names) != 22 or len(set(names)) != 22 or 'spout_no' not in names:
            raise ValueError('Expected the 22 official fields including spout_no')
        self.names = list(names)
        self.cat_index = names.index('spout_no')
        self.num_indices = [i for i in range(22) if i != self.cat_index]
        x = np.asarray(x, float)
        self.center = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
        self.center = np.where(np.isfinite(self.center), self.center, 0)
        filled = np.where(np.isfinite(x), x, self.center)
        self.scale = np.maximum(filled.std(0), 1e-6)
        self.levels = np.unique(filled[:, self.cat_index]).tolist()
        self.n_bins = int(n_bins)
        z = (filled[:, self.num_indices] - self.center[self.num_indices]) / self.scale[self.num_indices]
        self.knots = np.quantile(z, np.linspace(0, 1, self.n_bins + 1), axis=0).T
        self.output_dim = 21 * (self.n_bins + 1) + len(self.levels) + 1

    def transform(self, x):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != 22:
            raise ValueError('Expected X[N,22]')
        filled = np.where(np.isfinite(x), x, self.center)
        z = np.clip((filled[:, self.num_indices] - self.center[self.num_indices]) / self.scale[self.num_indices], -8, 8)
        left = self.knots[:, :-1]; right = self.knots[:, 1:]
        ramps = np.clip((z[:, :, None] - left[None]) / np.maximum(right-left, 1e-5)[None], 0, 1)
        # Keep the linear channel too; saturated bins do not discard tail values.
        num = np.concatenate((z[:, :, None], ramps), axis=2).reshape(len(x), -1)
        cat = np.zeros((len(x), len(self.levels)+1), dtype=float)
        indices = {v:i for i,v in enumerate(self.levels)}
        for row, value in enumerate(filled[:, self.cat_index]):
            cat[row, indices.get(value, len(self.levels))] = 1
        return np.concatenate((num, cat), axis=1).astype('float32')


class TabularModel:
    network_class = None

    def __init__(self, net, config, prep, yc, ys, memory_x=None, memory_y=None):
        self.net = net; self.config = config; self.prep = prep
        self.yc = yc; self.ys = ys; self.memory_x = memory_x; self.memory_y = memory_y

    def normalized(self, x, exclude=None, steps=None, diagnostics=False):
        self.net.eval(); outputs=[]; traces=[]
        tx = self.prep.transform(x)
        with torch.enable_grad():
            for start in range(0, len(tx), 128):
                q = torch.from_numpy(tx[start:start+128])
                ex = None if exclude is None else torch.from_numpy(np.asarray(exclude[start:start+128]))
                if self.memory_x is None:
                    members, trace = self.net(q, steps=steps, training_graph=False)
                    p = members.mean(1)
                else:
                    p, trace = self.net(q, torch.from_numpy(self.memory_x), torch.from_numpy(self.memory_y), exclude=ex)
                outputs.append(p.detach().numpy())
                if diagnostics: traces.append(trace)
        prediction = np.concatenate(outputs) if outputs else np.empty((0,2), dtype='float32')
        return prediction, traces

    def predict(self, x, parent=None):
        threads(); p,_ = self.normalized(x)
        p = p*self.ys+self.yc
        if self.config.get('target_mode') == 'parent_residual':
            if parent is None or np.asarray(parent).shape != p.shape:
                raise ValueError('Residual query requires its legal matching parent')
            p = p + parent
        return p

    def predict_train(self, x, parent=None):
        ex = None if self.memory_x is None else np.arange(len(x), dtype=np.int64)
        p,_ = self.normalized(x, exclude=ex)
        p = p*self.ys+self.yc
        return p + parent if self.config.get('target_mode') == 'parent_residual' else p

    def save(self, path):
        torch.save(dict(state=self.net.state_dict(), config=self.config, prep=self.prep.__dict__,
                        yc=self.yc,ys=self.ys,memory_x=self.memory_x,memory_y=self.memory_y), path)

    @classmethod
    def load(cls, path):
        threads(); value=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor); prep.__dict__.update(value.pop('prep'))
        net=cls.network_class(prep.output_dim,value['config']); net.load_state_dict(value.pop('state'))
        return cls(net,prep=prep,**value)


def fit_network(model_class, defaults, config, x, y, parent, query_x, query_parent, names, seed,
                selection_y=None, selected_settings=None, callback=None):
    threads()
    if (selection_y is None) == (selected_settings is None):
        raise ValueError('Use inner selection labels OR fixed refit settings, never both')
    x=np.asarray(x,float); y=np.asarray(y,float)
    if y.shape != (len(x),2) or not np.isfinite(y).all(): raise ValueError('Bad fit targets')
    if len(x)<3: raise ValueError('At least three fit rows required')
    c={**defaults,**config}
    if selected_settings is not None:
        for key in defaults:
            if key in selected_settings: c[key]=selected_settings[key]
        epochs=int(selected_settings['epochs'])
    else: epochs=int(c['max_epochs'])
    if not 1 <= epochs <= 350: raise ValueError('Frozen epoch budget outside bounds')
    if c.get('target_mode')=='parent_residual':
        if np.asarray(parent).shape != y.shape: raise ValueError('Fit OOF parent missing')
        target=y-parent
    else: target=y
    torch.manual_seed(int(seed)); rng=np.random.default_rng(seed)
    prep=Preprocessor(x,names,int(c['n_bins']))
    yc=np.median(target,axis=0); ys=np.maximum(np.std(target,axis=0),1e-3)
    # This is WMAPE with fit denominators. A common factor affects only optimizer
    # magnitude; the Iron/Time tradeoff equals the competition objective.
    weights=ys/np.maximum(np.abs(y).mean(0),1e-6); weights/=weights.mean()
    tx=torch.from_numpy(prep.transform(x)); ty=torch.from_numpy(((target-yc)/ys).astype('float32'))
    tw=torch.from_numpy(weights.astype('float32'))
    net=model_class.network_class(prep.output_dim,c)
    memory=model_class.__name__.startswith('Retrieval')
    model=model_class(net,c,prep,yc,ys,tx.numpy() if memory else None,ty.numpy() if memory else None)
    parameters=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(parameters,lr=float(c['lr']),weight_decay=float(c['weight_decay'])) if parameters else None
    curves=[]; best=float('inf'); state=None; best_epoch=0; stale=0
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape != (len(query_x),2) or not np.isfinite(selection_y).all(): raise ValueError('Bad inner labels')
    for epoch in range(1,epochs+1):
        if callback: callback()
        net.train(); losses=[]
        for start in range(0,len(x),int(c['batch_size'])):
            if start==0: order=rng.permutation(len(x))
            ix=order[start:start+int(c['batch_size'])]
            if opt is not None: opt.zero_grad()
            if memory:
                count=min(len(x),max(3,int(len(x)*float(c['memory_fraction']))))
                mi=rng.choice(len(x),count,replace=False)
                exclude=torch.from_numpy(ix[:,None]==mi[None,:])
                p,trace=net(tx[ix],tx[mi],ty[mi],exclude=exclude)
                loss=((p-ty[ix]).abs()*tw).mean()
                if c.get('pair_supervision',False):
                    loss=loss+pair_absolute_loss(trace['pair_predictions'],ty[ix],tw)
                if c.get('joint_pc',False):
                    loss=loss+float(c['intermediate_weight'])*((trace['initial']-ty[ix]).abs()*tw).mean()
                    loss=loss+float(c['energy_weight'])*trace['energy'][-1].mean()
            else:
                p,trace=net(tx[ix],training_graph=True)
                loss=((p-ty[ix,None,:]).abs()*tw).mean()
                if trace.get('initial') is not None:
                    loss=loss+float(c.get('intermediate_weight',.2))*((trace['initial']-ty[ix,None,:]).abs()*tw).mean()
                    loss=loss+float(c.get('energy_weight',.01))*trace['energy'][-1].mean()
            if opt is not None:
                loss.backward(); torch.nn.utils.clip_grad_norm_(parameters,5.); opt.step()
            losses.append(float(loss.detach()))
        if selection_y is not None:
            pred=model.predict(query_x,query_parent)
            validation=float((np.abs(pred-selection_y).sum(0)/np.abs(selection_y).sum(0)).mean())
            curves.append(dict(epoch=epoch,training_objective=float(np.mean(losses)),selection_wmape=validation))
            if validation < best-1e-7:
                best=validation; best_epoch=epoch; state=copy.deepcopy(net.state_dict()); stale=0
            else: stale+=1
            if opt is None or stale>=int(c['patience']): break
        else: curves.append(dict(epoch=epoch,training_objective=float(np.mean(losses))))
    if state is not None: net.load_state_dict(state)
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,
              'target_order':['Iron','Time'],'parent_used':c.get('target_mode')=='parent_residual',
              'architecture_inspired_not_exact_paper_reproduction':True,'fit_local_preprocessing':True}
    return dict(prediction=model.predict(query_x,query_parent),train_prediction=model.predict_train(x,parent),
                model=model,selected_settings=settings,curves=curves)


def pair_absolute_loss(predictions,truth,weights):
    return ((predictions-truth[:,None,:]).abs()*weights).mean()
