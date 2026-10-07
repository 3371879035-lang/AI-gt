"""Learn residual sign/severity distributions instead of another point regressor.

Time-only multinomial, ordered-threshold and joint Iron/Time categorical
distributions use the same lawful W07 origin. Joint prediction marginalizes
the unknown Iron category rather than conditioning on query truth. All bins,
representatives, priors and models are fitted inside the supplied fit subset.
"""
from pathlib import Path
import joblib
import numpy as np
from catboost import CatBoostClassifier


def decreasing_projection(values):
    result = np.empty_like(values)
    for row, vector in enumerate(values):
        blocks = []
        for j, value in enumerate(vector):
            blocks.append([float(value), 1, j, j+1])
            while len(blocks)>1 and blocks[-2][0]<blocks[-1][0]:
                b = blocks.pop(); a = blocks.pop(); n = a[1]+b[1]
                blocks.append([(a[0]*a[1]+b[0]*b[1])/n, n, a[2], b[3]])
        for value, _, start, end in blocks: result[row,start:end] = value
    return result


class OrdinalResidualDistribution:
    def __init__(self, config, names, seed):
        self.config = dict(config); self.names = list(names); self.seed = int(seed); self.epochs = 0

    def features(self, x, parent):
        out = np.column_stack([np.asarray(x, float), np.log(np.maximum(parent, 1e-6))]).astype(object)
        if self.spout is not None: out[:, self.spout] = [str(v) for v in x[:,self.spout]]
        return out

    def fit(self, x, y, parent, epochs, callback):
        self.spout = self.names.index('spout_no') if 'spout_no' in self.names else None
        residual = y-parent; self.bins = int(self.config.get('bins',7))
        self.thresholds = np.quantile(residual[:,1], np.arange(1,self.bins)/self.bins)
        time_class = np.searchsorted(self.thresholds, residual[:,1], side='right')
        global_median = np.median(residual[:,1])
        self.representatives = np.array([np.median(residual[time_class==j,1]) if np.any(time_class==j) else global_median for j in range(self.bins)])
        self.prior = np.bincount(time_class,minlength=self.bins)/len(x)
        self.lower = y.min(0)*.25; self.upper = y.max(0)*4
        tx = self.features(x,parent); self.models = []; self.constants = []
        mode = self.config['mode']
        if mode == 'ordered_thresholds': labels = [(residual[:,1]>t).astype(int) for t in self.thresholds]
        elif mode == 'joint_categories':
            self.iron_thresholds = np.quantile(residual[:,0], [1/3,2/3])
            iron_class = np.searchsorted(self.iron_thresholds,residual[:,0],side='right')
            labels = [time_class*3+iron_class]
        elif mode == 'time_categories': labels = [time_class]
        else: raise ValueError('Unknown distribution mechanism')
        for i,label in enumerate(labels):
            callback(); classes = np.unique(label)
            if len(classes)==1:
                self.models.append(None); self.constants.append(int(classes[0])); continue
            model = CatBoostClassifier(iterations=epochs,depth=4,learning_rate=.03,l2_leaf_reg=10,
                loss_function='Logloss' if mode=='ordered_thresholds' else 'MultiClass',
                random_seed=self.seed+i,thread_count=1,verbose=False,allow_writing_files=False)
            model.fit(tx,label,cat_features=[] if self.spout is None else [self.spout])
            self.models.append(model); self.constants.append(None); callback()
        self.epochs = epochs

    def probabilities(self, x, parent, epochs=None):
        tx = self.features(x,parent); mode = self.config['mode']; count = self.epochs if epochs is None else epochs
        if mode == 'ordered_thresholds':
            survival = []
            for model,constant in zip(self.models,self.constants):
                survival.append(np.full(len(x),float(constant)) if model is None else model.predict_proba(tx,ntree_end=count)[:,1])
            survival = decreasing_projection(np.column_stack(survival))
            probability = np.column_stack([1-survival[:,0],survival[:,:-1]-survival[:,1:],survival[:,-1]])
        else:
            nclass = self.bins*(3 if mode=='joint_categories' else 1); full = np.zeros((len(x),nclass))
            model = self.models[0]
            if model is None: full[:,self.constants[0]] = 1
            else: full[:,model.classes_.astype(int)] = model.predict_proba(tx,ntree_end=count)
            probability = full.reshape(len(x),self.bins,3).sum(2) if mode=='joint_categories' else full
        # Train-fitted prior prevents numerical zero-density gaps; not query calibration.
        return .95*probability+.05*self.prior

    def predict_at(self,x,parent,epochs):
        if epochs == 0: return np.asarray(parent,float).copy()
        probability = self.probabilities(x,parent,epochs); cdf = probability.cumsum(1)-.5*probability
        residual = np.array([np.interp(.5, row, self.representatives) for row in cdf])
        out = np.asarray(parent,float).copy(); out[:,1] = np.clip(parent[:,1]+residual,self.lower[1],self.upper[1])
        return out

    def predict(self,x,parent): return self.predict_at(x,parent,self.epochs)

    def save(self,path): joblib.dump({'schema':'ordinal_residual_distribution_v1','state':self.__dict__},Path(path))

    @classmethod
    def load(cls,path):
        data = joblib.load(path)
        if data['schema']!='ordinal_residual_distribution_v1': raise ValueError('Wrong distribution checkpoint')
        model = cls.__new__(cls); model.__dict__.update(data['state']); return model


def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    if selected_settings is not None and selection_y is not None: raise ValueError('Outer labels prohibited')
    if selected_settings is None and selection_y is None: raise ValueError('Internal selection required')
    fixed = dict(selected_settings) if selected_settings is not None else {'epochs':0,'mode':config['mode'],'bins':config.get('bins',7)}
    if (fixed['mode'],fixed['bins']) != (config['mode'],config.get('bins',7)): raise ValueError('Frozen distribution differs')
    maximum = fixed['epochs'] if selected_settings is not None else config.get('max_epochs',300)
    model = OrdinalResidualDistribution(config,names,seed); curves = []
    if maximum:
        model.fit(x,y,parent,maximum,callback)
        best = float(abs(qparent[:,1]-selection_y[:,1]).mean()) if selection_y is not None else None
        checkpoints = list(range(50,maximum+1,50))
        if not checkpoints or checkpoints[-1] != maximum: checkpoints.append(maximum)
        for count in checkpoints:
            callback(); pred = model.predict_at(qx,qparent,count); tp = model.predict_at(x,parent,count)
            row = {'epoch':count,'train_time_mae':float(abs(tp[:,1]-y[:,1]).mean()),'mode':config['mode'],
                   'query_labels_used_for_fit':False,'query_iron_target_observed':False}
            if selection_y is not None:
                value = float(abs(pred[:,1]-selection_y[:,1]).mean()); row['internal_selection_time_mae'] = value
                if value < best: best = value; fixed['epochs'] = count
            curves.append(row)
        model.epochs = fixed['epochs']
    return {'model':model,'prediction':model.predict(qx,qparent),'train_prediction':model.predict(x,parent),
            'selected_settings':fixed,'selected_iterations':fixed['epochs'],'curves':curves}
