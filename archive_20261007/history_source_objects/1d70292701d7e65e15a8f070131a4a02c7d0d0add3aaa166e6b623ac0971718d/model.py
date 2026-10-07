"""FIT-only target-specific neural GAM; optional GAMI marginal-clarity pair test.
Original compact implementation; formulation reference: Yang et al., GAMI-Net (2021),
SelfExplainML/GamiNet-PyTorch layers.get_clarity_loss and staged training.
This is neither exact functional ANOVA nor a complete reproduction of GAMI-Net.
"""
import torch
from torch import nn

PAIR_SPEC=((0,"fuel_rate","all_quality"),(1,"coal_rate","all_quality"),
           (1,"lower_press_diff","coke_rate"),(1,"upper_press_diff","coke_rate"))

class Bank(nn.Module):
    def __init__(self,count,dimensions):
        super().__init__()
        self.weights=nn.ParameterList()
        self.biases=nn.ParameterList()
        for a,b in zip(dimensions[:-1],dimensions[1:]):
            w=nn.Parameter(torch.empty(count,a,b)); bias=nn.Parameter(torch.empty(count,b))
            nn.init.uniform_(w,-a**-.5,a**-.5); nn.init.uniform_(bias,-a**-.5,a**-.5)
            self.weights.append(w);self.biases.append(bias)
        nn.init.zeros_(self.weights[-1]);nn.init.zeros_(self.biases[-1])
    def forward(self,x):
        for i,(w,b) in enumerate(zip(self.weights,self.biases)):
            x=torch.einsum("bmi,mio->bmo",x,w)+b
            if i<len(self.weights)-1:x=torch.relu(x)
        return x.squeeze(-1)

class StagedGAM(nn.Module):
    def __init__(self,fit,config):
        super().__init__()
        raw=torch.as_tensor(fit["raw22"],dtype=torch.float32).detach().clone()
        y=torch.as_tensor(fit["targets"],dtype=torch.float32).detach().clone()
        if raw.ndim!=2 or raw.shape[1]!=22 or y.shape!=(len(raw),2):raise ValueError("FIT dimensions")
        if not torch.isfinite(raw).all() or not torch.isfinite(y).all():raise ValueError("nonfinite FIT")
        names=list(fit["feature_names"])
        if len(names)==21:names.append("spout_no")
        if len(names)!=22 or names[-1]!="spout_no" or len(set(names))!=22:raise ValueError("feature schema")
        if not torch.isin(raw[:,-1],torch.tensor([1.,2.])).all():raise ValueError("spout category")
        units=torch.as_tensor(fit.get("fit_units",y.abs().mean(0)),dtype=torch.float32).detach().clone()
        if units.shape!=(2,) or not torch.isfinite(units).all() or not (units>0).all():raise ValueError("FIT units")
        scale=raw[:,:21].std(0,unbiased=False)
        scale=torch.where(scale>1e-8,scale,torch.ones_like(scale))
        self.register_buffer("fit_mean",raw[:,:21].mean(0));self.register_buffer("fit_scale",scale)
        self.register_buffer("fit_units",units);self.register_buffer("_fit_raw",raw)
        self.register_buffer("main_center",torch.zeros(2,21))
        self.register_buffer("phase_code",torch.tensor(0,dtype=torch.int64))
        self.register_buffer("clarity_weight",torch.tensor(float(config.get("clarity_lambda",0.1))))
        if abs(float(self.clarity_weight)-.1)>1e-7:raise ValueError("frozen clarity coefficient must be 0.1")
        idx=[[names.index(a),names.index(b)] for _,a,b in PAIR_SPEC]
        self.register_buffer("pair_indices",torch.tensor(idx,dtype=torch.int64))
        self.register_buffer("pair_targets",torch.tensor([t for t,_,_ in PAIR_SPEC],dtype=torch.int64))
        self.main=Bank(42,[1,20,1]);self.pairs=Bank(4,[2,20,20,1])
        self.category=nn.Parameter(torch.zeros(2,2))
        self.intercept=nn.Parameter(y.mean(0)/units)
        self.set_phase(config.get("phase","main"))
    def _raw(self,raw):
        raw=torch.as_tensor(raw,device=self.fit_mean.device,dtype=self.fit_mean.dtype)
        if raw.ndim!=2 or raw.shape[1]!=22:raise ValueError("raw22 dimensions")
        if not torch.isfinite(raw).all():raise ValueError("nonfinite query features")
        if not torch.isin(raw[:,-1],raw.new_tensor([1.,2.])).all():raise ValueError("spout category")
        return raw
    def _main_values(self,raw):
        z=(raw[:,:21]-self.fit_mean)/self.fit_scale
        xx=z[:,None,:].expand(-1,2,-1).reshape(len(z),42,1)
        return self.main(xx).reshape(len(z),2,21),z
    def components(self,raw22):
        raw=self._raw(raw22);main,z=self._main_values(raw)
        cat=self.category[(raw[:,-1].long()-1)]
        pair=self.pairs(z[:,self.pair_indices])
        all_pair=torch.zeros(len(raw),2,dtype=raw.dtype,device=raw.device)
        all_pair.scatter_add_(1,self.pair_targets.expand(len(raw),-1),pair)
        normalized=self.intercept+cat+main.sum(-1)+all_pair
        return {"normalized_main":main,"centered_main":main-self.main_center,
                "normalized_category":cat,"normalized_pairs":pair,
                "normalized_intercept":self.intercept,"physical":normalized*self.fit_units}
    def forward(self,raw22):return self.components(raw22)["physical"]
    def set_phase(self,phase):
        if phase not in ("main","pair"):raise ValueError("unknown phase")
        if phase=="pair" and int(self.phase_code)==0:
            with torch.no_grad():self.main_center.copy_(self._main_values(self._fit_raw)[0].mean(0))
        self.phase_code.fill_(0 if phase=="main" else 1)
        for p in self.main.parameters():p.requires_grad_(phase=="main")
        self.category.requires_grad_(phase=="main");self.intercept.requires_grad_(phase=="main")
        for p in self.pairs.parameters():p.requires_grad_(phase=="pair")
        return self
    def loss_terms(self,raw22,targets,phase,arm):
        if phase not in ("main","pair") or int(self.phase_code)!=(phase=="pair"):raise ValueError("phase not bound")
        if (phase=="main" and arm not in ("M","P","C")) or (phase=="pair" and arm not in ("P","C")):raise ValueError("arm")
        c=self.components(raw22);y=torch.as_tensor(targets,device=self.fit_units.device,dtype=self.fit_units.dtype)
        if y.shape!=c["physical"].shape or not torch.isfinite(y).all():raise ValueError("FIT target dimensions/nonfinite")
        mae=((c["physical"]-y).abs()/self.fit_units).mean()
        clarity=mae.new_zeros(())
        if phase=="pair":
            m=c["centered_main"].detach();h=c["normalized_pairs"]
            for k,(target,_,_) in enumerate(PAIR_SPEC):
                a,b=self.pair_indices[k]
                clarity=clarity+(m[:,target,a]*h[:,k]).mean().abs()+(m[:,target,b]*h[:,k]).mean().abs()
        loss=mae+(self.clarity_weight*clarity if phase=="pair" and arm=="C" else 0)
        return {"loss":loss,"mae":mae,"clarity":clarity}
    @torch.no_grad()
    def diagnostics(self,raw22):
        c=self.components(raw22)
        return {"phase":"main" if int(self.phase_code)==0 else "pair","parameter_count":sum(p.numel() for p in self.parameters()),
                "trainable_parameter_count":sum(p.numel() for p in self.parameters() if p.requires_grad),
                "negative_or_zero_predictions":(c["physical"]<=0).sum(0).tolist(),
                "main_output_rms":c["normalized_main"].square().mean().sqrt().item(),
                "pair_output_rms":c["normalized_pairs"].square().mean().sqrt().item(),
                "main_center_maxabs":self.main_center.abs().max().item(),"clarity_lambda":float(self.clarity_weight),
                "physical_decode":"linear original units; no clamp/exp","finite":bool(torch.isfinite(c["physical"]).all())}

def create_model(fit_packet,config):return StagedGAM(fit_packet,config)
