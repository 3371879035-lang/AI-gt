"""Unit-audited mechanism proxies, not a complete blast-furnace simulation.

All fitted constants use training inputs only. Original values/labels never change.
Pressure relations are soft hypotheses because snapshots are synthetic. The pressure
penalty is centered at train residual medians, not asserted as exact physical truth.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from learnerclean import FEATURES, PredictiveReconciler


class PhysicsView:
    def __init__(self, expanded=False):
        self.expanded=bool(expanded)

    def _check(self,x):
        if not isinstance(x,pd.DataFrame) or set(x.columns)!=set(FEATURES+['spout_no']):
            raise ValueError('Require official 21 inputs and spout only; no IDs/labels')
        a=x[FEATURES].to_numpy(float)
        if not len(x) or not np.isfinite(a).all():raise ValueError('Empty/nonfinite input')
        for c in ['air_volume','coal_rate','air_speed','total_press_diff','lower_press_diff','upper_press_diff']:
            if (x[c]<=0).any():raise ValueError('Nonpositive denominator: '+c)
        if (x[['hot_air_temp','furnace_top_temp_avg','furnace_throat_temp']]<=-273.15).any().any():
            raise ValueError('Below absolute zero')
        if self.expanded and (x[['fuel_rate','coke_rate','all_quality','consumption']]<=0).any().any():
            raise ValueError('Nonpositive normalized proxy')
        return x

    def fit(self,x):
        x=self._check(x)
        self.medians_=x[FEATURES].median()
        self.n_train_=len(x)
        self.feature_names_=list(self.transform(x).columns)
        return self

    def transform(self,x):
        x=self._check(x)
        q=x.air_volume;v=x.air_speed;dp=x.total_press_diff
        dpt=x.hot_air_press-x.furnace_top_press
        dps=x.upper_press_diff+x.lower_press_diff
        th=x.hot_air_temp+273.15;tt=x.furnace_top_temp_avg+273.15;tf=x.furnace_throat_temp+273.15
        coal=x.coal_rate*1000/60 # t/h -> kg/min
        oxy=x.oxygen/60        # Nm3/h -> Nm3/min
        # v is recorded wind velocity, not known packed-bed superficial velocity.
        # q is standard flow; none of these are true permeability coefficients.
        f=pd.DataFrame({
            'ph_hot_top_drop_kPa':dpt,
            'ph_sum_drop_kPa':dps,
            'ph_stove_drop_kPa':x.cold_air_press-x.hot_air_press,
            'ph_upper_drop_share':x.upper_press_diff/dps,
            'ph_pressure_sum_resid_kPa':dp-dps,
            'ph_pressure_hot_resid_kPa':dpt-dp,
            'ph_resistance_Q1_index':dp/(q/self.medians_['air_volume']),
            'ph_resistance_Q2_index':dp/(q/self.medians_['air_volume'])**2,
            'ph_resistance_v1_index':dp/(v/self.medians_['air_speed']),
            'ph_resistance_v2_index':dp/(v/self.medians_['air_speed'])**2,
            'ph_upper_resistance_Q2':x.upper_press_diff/(q/self.medians_['air_volume'])**2,
            'ph_lower_resistance_Q2':x.lower_press_diff/(q/self.medians_['air_volume'])**2,
            'ph_hot_top_delta_K':th-tt,
            'ph_hot_throat_delta_K':th-tf,
            'ph_throat_top_delta_K':tf-tt,
            'ph_top_hot_kelvin_ratio':tt/th,
            'ph_throat_hot_kelvin_ratio':tf/th,
            # Not kW or total energy: cp, composition, effective gas paths unknown.
            'ph_heat_carry_proxy_Nm3K_min':q*(th-tt),
            'ph_heat_per_coal_proxy_Nm3K_kg':q*(th-tt)/coal,
            # Ratio of extra oxygen stream to listed air, not oxygen mole fraction.
            'ph_oxygen_volume_ratio':oxy/q,
            'ph_coal_loading_kg_Nm3':coal/q,
            'ph_oxygen_per_coal_Nm3_kg':oxy/coal,
        },index=x.index)
        if self.expanded:
            # These are empirical, dimensionless interactions. Ambiguous '103'
            # units are not silently interpreted as kg/t or percent.
            norm=x[FEATURES]/self.medians_
            f['em_fuel_coke_relative_ratio']=norm.fuel_rate/norm.coke_rate
            f['em_grade_consumption_relative_product']=norm.all_quality*norm.consumption
            f['em_coal_fuel_relative_ratio']=norm.coal_rate/norm.fuel_rate
            f['em_oxygen_utilization_product']=norm.oxygen*norm.gas_rate
            f['em_blast_utilization_product']=norm.air_volume*norm.gas_rate
            f['em_pig_blast_ratio']=norm.pig/norm.air_volume
            f['em_humidity_heat_ratio']=norm.humidity/norm.hot_air_temp
            f['em_fuel_temperature_ratio']=norm.fuel_rate/norm.hot_air_temp
        if not np.isfinite(f.to_numpy()).all():raise ValueError('Nonfinite derived features')
        return f


class PressureReconciler:
    """B5 conditional coder + two Huber pressure residual soft penalties.

    E=.5|z-u|² + lambda sum skill Huber((Bz-b)/sigma)
      + eta sum Huber((Araw*(center+scale*z)-train_median_residual)/sigma_phys).
    No fictitious liquid levels/taphole dimensions or labelled target constraints.
    """
    def __init__(self,coder:PredictiveReconciler,eta=.1):
        self.coder=coder;self.eta=float(eta)
        if self.eta<0:raise ValueError('Negative pressure penalty')

    def fit(self,x):
        x=self.coder._check(x)
        if x.shape[1]!=len(FEATURES):raise ValueError('Wrong dimensionality')
        self.Araw_=np.zeros((2,len(FEATURES)))
        for j,d in enumerate([
            {'total_press_diff':1,'upper_press_diff':-1,'lower_press_diff':-1},
            {'hot_air_press':1,'furnace_top_press':-1,'total_press_diff':-1}]):
            for c,v in d.items():self.Araw_[j,FEATURES.index(c)]=v
        residual=x@self.Araw_.T
        self.offset_=np.median(residual,axis=0)
        self.sig_phys_=np.maximum(np.median(np.abs(residual-self.offset_),axis=0)/.6744897501960817,.1)
        pc=self.coder
        self.P_=self.Araw_*pc.scale_
        self.t_=self.offset_-self.Araw_@pc.center_
        self.n_train_=len(x)
        return self

    def energy(self,z,u):
        e=self.coder.energy(z,u)
        r=(z@self.P_.T-self.t_)/self.sig_phys_
        h=np.where(np.abs(r)<=1,.5*r*r,np.abs(r)-.5)
        return e+self.eta*np.sum(h,axis=1)

    def transform(self,x,return_trace=False):
        if self.eta==0:return self.coder.transform(x,return_trace)
        pc=self.coder;x=pc._check(x);u=(x-pc.center_)/pc.scale_
        residual=u@pc.B_.T-pc.b_;quality=pc._quality(residual)
        gate=np.clip((quality-pc.gate_threshold_)/pc.gate_span_,0,1)
        if pc.skill_.sum()==0:gate[:]=0
        C=np.vstack([pc.B_,self.P_]);b=np.r_[pc.b_,self.t_]
        sig=np.r_[pc.sigma_,self.sig_phys_]
        w0=np.r_[pc.lam*pc.skill_,np.repeat(self.eta,2)]/sig**2
        z=u.copy();trace=[self.energy(z,u)];eye=np.eye(len(FEATURES))
        for _ in range(pc.n_steps):
            r=(z@C.T-b)/sig
            w=w0/np.maximum(1,np.abs(r))
            A=eye[None]+np.einsum('ji,bj,jk->bik',C,w,C,optimize=True)
            v=u+(w*b)@C
            z=np.linalg.solve(A,v[...,None])[...,0]
            trace.append(self.energy(z,u))
        move=z-u
        # Same max movement as original coder. Preserve positivity for divisors
        # through rowwise shrinkage, not per-feature arbitrary clipping.
        trust=np.minimum(1,pc.max_move/np.maximum(np.max(np.abs(move),axis=1),1e-15))
        physical_move=move*pc.scale_
        ratio=np.where(physical_move<0,.95*x/np.maximum(-physical_move,1e-15),np.inf)
        trust=np.minimum(trust,np.minimum(1,np.min(ratio,axis=1)))
        z=u+trust[:,None]*move;clean_u=u+gate[:,None]*(z-u)
        out={'clean':clean_u*pc.scale_+pc.center_,'latent':z*pc.scale_+pc.center_,
             'errors':np.clip(residual/pc.sigma_,-10,10)*pc.skill_,
             'quality':quality,'gate':gate,'energy_before':trace[0],
             'energy_after':self.energy(clean_u,u)}
        if return_trace:out['energy_trace']=np.stack(trace)
        return out
