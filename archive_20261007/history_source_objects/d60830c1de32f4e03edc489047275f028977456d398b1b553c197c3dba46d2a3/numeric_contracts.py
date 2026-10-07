"""Analytic hinge-product and coefficient derivatives, not training derivatives."""
import pathlib,json
import adaptive_hinge as m
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent

def basis_input_gradient(z,terms,mean,scale,coef):
    out=np.zeros_like(z)
    for b,term in enumerate(terms):
        for k,factor in enumerate(term):
            j,knot,sign,field=factor;value=sign*((sign*(z[:,j]-knot))>0).astype(float)
            for kk,other in enumerate(term):
                if kk!=k:value*=m.factor_values(z,other)
            out[:,j]+=coef[b]*value/scale[b]
    return out

def check_model(model,x):
    z=model.prep.transform(x);a=m.normalized_basis(z,model.terms,model.mean,model.scale);raw=model.center+model.target_scale*(a@model.coef);gradient=basis_input_gradient(z,model.terms,model.mean,model.scale,model.coef)*model.target_scale;gradient[raw<m.FLOOR]=0;eps=1e-5;records=[]
    # Choose a numeric transformed coordinate separated from knots; derivative
    # is of the frozen raw function, not greedy search or LP solution map.
    candidates=[]
    for row in range(len(z)):
        for feature in range(len(model.prep.numeric)):
            knots=[f[1] for t in model.terms for f in t if f[0]==feature]
            if all(abs(z[row,feature]-k)>10*eps for k in knots) and abs(raw[row]-m.FLOOR)>10*eps*(1+abs(gradient[row,feature])):candidates.append((abs(gradient[row,feature]),row,feature))
    _,row,feature=max(candidates);plus=z.copy();minus=z.copy();plus[row,feature]+=eps;minus[row,feature]-=eps
    p=np.maximum(model.center+model.target_scale*(m.normalized_basis(plus,model.terms,model.mean,model.scale)@model.coef),m.FLOOR);n=np.maximum(model.center+model.target_scale*(m.normalized_basis(minus,model.terms,model.mean,model.scale)@model.coef),m.FLOOR);numeric=float((p[row]-n[row])/(2*eps));analytic=float(gradient[row,feature]);error=abs(numeric-analytic);tol=1e-7+1e-6*abs(analytic)
    if error>tol:raise AssertionError('Frozen hinge input FD')
    records.append(dict(kind='served_Time_min_wrt_frozen_normalized_input',analytic=analytic,finite_difference=numeric,error=error,tolerance=tol,row=row,feature=feature,query_target_used=False,greedy_or_LP_gradient_claimed=False))
    row=int(np.argmax(np.abs(raw-m.FLOOR)));j=int(np.argmax(np.abs(a[row])));coef=model.coef.copy();coef[j]+=eps;plus=max(float(model.center+model.target_scale*(a[row]@coef)),m.FLOOR);coef[j]-=2*eps;minus=max(float(model.center+model.target_scale*(a[row]@coef)),m.FLOOR);numeric=(plus-minus)/(2*eps);analytic=float(a[row,j]*model.target_scale) if raw[row]>m.FLOOR else 0.;error=abs(numeric-analytic);tol=1e-7+1e-6*abs(analytic)
    if error>tol:raise AssertionError('Frozen coefficient FD')
    records.append(dict(kind='served_Time_min_wrt_frozen_normalized_coefficient',analytic=analytic,finite_difference=numeric,error=error,tolerance=tol,query_target_used=False))
    return records

def main():
    checks=[]
    for arm in ('additive','interaction'):
        model=m.Model.load(HERE/(arm+'_synthetic.pkl'));checks.extend([dict(arm=arm,**v) for v in check_model(model,np.load(HERE/'synthetic_X.npy'))])
    # Explicit nonzero interaction ensures the product derivative contract is
    # exercised even if a data-specific selected checkpoint is additive.
    z=np.array([[1.2,.8],[2.1,1.7]]);terms=[(),((0,.2,1,0),(1,-.1,1,1))];mean=np.zeros(2);scale=np.ones(2);coef=np.array([.3,.7]);g=basis_input_gradient(z,terms,mean,scale,coef);expected=np.c_[.7*(z[:,1]+.1),.7*(z[:,0]-.2)]
    if not np.allclose(g,expected,atol=1e-14):raise AssertionError('Product rule')
    checks.append(dict(kind='explicit_product_rule',passed=True))
    (HERE/'NUMERIC_REPORT.json').write_text(json.dumps(dict(status='PASS',count=len(checks),synthetic_only=True,checks=checks),indent=2)+'\n','utf-8');print(json.dumps(dict(status='PASS',count=len(checks))))
if __name__=='__main__':main()
