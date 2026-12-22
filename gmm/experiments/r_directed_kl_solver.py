"""Fixed-donor KL E objective: exact row updates plus damped negative coupling."""
import time
import numpy as np
from scipy.special import logsumexp


def row_solution(logp,b,s):
    # Stationarity: log(r/p)+b-s/r+t=0, with a scalar t per row.
    # log W(exp(L)) solves exp(y)+y=L; use y to avoid huge exponentials.
    mask=s>0
    logs=np.full_like(s,-np.inf);logs[mask]=np.log(s[mask])
    active=s.sum(1)>0
    output=np.empty_like(s)
    none=~active
    if none.any():
        z=logp[none]-b[none];output[none]=np.exp(z-logsumexp(z,axis=1,keepdims=True))
    if not active.any():return output
    pp,bb,ss,ll,mm=logp[active],b[active],s[active],logs[active],mask[active]
    low=-bb.max(1);high=ss.sum(1)
    def probability(t):
        L=ll+t[:,None]-pp+bb
        y=np.zeros_like(L)
        y[mm]=np.where(L[mm]>1,np.log(np.maximum(L[mm],1.)),L[mm])
        for _ in range(10):
            ex=np.exp(y[mm]);y[mm]-=(ex+y[mm]-L[mm])/(ex+1.)
        logr=pp-bb-t[:,None]
        logr[mm]=ll[mm]-y[mm]
        return np.exp(np.minimum(logr,700.))
    for _ in range(44):
        mid=(low+high)*.5
        rr=probability(mid)
        too_large=rr.sum(1)>1
        low=np.where(too_large,mid,low);high=np.where(too_large,high,mid)
    output[active]=probability((low+high)*.5)
    output/=output.sum(1,keepdims=True)
    return output


def solve(logp,matrix,constant,target,anchor,positive,max_steps=2000,initial=None):
    started=time.perf_counter();n=len(logp)
    # Scale by n/anchor to leave unit coefficient on each categorical KL.
    s=n*positive*target/anchor
    r=np.exp(logp) if initial is None else initial.copy()
    def objective(rr):
        lr=np.log(np.maximum(rr,1e-300))
        # For underflowed entries their contribution to r*log r is zero.
        return float(anchor*np.sum(rr*(lr-logp))/n + .5*np.sum(rr*(matrix@rr))
                     +constant-positive*np.sum(target*lr))
    value=objective(r);before=value;evaluations=1;accepted=0;residual=np.inf
    for iteration in range(min(max_steps,500)):
        candidate=row_solution(logp,n*(matrix@r)/anchor,s)
        residual=float(np.max(abs(candidate-r)))
        if residual<1e-8:break
        step=1.
        for _ in range(40):
            rr=(1.-step)*r+step*candidate
            vv=objective(rr);evaluations+=1
            if vv<=value+1e-13:break
            step*=.5
        else:break
        r,value=rr,vv;accepted=iteration+1
    final_target=row_solution(logp,n*(matrix@r)/anchor,s)
    residual=float(np.max(abs(final_target-r)))
    assert value<=before+1e-9 and np.isfinite(r).all()
    return r,{"objective_before":before,"objective_after":value,"iterations":accepted,
        "evaluations":evaluations,"residual":residual,"converged":residual<1e-8,
        "message":"exact row Lambert-W updates, negative gradient fixed point",
        "argmax_changes":int((r.argmax(1)!=logp.argmax(1)).sum()),
        "mean_l1_change":float(np.mean(abs(r-np.exp(logp)).sum(1))),
        "seconds":time.perf_counter()-started}


if __name__=="__main__":
    import sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
    from experiments import run_r_e_step_controls as ex
    path=ex.folder(6,0,"loose")
    with np.load(path/"input.npz") as f:t={k:f[k] for k in f.files}
    cfg=ex.VARIANTS["directed_kl_0.9"]
    matrix,linear,constant,target,selected,meta=ex.components(t["logp"],ex.pair_arrays(t,"pos"),ex.pair_arrays(t,"neg"),t["agreement"],cfg)
    r,d=solve(t["logp"],matrix,constant,target,1.,1.)
    old=np.load(path/"directed_kl_0.9.npz")["r"]
    print({"new_solver":d,"max_probability_difference_vs_LBFGS2000":float(np.max(abs(r-old))),
           "argmax_difference":int((r.argmax(1)!=old.argmax(1)).sum())},flush=True)
