"""Direct simplex mirror descent for the unchanged responsibility objective.

CPU sparse quadratic algebra avoids repeated GPU logit-autograd synchronizations.
This module never sees a model, examples, or class labels.
"""
import time
import numpy as np
from scipy import sparse
from scipy.special import logsumexp
import torch


def solve_r(logp, positive, negative, steps=2000, strength=1., tolerance=1e-5):
    start=time.perf_counter()
    assert not logp.requires_grad
    p0=logp.detach().cpu().numpy().astype(np.float64,copy=True)
    n=len(p0)
    def matrix(pair):
        a,b,w=[x.detach().cpu().numpy() for x in pair]
        w=w/w.sum() if len(w) else w
        return sparse.csr_matrix((np.concatenate([w,w]),
            (np.concatenate([a,b]),np.concatenate([b,a]))),shape=(n,n))
    adjacency=matrix(positive)
    laplacian=sparse.diags(np.asarray(adjacency.sum(1)).ravel())-adjacency
    neg=matrix(negative)
    quadratic=(2*laplacian+neg).tocsr()
    connected=np.asarray(abs(quadratic).sum(1)).ravel()>0
    def probability(logr):return np.exp(logr)
    def objective(logr,r,br):
        return float(np.sum(r*(logr-p0))/n + .5*strength*np.sum(r*br))
    logr=p0.copy();r=probability(logr);br=quadratic@r
    original=r.copy();before=objective(logr,r,br);value=before
    eta=1.;evaluations=1;iterations=0;residual=0.
    if strength:
        for iteration in range(steps):
            proposal=p0-n*strength*br
            fixed=np.exp(proposal-logsumexp(proposal,axis=1,keepdims=True))
            residual=float(np.max(np.abs(fixed-r)))
            if residual<tolerance:break
            for _ in range(40):
                trial=(logr+eta*proposal)/(1.+eta)
                trial-=logsumexp(trial,axis=1,keepdims=True)
                trial[~connected]=p0[~connected]
                rr=np.exp(trial);bb=quadratic@rr
                vv=objective(trial,rr,bb);evaluations+=1
                if vv<=value+1e-14:break
                eta*=.5
            else:break
            logr,r,br,value=trial,rr,bb,vv
            iterations=iteration+1
            eta=min(eta*1.1,1.)
    proposal=p0-n*strength*br
    residual=float(np.max(np.abs(np.exp(proposal-logsumexp(proposal,axis=1,keepdims=True))-r)))
    assert value<=before+1e-10
    anchor=float(np.sum(r*(logr-p0))/n)
    pos=float(np.sum(r*(laplacian@r)))
    negative_loss=float(.5*np.sum(r*(neg@r)))
    out=torch.as_tensor(r,device=logp.device,dtype=logp.dtype).detach()
    original_torch=logp.exp()
    if not strength:
        out=original_torch.detach()
    else:
        untouched=torch.as_tensor(~connected,device=logp.device)
        out[untouched]=original_torch[untouched]
    return out,{"objective_before":before,"objective_after":value,"anchor_kl":anchor,
        "positive_loss":pos,"negative_loss":negative_loss,"accepted":True,
        "iterations":iterations,"evaluations":evaluations,"max_fixed_point_residual":residual,
        "mean_l1_change":float(np.mean(np.abs(r-original).sum(1))),
        "max_l1_change":float(np.max(np.abs(r-original).sum(1))),
        "argmax_changes":int(np.sum(r.argmax(1)!=original.argmax(1))),
        "isolated_exact":int((~connected).sum()),"seconds":time.perf_counter()-start}


if __name__=="__main__":
    import json
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    rows=[]
    for epoch in [1,50,100]:
        path=root/f"results/r_constrained_em/loose/seed6/e_trace{epoch}.npz"
        if not path.exists():continue
        t=np.load(path)
        pairs=[tuple(torch.as_tensor(t[f"{name}_{k}"]) for k in ["src","dst","weight"]) for name in ["pos","neg"]]
        r,stats=solve_r(torch.as_tensor(t["logp"]),*pairs)
        rows.append({"epoch":epoch,"solver":stats,
            "max_diff_from_LBFGS":float(np.max(np.abs(r.numpy()-t["r"]))),
            "argmax_diff_from_LBFGS":int(np.sum(r.numpy().argmax(1)!=t["r"].argmax(1)))})
    print(json.dumps(rows,indent=2),flush=True)
