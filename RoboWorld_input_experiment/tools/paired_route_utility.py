"""Vectorized paired route utility for risk-aware selection; final scores use official metrics."""
import numpy as np
import torch

@torch.no_grad()
def paired_utility(p,r):
    n=24;distance=torch.cdist(p['points'],r['points']);m=len(distance);previous=distance.new_full((m,n),torch.inf);previous2=previous
    for diagonal in range(2*n-1):
        ii=torch.arange(max(0,diagonal-n+1),min(n-1,diagonal)+1,device=distance.device);jj=diagonal-ii
        if diagonal==0:values=distance[:,0,0:1]
        else:
            before=(ii-1).clamp_min(0);up=torch.where(ii[None]>0,previous[:,before],torch.inf);diag=torch.where(ii[None]>0,previous2[:,before],torch.inf)
            values=torch.maximum(torch.minimum(torch.minimum(up,previous[:,ii]),diag),distance[:,ii,jj])
        current=distance.new_full((m,n),torch.inf).index_copy(1,ii,values);previous2,previous=previous,current
    fidelity=(1-previous[:,-1]/r['span'].clamp_min(1e-6)).clamp_min(0)*torch.minimum(torch.ones_like(r['length']),r['length']/p['length'].clamp_min(1e-9))
    query=torch.linspace(0,1,24,device=distance.device)[None]*r['length'][:,None];indices=(p['arc'][:,None,:]<=query[:,:,None]).sum(-1).sub(1).clamp(0,63)
    lo=p['arc'].gather(1,indices);hi=p['arc'].gather(1,indices+1);fraction=(query-lo)/(hi-lo).clamp_min(1e-9)
    angle=p['yaw'].gather(1,indices)+(p['yaw'].gather(1,indices+1)-p['yaw'].gather(1,indices))*fraction
    angle=torch.where(query>=p['length'][:,None],p['endyaw'][:,None],angle)
    movement=((1-torch.cos(angle-r['resampled_yaw']))/2).mean(-1);mismatch=abs(p['positive']-r['positive'])+abs(p['negative']-r['negative']);heading=(1-movement).clamp(0,1)/(1+mismatch/(2*np.pi))
    mask=(torch.arange(1,65,device=distance.device)[None]<=r['count'][:,None]).float();error=(p['xy'][:,1:]-r['xy'][:,1:]).square().sum(-1);ate=((error*mask).sum(-1)/r['count']).sqrt()
    error=(torch.diff(p['xy'],dim=1)-torch.diff(r['xy'],dim=1)).square().sum(-1);rpe=((error*mask).sum(-1)/r['count']).sqrt();endpoint=(p['xy'][:,-1]-r['xy'][:,-1]).norm(dim=-1);success=(endpoint<torch.maximum(r['length']/r['count'],r['count'].new_tensor(1.5))).float()
    return fidelity*(1+heading)/2*(.7+.1*success+.1/(1+ate)+.1/(1+rpe))

def choose_routes(samples,baselines,device,betas=(0.,.25,.5,.75,1.),allow_baseline=True):
    from tools.worldnav_metric_decision import Routes
    from tools.prepare_navigation_route_utilities import pack
    count=len(samples[0]);all_routes=[a for group,base in zip(samples,baselines) for a in [base,*group]];stride=count+1
    data={k:torch.tensor(v,device=device) for k,v in pack(Routes(all_routes)).items()};pairs=[]
    for i in range(len(samples)):
        for p in range(stride):
            for r in range(stride):pairs.append((i*stride+p,i*stride+r))
    values=[]
    for begin in range(0,len(pairs),4096):
        idx=torch.tensor(pairs[begin:begin+4096],device=device);values.append(paired_utility({k:v[idx[:,0]] for k,v in data.items()},{k:v[idx[:,1]] for k,v in data.items()}).cpu().numpy())
    matrix=np.concatenate(values).reshape(len(samples),stride,stride);selection=[]
    posterior=matrix[:,:,1:].mean(-1)
    # Generated candidates must not get an artificial reward for matching themselves.
    if count>1:
        own=np.diagonal(matrix[:,1:,1:],axis1=1,axis2=2)
        posterior[:,1:]=(matrix[:,1:,1:].sum(-1)-own)/(count-1)
    for beta in betas:
        utility=beta*matrix[:,:,0]+(1-beta)*posterior
        if not allow_baseline:utility[:,0]=-np.inf
        selection.append(utility.argmax(1))
    return [[all_routes[i*stride+int(k)] for i,k in enumerate(choice)] for choice in selection],matrix
