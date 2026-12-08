"""Differentiable official heading/turn fidelity, including turn locations.

Movement integration is analytic. Turn integration uses the official 16-point
Gauss rule, on the union of the two angular break-point sequences. Piece lookup
and sorting are piecewise differentiable; no prediction/reference labels are
used to select a test prediction.
"""
import math
import torch
from vendor.worldnav_metrics import GAUSS_X,GAUSS_W
from tools.paired_route_utility import paired_utility

def gather(value,index):
    if value.ndim==2:return value.gather(1,index)
    return value.gather(1,index[...,None].expand(-1,-1,value.shape[-1]))

def pieces(axis,yaw,query):
    index=(axis[:,None,:]<=query[:,:,None]).sum(-1).sub(1).clamp(0,axis.shape[1]-2)
    lo=gather(axis,index);hi=gather(axis,index+1);first=gather(yaw,index);last=gather(yaw,index+1)
    return index,lo,hi,first,last

def sinc(value):
    small=value.abs()<1e-3;safe=torch.where(small,torch.ones_like(value),value)
    return torch.where(small,1-value.square()/6+value.pow(4)/120,value.sin()/safe)

def fidelity(pred,ref):
    py=pred.get('action_yaw',pred['yaw']);ry=ref.get('action_yaw',ref['yaw']);parc=pred.get('action_arc',pred['arc']);rarc=ref.get('action_arc',ref['arc']);rd=torch.diff(ry,dim=1);rd=torch.atan2(rd.sin(),rd.cos());rd=torch.where((rd.abs()-math.pi).abs()<=1e-7,rd.new_full((),math.pi),rd);ry=torch.cat([ry[:,:1],ry[:,:1]+rd.cumsum(1)],1)
    cuts=torch.cat([parc,rarc],1).sort(1).values;a=cuts[:,:-1];b=cuts[:,1:];width=b-a;mid=(a+b)/2
    def edge_yaw(route,yaw,arc):
        index,lo,hi,y0,y1=pieces(arc,yaw,mid);den=(hi-lo).clamp_min(1e-12)
        first=y0+(y1-y0)*((a-lo)/den).clamp(0,1);last=y0+(y1-y0)*((b-lo)/den).clamp(0,1);outside=mid>=route['length'][:,None]
        return torch.where(outside,yaw[:,-1:],first),torch.where(outside,yaw[:,-1:],last)
    p0,p1=edge_yaw(pred,py,parc);r0,r1=edge_yaw(ref,ry,rarc);gap0=p0-r0;gap1=p1-r1
    movement=(width*(1-((gap0+gap1)/2).cos()*sinc((gap1-gap0)/2))/2).sum(1)/ref['length'].clamp_min(1e-12)
    movement=torch.where(ref['length']<=1e-12,(1-(py[:,-1]-ry[:,-1]).cos())/2,movement)
    pd=torch.diff(py,dim=1);rd=torch.diff(ry,dim=1);pa=torch.cat([pd.new_zeros(len(pd),1),pd.abs().cumsum(1)],1);ra=torch.cat([rd.new_zeros(len(rd),1),rd.abs().cumsum(1)],1)
    cuts=torch.cat([pa,ra],1).sort(1).values;a=cuts[:,:-1];b=cuts[:,1:];width=b-a;mid=(a+b)/2
    pi,pl,ph,py0,py1=pieces(pa,py,mid);ri,rl,rh,ry0,ry1=pieces(ra,ry,mid)
    valid=(mid<pa[:,-1:])&(mid<ra[:,-1:])&((py1-py0).sign()==(ry1-ry0).sign())
    nodes=py.new_tensor(GAUSS_X);weights=py.new_tensor(GAUSS_W);query=mid[:,:,None]+width[:,:,None]/2*nodes[None,None]
    pf=((query-pl[:,:,None])/(ph-pl).clamp_min(1e-12)[:,:,None]).clamp(0,1);rf=((query-rl[:,:,None])/(rh-rl).clamp_min(1e-12)[:,:,None]).clamp(0,1)
    pxy0=gather(pred['xy'],pi);pxyd=gather(pred['xy'],pi+1)-pxy0;rxy0=gather(ref['xy'],ri);rxyd=gather(ref['xy'],ri+1)-rxy0
    pxy=pxy0[:,:,None]+pf[:,:,:,None]*pxyd[:,:,None];rxy=rxy0[:,:,None]+rf[:,:,:,None]*rxyd[:,:,None];difference=(pxy-rxy).square().sum(-1)
    pangle=py0[:,:,None]+pf*(py1-py0)[:,:,None];rangle=ry0[:,:,None]+rf*(ry1-ry0)[:,:,None];span=ref['xy'].norm(dim=-1).amax(1);span=torch.where(span>1e-12,span,torch.ones_like(span))
    cost=1-torch.exp(-difference/span[:,None,None].square())*(1+(pangle-rangle).cos())/2;cost=(cost*weights[None,None]).sum(2)/2
    turn_cost=(width*torch.where(valid,cost,torch.ones_like(cost))).sum(1)/(2*math.pi)
    return (1-movement).clamp_min(0)/(1+turn_cost)

def approximate_heading(p,r):
    query=torch.linspace(0,1,24,device=p['points'].device)[None]*r['length'][:,None];index=(p['arc'][:,None,:]<=query[:,:,None]).sum(-1).sub(1).clamp(0,63);lo=gather(p['arc'],index);hi=gather(p['arc'],index+1);fraction=(query-lo)/(hi-lo).clamp_min(1e-9);angle=gather(p['yaw'],index)+(gather(p['yaw'],index+1)-gather(p['yaw'],index))*fraction;angle=torch.where(query>=p['length'][:,None],p['endyaw'][:,None],angle);movement=((1-torch.cos(angle-r['resampled_yaw']))/2).mean(-1);mismatch=abs(p['positive']-r['positive'])+abs(p['negative']-r['negative']);return (1-movement).clamp(0,1)/(1+mismatch/(2*math.pi))

def utility(pred,ref):
    old=paired_utility.__wrapped__(pred,ref)
    return old*(1+fidelity(pred,ref))/(1+approximate_heading(pred,ref))
