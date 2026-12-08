"""Dense metric-aligned supervision over coherent training-only route prototypes."""
import json,time
import numpy as np
import torch
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from tools.worldnav_metric_decision import Routes

VERSION='arc24-reference-window-utility-v1'

def pack(routes):
    n=len(routes.s);s=np.zeros((n,65),dtype='f4');yaw=np.zeros_like(s)
    for i,(arc,angle) in enumerate(zip(routes.s,routes.yaw)):
        s[i,:len(arc)]=arc;s[i,len(arc):]=arc[-1]
        yaw[i,:len(angle)]=angle;yaw[i,len(angle):]=routes.endyaw[i]
    q=np.linspace(0,1,24)
    ry=np.stack([np.interp(q*routes.L[i],routes.s[i],routes.yaw[i]) for i in range(n)])
    return dict(points=routes.pts.astype('f4'),xy=routes.xy.astype('f4'),length=routes.L.astype('f4'),count=routes.count.astype('f4'),span=routes.span.astype('f4'),positive=routes.turnp.astype('f4'),negative=routes.turnn.astype('f4'),endyaw=routes.endyaw.astype('f4'),arc=s,yaw=yaw,resampled_yaw=ry.astype('f4'),action_arc=routes.action_arc.astype('f4'),action_yaw=routes.action_yaw.astype('f4'))

def tensor_pack(data,device):return {k:torch.tensor(v,device=device) for k,v in data.items()}

@torch.no_grad()
def utility(pred,ref):
    b,k=len(ref['points']),len(pred['points']);n=24
    pp=pred['points'][None].expand(b,-1,-1,-1).reshape(b*k,n,2)
    rr=ref['points'][:,None].expand(-1,k,-1,-1).reshape(b*k,n,2)
    distance=torch.cdist(pp,rr);previous=distance.new_full((b*k,n),torch.inf);previous2=previous
    for diagonal in range(2*n-1):
        ii=torch.arange(max(0,diagonal-n+1),min(n-1,diagonal)+1,device=distance.device);jj=diagonal-ii
        if diagonal==0:values=distance[:,0,0:1]
        else:
            before=(ii-1).clamp_min(0)
            up=previous[:,before];diag=previous2[:,before]
            up=torch.where(ii[None]>0,up,torch.inf);diag=torch.where(ii[None]>0,diag,torch.inf)
            low=torch.minimum(torch.minimum(up,previous[:,ii]),diag)
            values=torch.maximum(low,distance[:,ii,jj])
        current=distance.new_full((b*k,n),torch.inf).index_copy(1,ii,values)
        previous2,previous=previous,current
    frechet=previous[:,-1].reshape(b,k)
    fidelity=(1-frechet/ref['span'][:,None].clamp_min(1e-6)).clamp_min(0)
    fidelity*=torch.minimum(torch.ones_like(fidelity),ref['length'][:,None]/pred['length'][None].clamp_min(1e-9))
    query=torch.linspace(0,1,24,device=distance.device)[None]*ref['length'][:,None]
    indices=(pred['arc'][None,:,None,:]<=query[:,None,:,None]).sum(-1).sub(1).clamp(0,63)
    def gather(value,index):return value[None].expand(b,-1,-1).gather(2,index)
    lo=gather(pred['arc'],indices);hi=gather(pred['arc'],indices+1)
    fraction=(query[:,None]-lo)/(hi-lo).clamp_min(1e-9)
    cy=gather(pred['yaw'],indices)+(gather(pred['yaw'],indices+1)-gather(pred['yaw'],indices))*fraction
    cy=torch.where(query[:,None]>=pred['length'][None,:,None],pred['endyaw'][None,:,None],cy)
    movement=((1-torch.cos(cy-ref['resampled_yaw'][:,None]))/2).mean(-1)
    mismatch=abs(pred['positive'][None]-ref['positive'][:,None])+abs(pred['negative'][None]-ref['negative'][:,None])
    heading=(1-movement).clamp(0,1)/(1+mismatch/(2*np.pi))
    mask=(torch.arange(1,65,device=distance.device)[None]<=ref['count'][:,None]).float()
    error=(pred['xy'][None,:,1:]-ref['xy'][:,None,1:]).square().sum(-1)
    ate=((error*mask[:,None]).sum(-1)/ref['count'][:,None]).sqrt()
    error=(torch.diff(pred['xy'],dim=1)[None]-torch.diff(ref['xy'],dim=1)[:,None]).square().sum(-1)
    rpe=((error*mask[:,None]).sum(-1)/ref['count'][:,None]).sqrt()
    endpoint=(pred['xy'][None,:,-1]-ref['xy'][:,None,-1]).norm(dim=-1)
    success=(endpoint<torch.maximum(ref['length']/ref['count'],ref['count'].new_tensor(1.5))[:,None]).float()
    return fidelity*(1+heading)/2*(.7+.1*success+.1/(1+ate)+.1/(1+rpe))

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    train,_=selected_rows(0);book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True)
    paths=book['prototypes'].numpy();counts=book['counts'].numpy()
    actions=[c.decode(p,int(n)) for p,n in zip(paths,counts)];pred=pack(Routes(actions))
    groups={};physical=[];mapping=[]
    for r in train:
        if r['group'] not in groups:groups[r['group']]=len(physical);physical.append(r)
        mapping.append(groups[r['group']])
    metadata=ROOT/'.cache/navigation_route_utilities.json';destination=ROOT/'.cache/navigation_route_utilities.npy'
    signature=c.digest(json.dumps([VERSION,[r['id'] for r in train],c.digest((ROOT/'.cache/complete_route_dictionary.pt').read_bytes())]).encode());start=0
    if metadata.exists():
        state=json.loads(metadata.read_text());assert state['signature']==signature;start=state['offset']
    if start==len(physical):print('Dense navigation route utilities cached',len(physical)*len(paths),'physical candidate comparisons',flush=True);return
    target=np.lib.format.open_memmap(destination,mode='r+' if start else 'w+',dtype='f4',shape=(len(physical),len(paths)))
    references=pack(Routes([r['actions'] for r in physical]));pred=tensor_pack(pred,device)
    initial=time.monotonic()
    for begin in range(start,len(physical),32):
        end=min(begin+32,len(physical));ref=tensor_pack({k:v[begin:end] for k,v in references.items()},device);value=utility(pred,ref)
        assert torch.isfinite(value).all() and value.min()>=0 and value.max()<=1.0001
        target[begin:end]=value.cpu().numpy()
        if begin%512==0 or end==len(physical):
            target.flush();c.atomic_json(metadata,dict(version=VERSION,signature=signature,offset=end,physical_groups=[r['group'] for r in physical],row_to_physical=mapping,training_ids=[r['id'] for r in train]))
            print('Metric-aligned route utility targets',end,'/',len(physical),'seconds',round(time.monotonic()-initial,1),flush=True)
    print('Dense coherent route supervision complete',flush=True)

if __name__=='__main__':main()
