"""Cache frozen DINO blocks so the final visual transformer can learn navigation."""
import io,json,time,zipfile
import numpy as np
import torch
from PIL import Image
from transformers import Dinov2Config,Dinov2Model
from safetensors.torch import load_file
from tools.prepare_mobileclip_navigation import ROOT,c

def load_vision():
    model=Dinov2Model(Dinov2Config.from_json_file(str(ROOT/'spatialforge_v15/assets/dino_config.json')))
    result=model.load_state_dict(load_file(str(ROOT/'spatialforge_v15/assets/dino.safetensors')),strict=False)
    assert not [k for k in result.missing_keys if not k.startswith('pooler')]
    return model.eval()

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    with np.load(ROOT/'.cache/anchored_grounding_inputs.npz') as z:hashes=z['hashes'];ids=z['ids'].tolist()
    folder=ROOT/'.cache/visual_navigation';folder.mkdir(parents=True,exist_ok=True)
    index_path=folder/'index.json';index=json.loads(index_path.read_text()) if index_path.exists() else {}
    wanted=set(hashes.tolist());pending=[];pending_hashes=[];total=0;start=time.monotonic()
    model=load_vision().requires_grad_(False).to(device)
    def flush():
        nonlocal total
        if not pending:return
        pixels=np.stack(pending).astype('f4')/255
        pixels=(pixels-np.array([.485,.456,.406],dtype='f4'))/np.array([.229,.224,.225],dtype='f4')
        with torch.inference_mode():
            output=model(torch.from_numpy(pixels).permute(0,3,1,2).to(device),output_hidden_states=True)
            hidden=output.hidden_states[-2]
            replay=model.encoder.layer[-1](hidden)
            if isinstance(replay,tuple):replay=replay[0]
            replay=model.layernorm(replay)
            assert torch.allclose(replay,output.last_hidden_state,atol=1e-5,rtol=1e-4),'Final visual block replay differs from the pretrained model'
            values=hidden.cpu().numpy().astype('f2')
        part=folder/f'{len(index):06d}.npz';temporary=part.with_suffix('.tmp')
        with temporary.open('wb') as f:np.savez_compressed(f,hashes=np.array(pending_hashes),tokens=values)
        temporary.replace(part)
        for i,h in enumerate(pending_hashes):index[h]=[str(part),i]
        c.atomic_json(index_path,index);total+=len(pending);pending.clear();pending_hashes.clear()
        if total%512==0:print('Frozen visual blocks',len(index),'/',len(wanted),'seconds',round(time.monotonic()-start,1),flush=True)
    for split in ['train','val_seen']:
        for path in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts'/split).glob('*.zip')):
            with zipfile.ZipFile(path) as archive:
                for part in json.loads(archive.read('_manifest.json'))['parts']:
                    h=part['sha256']
                    if part['name']!='0.jpg' or h not in wanted or h in index or h in pending_hashes:continue
                    blob=archive.read(part['key']);assert c.digest(blob)==h
                    with Image.open(io.BytesIO(blob)) as im:pending.append(np.asarray(im.convert('RGB').resize((112,112))))
                    pending_hashes.append(h)
                    if len(pending)==64:flush()
        flush()
    assert index.keys()>=wanted,'Missing required initial images for joint visual adaptation'
    print('Frozen visual blocks ready',len(index),flush=True)
    destination=folder/'affinity.npy';state_file=destination.with_suffix('.json');signature=c.digest(json.dumps(ids).encode())
    start_offset=0
    if state_file.exists():
        state=json.loads(state_file.read_text());assert state['signature']==signature;start_offset=state['offset']
    if start_offset==len(ids):return
    output=np.lib.format.open_memmap(destination,mode='r+' if start_offset else 'w+',dtype='f2',shape=(len(ids),16,16))
    dense=json.loads((ROOT/'.cache/mobileclip2/dense_active.json').read_text())['index'];pictures={}
    for path in sorted({v[0] for v in dense.values()}):
        with np.load(path) as z:pictures.update(zip(z['hashes'].tolist(),z['vectors']))
    info=json.loads((ROOT/'.cache/mobileclip2/token_active.json').read_text());assert info['ids']==ids
    cursor=0
    with torch.inference_mode():
        for path in sorted(__import__('pathlib').Path(info['folder']).glob('*.npy')):
            tokens=np.load(path);end=cursor+len(tokens)
            if end<=start_offset:cursor=end;continue
            word=torch.tensor(tokens,dtype=torch.float32,device=device);image=torch.tensor(np.stack([pictures[str(h)] for h in hashes[cursor:end]]),dtype=torch.float32,device=device)
            output[cursor:end]=(word@image.transpose(1,2)*20).softmax(-1).cpu().numpy().astype('f2');output.flush();c.atomic_json(state_file,dict(signature=signature,offset=end));cursor=end
    assert cursor==len(ids);print('Paired spatial affinity complete',flush=True)

if __name__=='__main__':main()
