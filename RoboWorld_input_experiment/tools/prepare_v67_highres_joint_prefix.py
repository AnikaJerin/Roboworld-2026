"""Resumable DINOv2-Base early-block features of the actual initial camera view."""
import io,json,time,zipfile
import numpy as np
import torch
from PIL import Image
from transformers import Dinov2Model
from tools.prepare_mobileclip_navigation import ROOT,c
from tools.navigation_image_inputs import initial_camera_view

FOLDER=ROOT/'.cache/v67_highres_joint'

def load_base():
    revision=json.loads((ROOT/'reports/v53_dino_base_provenance.json').read_text())['revision']
    return Dinov2Model.from_pretrained('facebook/dinov2-base',revision=revision,token=False,local_files_only=True,use_safetensors=True,cache_dir=str(ROOT/'.cache/model_weights/dinov2-base')).eval()

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');FOLDER.mkdir(exist_ok=True);index=json.loads((ROOT/'.cache/visual_navigation/index.json').read_text());hashes=sorted(index);positions={h:i for i,h in enumerate(hashes)};signature=c.digest(json.dumps(['dinov2-base-last4-prefix',hashes,[224,140],8]).encode());state_file=FOLDER/'prefix.json';target=FOLDER/'prefix.npy'
    complete=set()
    if state_file.exists():
        state=json.loads(state_file.read_text());assert state['signature']==signature;complete=set(state['complete'])
    if len(complete)==len(hashes):print('All high-resolution early-block features cached',len(hashes),flush=True);return
    out=np.lib.format.open_memmap(target,mode='r+' if target.exists() else 'w+',dtype='f2',shape=(len(hashes),161,768));model=load_base().requires_grad_(False).to(device);pending={};start=time.monotonic();replay_checked=False
    def flush():
        nonlocal replay_checked
        if not pending:return
        slots=list(pending);pixels=np.stack(list(pending.values())).astype('f4')/255;pixels=(pixels-np.array([.485,.456,.406],dtype='f4'))/np.array([.229,.224,.225],dtype='f4');pixels=torch.tensor(pixels,device=device).permute(0,3,1,2)
        with torch.inference_mode():
            h=model.embeddings(pixels)
            for layer in model.encoder.layer[:8]:
                h=layer(h);h=h[0] if isinstance(h,tuple) else h
            assert h.shape[1:]==(161,768)
            if not replay_checked:
                decoded=h
                for layer in model.encoder.layer[8:]:
                    decoded=layer(decoded);decoded=decoded[0] if isinstance(decoded,tuple) else decoded
                decoded=model.layernorm(decoded);expected=model(pixel_values=pixels).last_hidden_state;error=float((decoded-expected).abs().max());assert error<1e-4,error;c.atomic_json(FOLDER/'prefix_replay_qa.json',dict(max_error=error,input_size=[224,140],frozen_blocks=8,trainable_blocks=4,passed=True));replay_checked=True
        out[slots]=h.cpu().numpy().astype('f2');complete.update(slots);pending.clear()
        if len(complete)%256==0 or len(complete)==len(hashes):
            out.flush();c.atomic_json(state_file,dict(signature=signature,complete=sorted(complete),hashes=hashes,shape=list(out.shape),early_blocks=8,input_size=[224,140]));print('High-resolution joint prefixes',len(complete),'/',len(hashes),'seconds',round(time.monotonic()-start),flush=True)
    for split in ['train','val_seen']:
        for path in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts'/split).glob('*.zip')):
            with zipfile.ZipFile(path) as z:
                for entry in json.loads(z.read('_manifest.json'))['parts']:
                    h=entry['sha256']
                    if entry['name']!='0.jpg' or h not in positions:continue
                    slot=positions[h]
                    if slot in complete or slot in pending:continue
                    blob=z.read(entry['key']);assert c.digest(blob)==h
                    with Image.open(io.BytesIO(blob)) as im:pending[slot]=np.asarray(initial_camera_view(im)[0].resize((224,140)))
                    if len(pending)==16:flush()
        flush()
    assert len(complete)==len(hashes),(len(complete),len(hashes));out.flush();c.atomic_json(state_file,dict(signature=signature,complete=sorted(complete),hashes=hashes,shape=list(out.shape),early_blocks=8,input_size=[224,140]));print('High-resolution initial visual prefixes complete',len(hashes),flush=True)

if __name__=='__main__':main()
