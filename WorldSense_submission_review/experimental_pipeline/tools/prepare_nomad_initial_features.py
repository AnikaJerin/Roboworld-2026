"""Cache navigation-pretrained initial-image features on recovered public data."""
import io,json,time,zipfile,argparse
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from tools.nomad_initial_encoder import create_encoder,encode_initial,preprocess_images,validate_single_frame_adapter

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--walking',action='store_true');args=parser.parse_args()
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    encoder=create_encoder(device);verification=validate_single_frame_adapter(encoder,device)
    print('Official NoMaD encoder loaded and verified',verification,flush=True)
    destination=ROOT/'.cache/nomad_initial_features.npz';features={};mapping={}
    if destination.exists():
        with np.load(destination) as z:features=dict(zip(z['hashes'].tolist(),z['vectors']));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    pending=[];pending_hashes=[];started=time.monotonic()
    def save():
        temporary=destination.with_suffix('.tmp')
        with temporary.open('wb') as f:np.savez_compressed(f,hashes=np.array(list(features)),vectors=np.stack(list(features.values())),ids=np.array(list(mapping)),row_hashes=np.array(list(mapping.values())))
        temporary.replace(destination)
    def flush():
        if not pending:return
        with torch.inference_mode():v=F.normalize(encode_initial(encoder,preprocess_images(pending).to(device)).float(),dim=-1).cpu().numpy().astype('f2')
        features.update(zip(pending_hashes,v));pending.clear();pending_hashes.clear()
        if len(features)%256==0:save();print('Navigation-pretrained image features',len(features),'seconds',round(time.monotonic()-started,1),flush=True)
    splits=['val_unseen']
    wanted=None
    if args.walking:
        train,public=selected_rows(0);wanted={r['id'] for r in train+public};splits+=['train','val_seen']
    for split in splits:
        for path in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts'/split).glob('*.zip')):
            with zipfile.ZipFile(path) as z:
                for part in json.loads(z.read('_manifest.json'))['parts']:
                    rid=part['parent'].rsplit('/',1)[-1]
                    if part['name']!='0.jpg' or (split!='val_unseen' and rid not in wanted):continue
                    h=part['sha256'];assert rid not in mapping or mapping[rid]==h;mapping[rid]=h
                    if h in features or h in pending_hashes:continue
                    blob=z.read(part['key']);assert c.digest(blob)==h
                    with Image.open(io.BytesIO(blob)) as im:pending.append(im.convert('RGB').copy())
                    pending_hashes.append(h)
                    if len(pending)==32:flush()
        flush()
    assert features;save();c.atomic_json(ROOT/'reports/nomad_initial_adapter_verification.json',verification)
    print('Navigation-specific features cached',len(features),'images;',len(mapping),'episodes',flush=True)

if __name__=='__main__':main()
