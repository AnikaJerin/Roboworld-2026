"""Frozen DINOv2 patch features for the visual-head benchmark."""
import io
import json
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image

def load_dino_images(split, wanted, root, grid=2, test_archive=None, cache_path=None):
    assert grid in (2,4,8)
    if cache_path is not None:
        import hashlib
        from os import replace
        cache_path=Path(cache_path)
        cache_key=hashlib.sha256(json.dumps([split,grid,sorted(wanted)]).encode()).hexdigest()
        if cache_path.is_file():
            with np.load(cache_path,allow_pickle=False) as saved:
                assert saved['key'].item()==cache_key
                vectors=saved['vectors']
                return {rid:(h,vectors[i]) for rid,h,i in zip(saved['ids'],saved['hashes'],saved['indices'])}
    import torch
    from transformers import Dinov2Config, Dinov2Model
    from safetensors.torch import load_file
    if not hasattr(load_dino_images, 'model'):
        device='mps' if torch.backends.mps.is_available() else 'cpu'
        model=Dinov2Model(Dinov2Config.from_json_file(str(root/'spatialforge_v15/assets/dino_config.json')))
        missing,unexpected=model.load_state_dict(load_file(str(root/'spatialforge_v15/assets/dino.safetensors')),strict=False)
        assert not [k for k in missing if not k.startswith('pooler')], (missing,unexpected)
        load_dino_images.model=model.eval().to(device)
        load_dino_images.device=device
    model=load_dino_images.model
    device=load_dino_images.device
    features={}; hashes={}; pending={}
    def flush():
        if not pending:return
        images=np.stack(list(pending.values())).astype('f4')/255
        images=(images-np.array([.485,.456,.406],dtype='f4'))/np.array([.229,.224,.225],dtype='f4')
        with torch.inference_mode():
            tokens=model(pixel_values=torch.from_numpy(images).permute(0,3,1,2).to(device)).last_hidden_state[:,1:]
            patches=tokens.reshape(len(images),8,8,-1)
            spatial=patches.reshape(len(images),grid,8//grid,grid,8//grid,-1).mean((2,4)).flatten(1)
            values=torch.nn.functional.normalize(spatial,dim=-1).cpu().numpy()
        features.update(zip(pending,values))
        pending.clear()
    if test_archive is not None:
        import hashlib
        with zipfile.ZipFile(test_archive) as archive:
            for name in archive.namelist():
                path=Path(name)
                rid=path.parent.name
                if path.name!='0.jpg' or rid not in wanted:
                    continue
                assert rid not in hashes
                blob=archive.read(name)
                h=hashlib.sha256(blob).hexdigest()
                hashes[rid]=h
                if h in features or h in pending:
                    continue
                with Image.open(io.BytesIO(blob)) as im:
                    pending[h]=np.asarray(im.convert('RGB').resize((112,112)))
                if len(pending)==32:
                    flush()
    else:
        for file in sorted((root/'SpatialForge_v11_fresh/raw_parts'/split).glob('initial*.zip')):
            with zipfile.ZipFile(file) as archive:
                for entry in json.loads(archive.read('_manifest.json'))['parts']:
                    rid=entry['parent'].rsplit('/',1)[-1]
                    if entry['name']!='0.jpg' or rid not in wanted:continue
                    h=entry['sha256'];hashes[rid]=h
                    if h in features or h in pending:continue
                    with Image.open(io.BytesIO(archive.read(entry['key']))) as im:
                        pending[h]=np.asarray(im.convert('RGB').resize((112,112)))
                    if len(pending)==32:flush()
    flush()
    if cache_path is not None:
        slots={h:i for i,h in enumerate(features)}
        staging=cache_path.with_suffix('.tmp')
        with staging.open('wb') as out:
            np.savez(out,key=cache_key,ids=np.asarray(list(hashes)),hashes=np.asarray(list(hashes.values())),
                     indices=np.asarray([slots[h] for h in hashes.values()]),vectors=np.stack(list(features.values())))
        replace(staging,cache_path)
    return {rid:(h,features[h]) for rid,h in hashes.items()}
