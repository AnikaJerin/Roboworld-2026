"""Prepare the camera-normalized DINO features used by source routing."""
import hashlib, io, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from tools.navigation_image_inputs import initial_camera_view
from tools.prepare_visual_navigation_adaptation import load_vision

ROOT = Path(__file__).resolve().parents[1]
archive = Path('/Users/anika/Downloads/worldnav_test.zip')
destination = ROOT / '.cache/test_routing_dino.npz'
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
torch.set_num_threads(3)
photos = {}
with zipfile.ZipFile(archive) as z:
    for name in z.namelist():
        p = Path(name)
        if p.name == '0.jpg':
            photos[p.parent.name] = z.read(name)
ids = sorted(photos)
assert len(ids) == 15303
hashes = [hashlib.sha256(photos[rid]).hexdigest() for rid in ids]
unique = {}
for rid, h in zip(ids, hashes):
    unique.setdefault(h, photos[rid])
keys = list(unique)
model = load_vision().eval().requires_grad_(False).to(device)
features = []
with torch.inference_mode():
    for start in range(0, len(keys), 64):
        images = []
        for h in keys[start:start + 64]:
            with Image.open(io.BytesIO(unique[h])) as im:
                images.append(initial_camera_view(im)[0].copy())
        x = np.stack([np.asarray(im.resize((112, 112))) for im in images]).astype('f4') / 255
        x = (x - np.array([.485, .456, .406], dtype='f4')) / np.array([.229, .224, .225], dtype='f4')
        raw = model(torch.tensor(x, device=device).permute(0, 3, 1, 2)).last_hidden_state[:, 1:].reshape(-1, 8, 8, 384)
        grid = raw.reshape(-1, 4, 2, 4, 2, 384).mean((2, 4)).flatten(1)
        features.append(torch.nn.functional.normalize(grid, dim=-1).cpu().numpy().astype('f2'))
        if start % 512 == 0:
            print('Test routing images', start, '/', len(keys), flush=True)
lookup = {h: i for i, h in enumerate(keys)}
np.savez_compressed(destination, ids=np.asarray(ids), hashes=np.asarray(hashes), indices=np.asarray([lookup[h] for h in hashes]), unique_hashes=np.asarray(keys), dino=np.concatenate(features))
print('Saved', destination, flush=True)
