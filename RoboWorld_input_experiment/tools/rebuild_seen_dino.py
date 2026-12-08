"""Rebuild the recorded DINO grid features for all validation-seen initial images."""
from pathlib import Path
import numpy as np
from spatialforge_v14 import fresh_routes as c
from tools.dino_route_features import load_dino_images

root=Path(__file__).resolve().parents[1]
rows=c.records_from_metadata(root/'.cache/metadata/validation_seen.pt','validation_seen')
result=load_dino_images('val_seen',{r['id'] for r in rows},root,grid=4,cache_path=root/'.cache/v33_all_seen_dino.npz')
assert len(result)==len(rows)==10806
print('Validation-seen DINO complete:',len(result),'episodes',flush=True)
