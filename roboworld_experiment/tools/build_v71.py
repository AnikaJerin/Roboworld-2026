import json,pathlib,hashlib
root=pathlib.Path(__file__).resolve().parents[1]
n=json.loads((root/'notebooks/SpatialForge_v7_Fresh_T4.ipynb').read_text())
n['cells'][0]['source']=['# SpatialForge v7.1 — unseen-split archive repair\n\nThis is the same v7 model and checkpoint configuration, with a corrected archive reader. The released unseen split uses `0000.jpg`; the old reader accepted only `0.jpg`. Both are now canonicalized, and full split coverage is checked before completion is recorded. Existing incomplete/incorrectly complete unseen caches are re-scanned without deleting metadata.\n\nUse the same `SpatialForge_v7_fresh` Drive folder. Training weights, feature shards, seen-validation predictions and metric batches remain reusable. No retraining is required solely for this repair. The unseen archive must be streamed again to collect its missing first images.\n\n']+n['cells'][0]['source']
n['metadata']['colab']['name']='SpatialForge_v7_1_Unseen_Repair.ipynb'
for i,c in enumerate(n['cells']):c['id']=hashlib.sha256(f'v71-{i}'.encode()).hexdigest()[:12]
p=root/'notebooks/SpatialForge_v7_1_Unseen_Repair.ipynb';p.write_text(json.dumps(n,indent=1));print(p)
