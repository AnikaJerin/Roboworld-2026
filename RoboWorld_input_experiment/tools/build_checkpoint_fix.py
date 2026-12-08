import json,pathlib,hashlib
root=pathlib.Path(__file__).resolve().parents[1]
n=json.loads((root/'notebooks/SpatialForge_v6_1_LowRAM_Recovery.ipynb').read_text())
helper=(root/'tools/checkpoint_recovery_cell.txt').read_text()
for c in n['cells']:
 s=''.join(c['source'])
 if c['cell_type']=='markdown' and s.startswith('# SpatialForge v6.1'):
  s=s.replace('# SpatialForge v6.1 — low-RAM recovery','# SpatialForge v6.2 — low-RAM and checkpoint recovery')
  s+='\n\n**Checkpoint repair:** EOFError means `last.pt` could not be read completely. This version tries compatible `last.prev.pt`, `best.pt`, and `best.prev.pt`; it reports the saved epoch recovered. No valid checkpoint means a clear stop, not a silent restart. Future saves serialize and validate locally, verify the copied bytes on Drive, and retain a previous readable file before promotion. The feature/data/run fingerprints remain unchanged.\n'
 if c['cell_type']=='code' and s.startswith('TRAIN_HEAD=True'):
  start=s.index('def atomic_save(value,path):');end=s.index('model=SpatialForgeV3',start)
  s=s[:start]+helper+'\n'+s[end:]
  s=s.replace("if TRAIN_HEAD and (RUN/'last.pt').exists():\n    ck=torch.load(RUN/'last.pt',map_location='cpu',weights_only=True)","ck=recover_checkpoint() if TRAIN_HEAD else None\nif ck is not None:")
  s=s.replace("V3_AVAILABLE=TRAIN_HEAD and (RUN/'best.pt').exists()\nif V3_AVAILABLE:\n    model.load_state_dict(torch.load(RUN/'best.pt',map_location='cpu',weights_only=True)['state_dict']);model.eval()", "best_checkpoint=recover_checkpoint(prefer_best=True) if TRAIN_HEAD else None\nV3_AVAILABLE=best_checkpoint is not None\nif V3_AVAILABLE:\n    model.load_state_dict(best_checkpoint['state_dict']);model.eval()\n    del best_checkpoint")
 c['source']=s.splitlines(True)
 if c['cell_type']=='code':c.update(execution_count=None,outputs=[])
n['metadata']['colab']['name']='SpatialForge_v6_2_Checkpoint_Recovery.ipynb'
for i,c in enumerate(n['cells']):c['id']=hashlib.sha256(f'v62-{i}'.encode()).hexdigest()[:12]
p=root/'notebooks/SpatialForge_v6_2_Checkpoint_Recovery.ipynb';p.write_text(json.dumps(n,indent=1));print(p)
