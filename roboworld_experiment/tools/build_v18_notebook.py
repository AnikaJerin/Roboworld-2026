"""Package the latent dynamics / action-token pilot for a clean Colab and Drive."""
import hashlib,json,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def main():
    features=ROOT/'spatialforge_v18/navigation_features.npz'
    if not features.exists():
        with np.load('/tmp/spatialforge-dino-grid4-train.npz') as cache:
            chosen={}
            for rid,index,h in zip(cache['ids'],cache['indices'],cache['hashes']):
                group=rid.rsplit('_',1)[0]
                if group in chosen:assert chosen[group][1]==h
                chosen[group]=(int(index),str(h))
            groups=sorted(chosen);indices=[chosen[g][0] for g in groups]
            np.savez_compressed(features,groups=np.array(groups),hashes=np.array([chosen[g][1] for g in groups]),vectors=cache['vectors'][indices].reshape(-1,16,384).astype('f2'))
    files=list((ROOT/'spatialforge_v16/assets').glob('*'))
    files += [ROOT/p for p in ['spatialforge_v18/model.py','spatialforge_v18/data.py','spatialforge_v18/run.py','spatialforge_v16/model.py','spatialforge_v16/run.py','spatialforge_v15/head.py','spatialforge_v15/run.py','spatialforge_v14/fresh_routes.py','spatialforge_v11/storage.py','vendor/worldnav_metrics.py']]
    manifest={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest['navigation_features.npz']=hashlib.sha256(features.read_bytes()).hexdigest()
    archive=ROOT/'SpatialForge_v18_LatentAR_FreshDrive_Bootstrap.zip'
    with zipfile.ZipFile(archive.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(ROOT).as_posix())
        z.write(features,'navigation_features.npz');z.writestr('manifest.json',json.dumps(manifest,indent=2))
    archive.with_suffix('.tmp').replace(archive);digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    def md(s):return dict(cell_type='markdown',metadata={},source=s.splitlines(True))
    def code(s):return dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(True))
    cells=[md('''# SpatialForge v18 — Latent navigation pretraining + autoregressive routes + STOP
**Research pilot. A score improvement has not been demonstrated. The best confirmed hidden score remains 49.728183.**

This implementation pretrains temporal navigation on the released VAE sequences, then fine-tunes a recurrent policy to generate a complete action sequence from one initial RGB image and instruction. Motion uses joint xyz/yaw action tokens with bounded residuals; STOP is an explicit categorical target. During policy training and inference, future observations come from the model's own predictions. Actual future latents are targets only. This is a compact new model, not a reproduction of LCVN-WM/AC/Uni.

The supplied archive includes frozen DINOv2 training features and the 49.728183 baseline submission. Those features were computed from initial training RGB images only. Contextual instruction features are cached once using MiniLM. The navigation decoder, cross-attention and latent dynamics are trained; the generic encoders stay frozen in this pilot.

**Fresh Drive: yes.** Select a T4 GPU or better and upload the supplied bootstrap ZIP once. Earlier project folders and checkpoints are unnecessary. Allow roughly 8–10 GB free Drive storage. Preparation streams the 14.9 GB latent archive plus the 7.41 GB validation RGB archive; it does not save these full archives or download the 57.6 GB raw training video. Internet transfer is still required.

Default fit size is **4,000 physical routes**, with two temporal-pretraining epochs and up to four policy epochs. Held-out recordings are separate from fit recordings, and exact starting-image duplicates are excluded across fit/holdout. This pilot is larger than the previous 581-route test but remains a pilot. Training time is unmeasured on Colab. The loop reports measured speed after 20 updates and saves/returns every 45 minutes. Rerun the training cell to continue.

A local representation check reconstructs routes using reference-selected action tokens; its score is an upper-bound diagnostic, never a policy result. Checkpoint selection uses free-running predictions on held-out training recordings. The paired public audit compares the new policy with the exact 49.728183 method. That public audit has been reused and cannot guarantee hidden-test gains.
'''),
    code("%pip -q install 'transformers==4.57.6' 'scikit-learn==1.7.2' safetensors tokenizers pillow requests tqdm 'gdown==6.5.2'"),
    code('''from pathlib import Path
import hashlib,json,os,shutil,sys,zipfile
import torch
from google.colab import drive,files
drive.mount('/content/drive')
assert torch.cuda.is_available(), 'Select a GPU runtime for feature encoding and training.'
WORK=Path('/content/spatialforge_v18');WORK.mkdir(exist_ok=True)
PERSIST=Path('/content/drive/MyDrive/SpatialForge_v18_latent_ar');PERSIST.mkdir(parents=True,exist_ok=True)
CONFIG=dict(pilot_routes=4000,codes=512,width=192,batch_size=64,lr=3e-4,
            pretrain_epochs=2,policy_epochs=4,patience=2,eval_episodes=600,
            save_updates=50,session_minutes=45)
print(torch.cuda.get_device_name(0))
'''),
    code("EXPECTED_HASH='"+digest+"'\n"+'''def checksum(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()
archive=PERSIST/'bootstrap.zip'
if not archive.exists():
    print('Upload SpatialForge_v18_LatentAR_FreshDrive_Bootstrap.zip')
    uploaded=files.upload();names=[n for n in uploaded if n.endswith('.zip')]
    assert len(names)==1
    source=Path(names[0]);assert checksum(source)==EXPECTED_HASH
    temp=archive.with_suffix('.upload');shutil.copyfile(source,temp)
    assert checksum(temp)==EXPECTED_HASH;temp.replace(archive)
assert checksum(archive)==EXPECTED_HASH
with zipfile.ZipFile(archive) as z:
    manifest=json.loads(z.read('manifest.json'))
    for name,expected in manifest.items():
        p=(WORK/name).resolve();assert p.is_relative_to(WORK.resolve())
        if p.exists() and checksum(p)==expected:continue
        blob=z.read(name);assert hashlib.sha256(blob).hexdigest()==expected
        p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(blob)
    (WORK/'manifest.json').write_text(json.dumps(manifest))
sys.path.insert(0,str(WORK))
from spatialforge_v18 import run
RUN=run.initialize(WORK,PERSIST,CONFIG)
print('Run',RUN,'persistent folder',run.STORE)
'''),
    md('''## Prepare released temporal sequences and instruction features
The first run scans the latent TAR, verifies metadata names and frame/action counts, pools 32×32 latents to 8×8, and commits compact shards with a resume cursor. Only the training split supplies temporal targets. On interruption, rerun from the top with the same configuration and folder. Committed shards survive. The instruction encoder cache is rebuilt if its first pass was interrupted.
'''),
    code('''METADATA=run.prepare()
MODEL=run.make_model()
run.quantization_check(MODEL)
'''),
    md('''## Pretrain dynamics, then train free-running route prediction
Pretraining uses recorded previous visual states to learn temporal dynamics. Policy fine-tuning removes those visual teacher inputs and uses the model's own imagined states; recorded previous actions are gradually mixed with predicted action tokens. Future latents remain supervision targets. Evaluation always runs without reference actions, intermediate images or reference route length.

Checkpoint state includes phase, epoch, next instruction, weights, optimizer, scaler and CPU/CUDA RNG state. Run identity includes code/assets/configuration. To move accounts, copy the entire `SpatialForge_v18_latent_ar` folder, keep CONFIG identical, and rerun this notebook from the top. Resume is from the last committed update, not an unsaved on-screen step.
'''),
    code('''COMPLETE=run.train(MODEL)
print('Training finished' if COMPLETE else 'Checkpoint saved. Rerun this training cell to continue.')
'''),
    md('''## Measure against the confirmed best baseline
This downloads/streams validation initial RGB inputs if missing. It measures a fresh internal recording audit and the existing paired public tune/audit groups. Model/baseline blend weight is selected on tuning groups before audit reporting. The public audit is reused; confidence intervals do not correct that reuse. No hidden score is known.
'''),
    code('''REPORT=None
if COMPLETE:
    REPORT=run.validate(MODEL)
    files.download(str(run.STORE/'validation_v18.json'))
else:
    print('Finish the saved training chunks before validation.')
'''),
    md('''## Export a separate submission when measurement supports it
Export requires positive walking audit gain with a paired 95% interval above zero. This threshold does not establish a substantial or hidden-test gain. Inspect the report's magnitude before spending another submission. If the pilot fails, keep the existing best ZIP; the notebook will not relabel a fallback as an improvement.

The test package is downloaded automatically. Only initial RGB and instruction enter the new policy. Existing vehicle predictions are retained. Output has exactly 15,303 episode IDs, finite bounded actions, 1–64 steps, and only root-level `test.json`. The filename is new and experimental. Nothing is submitted automatically.
'''),
    code('''if REPORT is not None:
    OUTPUT=run.export(MODEL,REPORT)
    print('Experimental submission:',OUTPUT,'Hidden score unknown.')
    files.download(str(OUTPUT))
'''),
    md('''After a positive pilot, a larger fit can be tested by setting `pilot_routes=0`; that creates a separate run and requires more training. Do not start it based on action-token reconstruction scores or training loss. Use measured free-running route scores and paired baseline comparison.

Sources: [official LCVN release](https://github.com/UWMILab/LCVN), [released latents](https://huggingface.co/datasets/fly1113/LCVN), [WorldNav scorer](https://github.com/roboworld2026/track1). Local checks exercise real released latent loading, frame/action alignment, causal generation, STOP, finite loss/gradients, geometry bounds, deterministic checkpoint reload, and notebook/package consistency. Full Colab training has not been run by this packaging script.
''')]
    nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(accelerator='GPU',colab=dict(name='SpatialForge_v18_LatentAR_FreshDrive.ipynb'),kernelspec=dict(display_name='Python 3',language='python',name='python3')))
    path=ROOT/'notebooks/SpatialForge_v18_LatentAR_FreshDrive.ipynb';path.write_text(json.dumps(nb,indent=1))
    print(path,archive,archive.stat().st_size,digest)

if __name__=='__main__':main()
