"""Package all available training inputs and a direct spatial-language T4 trainer."""
import io,json,pickle,shutil,time,zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from PIL import Image
from tools.probe_v58_multimodal_routes import ROOT,MixtureRoutes,inputs,encode,infer,N,c
from tools.export_v60_metric_routes import source_representation
from tools.cumulative_routes import load,baseline
from tools.build_v30_t4_pilot import code_cell,markdown
from spatialforge_v86.model import encode_actions,expand_prior,decode,decode_with_anchor
from spatialforge_v86.risk import Routes,pack
from spatialforge_v86.common import sha,camera
from spatialforge_v86.runtime import exact_scores

DEST=ROOT/'.cache/v86_portable'
OUTPUT=ROOT/'SpatialForge_v86_FullSpatial_T4.zip'


def image_asset(blob,target):
    with Image.open(io.BytesIO(blob)) as image:
        image=camera(image).resize((336,210),Image.Resampling.BICUBIC)
        image.save(target,'JPEG',quality=96,subsampling=0)


def anchor_arrays(actions):
    poses=np.zeros((len(actions),65,3),dtype='f8')
    counts=np.array([len(a) for a in actions],dtype='i2')
    for i,a in enumerate(actions):
        p=c.integrate(a);poses[i,:len(p)]=p;poses[i,len(p):]=p[-1]
    return dict(anchor=encode_actions(actions),base_pose=poses,base_count=counts)


def main():
    torch.set_num_threads(3);start=time.monotonic();DEST.mkdir(exist_ok=True)
    assert not OUTPUT.exists(),'Preserve existing package.'
    package=DEST/'spatialforge_v86';package.mkdir(exist_ok=True)
    for p in (ROOT/'spatialforge_v86').glob('*.py'):shutil.copy2(p,package/p.name)
    (DEST/'images').mkdir(exist_ok=True)
    if not (DEST/'data_ready.json').exists():
        train,public,raw,hashes=inputs();rows=train+public;nt=len(train)
        saved=torch.load(ROOT/'checkpoints/confirmed_v70/model.pt',map_location='cpu',weights_only=False)
        query=np.clip((raw-saved['mean'])/saved['scale'],-8,8).astype('f4');del raw
        with np.load(ROOT/'.cache/v48_transport_sources.npz') as z:
            assert z['ids'].tolist()==[r['id'] for r in rows]
            coarse=z['points'];counts=z['counts']
        points=np.stack([np.stack([np.interp(np.linspace(0,1,N),np.linspace(0,1,9),p[:,a]) for a in range(3)],1) for p in coarse])
        source=encode(points,counts);net=MixtureRoutes(query.shape[1]);net.load_state_dict(saved['best_state'])
        values,logits=infer(net,torch.tensor(query),torch.tensor(source));del query,source
        targets=encode_actions([r['actions'] for r in rows])
        assert all(1<=len(r['actions'])<=64 for r in rows)
        initial=decode(expand_prior(torch.tensor(values[np.arange(len(values)),logits.argmax(1)][:,None])).numpy()[:,0])
        dev=load();assert [r['id'] for r in dev['rows'][dev['ntrain']:]]==[r['id'] for r in public]
        public_incumbent=[np.asarray(a).tolist() for a in baseline(dev)[dev['ntrain']:]]
        initial[nt:]=[np.asarray(a) for a in public_incumbent]
        anchor_data=anchor_arrays(initial)
        np.savez_compressed(DEST/'development.npz',prior=values.astype('f4'),logits=logits.astype('f4'),target=targets,**anchor_data)
        np.savez_compressed(DEST/'reference.npz',**pack(Routes([r['actions'] for r in rows])))
        held=np.array([int(h[:8],16)%20==0 for h in hashes[:nt]])
        fit=np.flatnonzero(~held);held=np.flatnonzero(held)
        assert len(fit)==82047 and len(held)==4287
        before=[initial[i] for i in held]
        held_score=float(exact_scores(before,[train[i]['actions'] for i in held]).mean())
        tr=load('test');records=json.loads((ROOT/'.cache/v57_portable/test_records.json').read_text())
        positions=[i for i,rid in enumerate(tr['ids']) if rid in tr['updates']]
        test_query=tr['query'][positions];test_source=tr['source'][positions]
        test_values,test_logits=infer(net,torch.tensor(test_query),torch.tensor(test_source))
        byid={r['id']:r for r in records['rows']};test=[byid[tr['ids'][i]] for i in positions]
        source_zip=ROOT/'submission_v85_cumulative_best_experimental.zip'
        with zipfile.ZipFile(source_zip) as z:old={e['episode_id']:e['actions'] for e in json.loads(z.read('test.json'))['episodes']}
        test_anchor=anchor_arrays([old[r['id']] for r in test])
        np.savez_compressed(DEST/'test.npz',prior=test_values.astype('f4'),logits=test_logits.astype('f4'),**test_anchor)
        predicted=decode_with_anchor(test_anchor['anchor'],test_anchor['base_pose'],test_anchor['base_count'],test_anchor['anchor'])
        error=max(float(np.max(abs(a-np.asarray(old[r['id']])))) for r,a in zip(test,predicted));assert error<1e-5,error
        prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
        info=dict(rows=[dict(id=r['id'],instruction=r['instruction'],image_sha=h) for r,h in zip(rows,hashes)],
                  ntrain=nt,fit=fit.tolist(),held=held.tolist(),held_baseline_score=held_score,
                  training_references=[np.asarray(r['actions']).tolist() for r in train],public=public,
                  public_references=[np.asarray(r['actions']).tolist() for r in public],public_incumbent=public_incumbent,
                  tune=prior['tune'],audit=prior['audit'],test=test,walking_update_ids=sorted(tr['updates']))
        (DEST/'records.json').write_text(json.dumps(info,separators=(',',':'),allow_nan=False))
        shutil.copy2(source_zip,DEST/'incumbent_v85.zip')
        (DEST/'data_ready.json').write_text(json.dumps(dict(available_training=nt,fit=len(fit),held=len(held),public=len(public),test=len(test),identity_test_max_error=error)))
        print('Full-data priors and labels ready', (DEST/'data_ready.json').read_text(),flush=True)
    info=json.loads((DEST/'records.json').read_text())
    wanted={r['id']:r['image_sha'] for r in info['rows']}
    # Reuse exact raw JPEGs when present, then scan the recovered archive windows.
    for r in info['rows']+info['test']:
        target=DEST/'images'/(r['image_sha']+'.jpg')
        cached=ROOT/'.cache/v57_portable/images'/(r['image_sha']+'.jpg')
        if not target.exists() and cached.exists():
            blob=cached.read_bytes();assert sha(cached)==r['image_sha'];image_asset(blob,target)
    for split in ['train','val_seen']:
        for path in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts'/split).glob('*.zip')):
            with zipfile.ZipFile(path) as z:
                for entry in json.loads(z.read('_manifest.json'))['parts']:
                    rid=entry['parent'].rsplit('/',1)[-1]
                    if entry['name']!='0.jpg' or rid not in wanted:continue
                    h=wanted[rid];target=DEST/'images'/(h+'.jpg')
                    if target.exists():continue
                    blob=z.read(entry['key']);assert c.digest(blob)==h;image_asset(blob,target)
        print('Initial images prepared',split,len(list((DEST/'images').glob('*.jpg'))),flush=True)
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        for r in info['test']:
            target=DEST/'images'/(r['image_sha']+'.jpg')
            if not target.exists():
                blob=z.read(f'test/{r["id"]}/0.jpg');assert c.digest(blob)==r['image_sha'];image_asset(blob,target)
    for r in info['rows']+info['test']:assert (DEST/'images'/(r['image_sha']+'.jpg')).exists()
    manifest=dict(version='v86-full-spatial-1',image_size=[336,210],
                  available_training_instructions=info['ntrain'],fit_instructions=len(info['fit']),held_instructions=len(info['held']),
                  public_instructions=len(info['public']),walking_test_updates=8488,vehicle_preserved=6815,
                  vision='facebook/dinov2-large',text='BAAI/bge-base-en-v1.5',
                  method='All-layer rank-16 visual/text LoRA; full spatial tokens and complete instructions; four-layer cross-modal decoder; six continuous 33-knot routes; supervised warm-up then differentiable route/heading risk; EMA and exact full-route held selection.',
                  training='Eight full epochs by default, plateau selection after at least four epochs. No fixed hour cap or 6144-example pilot restriction. Checkpoint/optimizer/scaler/RNG/cursor and best EMA resume from Drive.',
                  source_submission_sha=sha(DEST/'incumbent_v85.zip'),confirmed_v70_score=54.413333,
                  source_v85_live_score=None,cuda_tested_locally=False,
                  limitations='GPU fit/speed and navigation gain require the Colab run. Training Frechet term is sampled; final validation uses exact official metrics. Public walking audit is historically reused/common-parent. No 60.6/top-five guarantee.',
                  files={str(p.relative_to(DEST)):sha(p) for p in sorted(DEST.rglob('*')) if p.is_file() and p.name!='manifest.json'})
    (DEST/'manifest.json').write_text(json.dumps(manifest,indent=2))
    with zipfile.ZipFile(OUTPUT,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(DEST.rglob('*')):
            if p.is_file():z.write(p,str(p.relative_to(DEST)))
    with zipfile.ZipFile(OUTPUT) as z:assert z.testzip() is None
    expected=sha(OUTPUT)
    cells=[markdown('# V86 — Full-data spatial-language route training on T4\n\nThis replaces the previous 6,144-example route critic with a direct route generator trained on all **86,334 available training instructions** (82,047 fit, 4,287 image-held). Default encoders are **DINOv2-Large + BGE-Base**, with adapters throughout both encoders, 336×210 spatial images, and six continuous 33-waypoint route modes. V85 vehicle improvements are retained.\n\n**Use T4 GPU.** Put the downloaded bootstrap ZIP in `MyDrive/SpatialForge_v86/bootstrap.zip`, or upload it when prompted below. You do not need any older Drive artifacts. Keep several GB of Drive space for the bundle, adapter/head checkpoints and resumable predictions. Public model weights download into temporary Colab storage.\n\nRun all cells in order. The default trains up to **eight full epochs** with no fixed hour cap; measured speed/remaining time is printed during training. Colab can still disconnect: reconnect a GPU and rerun these cells to resume from the last saved optimizer boundary. Model quality and T4 throughput have not been measured by Codex; the CUDA gradient/memory preflight runs here before training.\n\n**This bootstrap ZIP is not a competition submission.** The final cell exports new predictions only after an exact paired public improvement passes. If it fails, it returns the preserved V85 submission explicitly, rather than renaming it as a new model. A 60.6 score or top-five finish is not established.'),
        code_cell("import os\nos.environ['HF_HUB_DISABLE_XET']='1'\n!pip -q install 'transformers==4.57.6' 'peft==0.17.1' 'accelerate>=1.10,<2' safetensors pillow\nimport torch\nassert torch.cuda.is_available(), 'Select Runtime → Change runtime type → T4 GPU.'\nprint(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30,1), 'GB')\n"),
        code_cell("from google.colab import drive, files\nfrom pathlib import Path\nimport hashlib,json,zipfile,sys,gc\ndrive.mount('/content/drive')\nPERSIST=Path('/content/drive/MyDrive/SpatialForge_v86'); PERSIST.mkdir(exist_ok=True)\nBUNDLE=PERSIST/'bootstrap.zip'\n"+f"EXPECTED_SHA={expected!r}\n"+"if not BUNDLE.exists():\n    print('Upload SpatialForge_v86_FullSpatial_T4.zip downloaded from Codex.')\n    uploaded=files.upload(); assert len(uploaded)==1\n    blob=next(iter(uploaded.values())); assert hashlib.sha256(blob).hexdigest()==EXPECTED_SHA\n    staged=BUNDLE.with_suffix('.upload'); staged.write_bytes(blob); staged.replace(BUNDLE)\n    del uploaded,blob; gc.collect()\nassert hashlib.sha256(BUNDLE.read_bytes()).hexdigest()==EXPECTED_SHA\nROOT=Path('/content/spatialforge_v86_bundle'); ROOT.mkdir(exist_ok=True)\nwith zipfile.ZipFile(BUNDLE) as z:\n    assert z.testzip() is None\n    for member in z.infolist():\n        assert (ROOT/member.filename).resolve().is_relative_to(ROOT.resolve()),'Unsafe archive path'\n    z.extractall(ROOT)\nmanifest=json.loads((ROOT/'manifest.json').read_text())\nfor relative,expected in manifest['files'].items():\n    assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected,relative\nsys.path.insert(0,str(ROOT))\nfrom spatialforge_v86 import runtime\nprint({k:manifest[k] for k in ['available_training_instructions','fit_instructions','held_instructions','walking_test_updates']})\n"),
        code_cell("CONFIG=runtime.initialize(ROOT,PERSIST)\nprint(json.dumps(CONFIG,indent=2))\nMODEL,TOKENIZER,BATCH,TRAINING=runtime.train(ROOT,PERSIST,CONFIG)\nprint(json.dumps(TRAINING,indent=2))\n"),
        code_cell("REPORT=runtime.validate(ROOT,PERSIST,CONFIG,MODEL,TOKENIZER,BATCH)\nfiles.download(str(PERSIST/'validation_v86.json'))\n"),
        code_cell("OUTPUT=runtime.export(ROOT,PERSIST,CONFIG,MODEL,TOKENIZER,BATCH,REPORT)\nprint('Output:',OUTPUT)\nprint('New trained submission' if REPORT['passed'] else 'Preserved V85 baseline: new training did not establish a gain')\nfiles.download(str(OUTPUT))\n"),
        markdown('If the result does not improve, send `validation_v86.json` and `training_report.json` from the Drive folder. These contain complete-route validation and training history. To resume a disconnected session, rerun this notebook unchanged; do not delete the Drive run folder. Public audit gains are development evidence, not a hidden leaderboard score.')]
    notebook=ROOT/'notebooks/SpatialForge_v86_FullSpatial_T4.ipynb'
    notebook.write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),colab=dict(provenance=[]),accelerator='GPU'),nbformat=4,nbformat_minor=5),indent=1))
    report=dict(bundle=str(OUTPUT),sha256=expected,bytes=OUTPUT.stat().st_size,notebook=str(notebook),seconds=round(time.monotonic()-start),manifest=manifest)
    (ROOT/'reports/v86_full_spatial_package.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='manifest'},indent=2),flush=True)


if __name__=='__main__':main()
