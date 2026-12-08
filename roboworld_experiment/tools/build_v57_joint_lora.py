"""Package a fresh-Drive, jointly trainable visual/language T4 experiment."""
import hashlib,json,os,pickle,shutil,zipfile
from pathlib import Path
import numpy as np
import torch
from tools.train_v20_wide_routes import inputs
from tools.probe_v20_domain_utility import representations
from tools.export_v19_best_routes import build_test_features_base
from tools.export_v18_walking_heading import ROOT
from tools.build_v30_t4_pilot import code_cell,markdown
from spatialforge_v14 import fresh_routes as c

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    torch.set_num_threads(3);dest=ROOT/'.cache/v57_portable';dest.mkdir(exist_ok=True);old=ROOT/'.cache/v30_portable';output=ROOT/'SpatialForge_v57_JointLoRA_T4.zip';assert not output.exists(),'Existing package preserved.'
    package=dest/'spatialforge_v57';package.mkdir(exist_ok=True)
    for p in (ROOT/'spatialforge_v57').glob('*.py'):shutil.copyfile(p,package/p.name)
    (dest/'images').mkdir(exist_ok=True)
    for p in (old/'images').glob('*.jpg'):
        target=dest/'images'/p.name
        if not target.exists():os.link(p,target)
    records=json.loads((old/'records.json').read_text());ids=[r['id'] for r in records['rows']];n=len(ids)-len(records['public']);train,public,raw,hashes=inputs();allrows=train+public;lookup={r['id']:i for i,r in enumerate(allrows)};ix=np.array([lookup[rid] for rid in ids]);_,teacher=representations(raw[ix],torch.device('cpu'));del raw
    info=json.loads((ROOT/'.cache/navigation_route_utilities.json').read_text());assert info['training_ids']==[r['id'] for r in train];labels=np.load(ROOT/'.cache/navigation_route_utilities.npy')[np.array(info['row_to_physical'])[ix[:n]]];poses=[c.integrate(allrows[i]['actions']) for i in ix[:n]];aux=np.array([[np.log(max(.1,np.linalg.norm(p[:,:2],axis=1).max())),np.log1p(np.maximum(np.diff(p[:,2]),0).sum()),np.log1p(np.maximum(-np.diff(p[:,2]),0).sum())] for p in poses],dtype='f4')
    with np.load(old/'data.npz') as z:query=z['query'];fit=z['fit'];held=z['held']
    np.savez_compressed(dest/'utility.npz',query=query,teacher=teacher,labels=labels,aux=aux,fit=fit,held=held)
    original=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());records['public_base']=original['actions'];(dest/'records.json').write_text(json.dumps(records,separators=(',',':'),allow_nan=False));shutil.copyfile(old/'prior.pt',dest/'prior.pt')
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);np.savez_compressed(dest/'book.npz',paths=book['prototypes'].numpy(),counts=book['counts'].numpy())
    tr=json.loads((old/'test_records.json').read_text());testids=[r['id'] for r in tr['rows']];basic=build_test_features_base(testids,ROOT/'.cache/test_navigation_inputs.npz')
    with np.load(ROOT/'.cache/omnivla_test_grounding_inputs.npz') as z:
        mapping={rid:i for i,rid in enumerate(z['ids'].tolist())};ground=z['features'][[mapping[rid] for rid in testids]].astype('f4')
    _,testteacher=representations(np.c_[basic,ground],torch.device('cpu'))
    with np.load(old/'test_inputs.npz') as z:testquery=z['query']
    np.savez_compressed(dest/'test_utility.npz',query=testquery,teacher=testteacher)
    with zipfile.ZipFile(ROOT/'submission_v15_joint_experimental.zip') as z:base={e['episode_id']:e['actions'] for e in json.loads(z.read('test.json'))['episodes']}
    with np.load(ROOT/'.cache/v38_test_routing.npz') as z:prob=dict(zip(z['ids'].tolist(),z['probability']))
    tr['base']=[base[rid] for rid in testids];tr['update_ids']=[rid for rid in testids if prob[rid]<.99];assert len(tr['update_ids'])==8488;(dest/'test_records.json').write_text(json.dumps(tr,separators=(',',':'),allow_nan=False))
    source=ROOT/'submission_v54_highres_vehicle_experimental.zip';assert sha(source)=='dabe912879b70d6924f6f4306db38c86207fccf76ff7216731d416889937776e';shutil.copyfile(source,dest/'incumbent_v54.zip')
    for r in records['rows']+tr['rows']:assert sha(dest/'images'/(r['image_sha']+'.jpg'))==r['image_sha']
    manifest=dict(version='v57-joint-lora-1',model='Qwen/Qwen3-VL-4B-Instruct',baseline_live_score=54.262228,incumbent_sha256=sha(source),training_instructions=n,fit_instructions=int(fit.sum()),image_held_instructions=int(held.sum()),public_instructions=len(public),walking_test_updates=8488,vehicle_preserved=6815,training_method='NF4 LoRA on last 8 language layers and last 4 vision blocks; full-token attention pooling and metric route utility head; stopping/signed-turn auxiliaries.',t4_execution='Not run locally. Real tiny-Qwen CPU tests check joint gradients and identity fallback; the notebook requires CUDA preflight before sustained training.',validation_limitation='Historically reused common-parent walking audit; the lost V15 checkpoint prevents exact full-private-parent validation. No hidden score or 60+ guarantee.',sources=['https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct','https://huggingface.co/docs/peft/main/en/developer_guides/quantization'],files={str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file() and p.name!='manifest.json'})
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(dest.rglob('*')):
            if p.is_file():z.write(p,str(p.relative_to(dest)))
    with zipfile.ZipFile(output) as z:assert z.testzip() is None
    bundle_sha=sha(output)
    cells=[markdown('# V57 — Joint visual-language navigation fine-tuning on T4\n\nPreserves **V54 (54.262228 live)**. This is a new **unmeasured** experiment, not a 60+ submission. Unlike V30, it trains visual and language LoRA adapters inside the multimodal model. It uses complete-route metric targets, stopping/turn auxiliaries, and the strong existing policy as an exact no-change prior.\n\nUse a **fresh T4 runtime** and any Drive account with about 1 GB free for this bundle and small adapter checkpoints. The approximately 9 GB base-model download stays in Colab temporary storage. No old Drive training folders are needed.\n\nRun cells in order. The default is one epoch with a **four-hour training budget**, plus validation and (only after success) test inference. Actual runtime is unmeasured and printed after each 64 examples. Training and test predictions resume after disconnects. A new submission requires at least **+1.5 walking validation points with a positive grouped confidence interval**. This does not guarantee an overall live improvement.\n\nThe public walking comparator uses the common retained parent and has been reused extensively. The final vehicle predictions remain exactly V54.'),
    code_cell("import os\nos.environ['HF_HUB_DISABLE_XET']='1'\n!pip -q install 'transformers==4.57.6' 'peft==0.17.1' 'accelerate>=1.10,<2' 'bitsandbytes>=0.47,<0.50' safetensors\nimport torch\nassert torch.cuda.is_available(), 'Select Runtime → Change runtime type → T4 GPU.'\nprint(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30,1), 'GB')\n"),
    code_cell("from google.colab import drive, files\nfrom pathlib import Path\nimport hashlib, zipfile, json, sys\ndrive.mount('/content/drive')\nPERSIST=Path('/content/drive/MyDrive/SpatialForge_v57_joint_lora')\nPERSIST.mkdir(parents=True,exist_ok=True)\nBUNDLE=PERSIST/'bootstrap.zip'\n"+f"EXPECTED_SHA={bundle_sha!r}\n"+"if not BUNDLE.exists():\n    print('Upload SpatialForge_v57_JointLoRA_T4.zip downloaded from Codex.')\n    uploaded=files.upload()\n    assert len(uploaded)==1\n    name=next(iter(uploaded)); blob=uploaded[name]\n    assert hashlib.sha256(blob).hexdigest()==EXPECTED_SHA\n    staged=BUNDLE.with_suffix('.upload'); staged.write_bytes(blob); staged.replace(BUNDLE)\n    del uploaded,blob\nassert hashlib.sha256(BUNDLE.read_bytes()).hexdigest()==EXPECTED_SHA\nROOT=Path('/content/spatialforge_v57_bundle'); ROOT.mkdir(exist_ok=True)\nwith zipfile.ZipFile(BUNDLE) as z:\n    for member in z.infolist():\n        assert (ROOT/member.filename).resolve().is_relative_to(ROOT.resolve()), 'Unsafe archive path'\n    z.extractall(ROOT)\nmanifest=json.loads((ROOT/'manifest.json').read_text())\nfor relative,expected in manifest['files'].items():\n    assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected,relative\nsys.path.insert(0,str(ROOT))\nfrom spatialforge_v57 import joint\nprint({k:manifest[k] for k in ['baseline_live_score','training_instructions','fit_instructions','image_held_instructions']})\n"),
    code_cell("CONFIG=joint.initialize(ROOT,PERSIST)\nEPOCHS=1\nTRAINING_HOUR_BUDGET=4.0\nMODEL,HEAD,PROCESSOR,ADAPTED=joint.train(ROOT,PERSIST,CONFIG,epochs=EPOCHS,hour_budget=TRAINING_HOUR_BUDGET)\nprint('A checkpoint improved the image-held component:',ADAPTED)\n"),
    code_cell("REPORT=joint.validate(ROOT,PERSIST,MODEL,HEAD,PROCESSOR,ADAPTED,minimum_gain=1.5)\nprint(json.dumps(REPORT,indent=2))\nfiles.download(str(PERSIST/'validation_v57.json'))\n"),
    markdown('## Submission export only after the measured pilot gate passes\n\nThis cell starts test inference only after the paired walking gain and grouped confidence interval pass. A small component training gain is insufficient. Exact V54 vehicle predictions are retained. Do not submit this bootstrap ZIP; only the `submission_v57_joint_lora_experimental.zip` produced below is a submission.'),
    code_cell("OUTPUT=None\nif REPORT['pilot_passed']:\n    OUTPUT=joint.export(ROOT,PERSIST,MODEL,HEAD,PROCESSOR,REPORT)\n    print('New experimental submission:',OUTPUT,'Hidden score unknown.')\n    files.download(str(OUTPUT))\nelse:\n    print('Pilot did not establish enough improvement. V54 is preserved; no test inference or new submission started.')\n")]
    notebook=ROOT/'notebooks/SpatialForge_v57_JointLoRA_FreshDrive.ipynb';notebook.write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),colab=dict(provenance=[]),accelerator='GPU'),nbformat=4,nbformat_minor=5),indent=1))
    report=dict(bundle=str(output),sha256=bundle_sha,size_bytes=output.stat().st_size,notebook=str(notebook),manifest=manifest,t4_measured=False);(ROOT/'reports/v57_joint_lora_package.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='manifest'},indent=2),flush=True)

if __name__=='__main__':main()
