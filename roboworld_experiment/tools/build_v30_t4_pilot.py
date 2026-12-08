"""Build a self-contained initial-RGB-only T4 grounding pilot and notebook."""
import ast,hashlib,io,json,pickle,shutil,time,zipfile
from pathlib import Path
import numpy as np
import torch
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.train_v20_wide_routes import inputs
from tools.prepare_mobileclip_navigation import selected_rows
from tools.export_v19_best_routes import build_test_features_base
from tools.export_v19_verified import predict
from tools.probe_v21_grounded_energy import candidates

DEST=ROOT/'.cache/v30_portable';OUTPUT=ROOT/'SpatialForge_v30_T4_GroundedPilot.zip'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_cell(source):return dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=source.splitlines(keepends=True))
def markdown(source):return dict(cell_type='markdown',metadata={},source=source.splitlines(keepends=True))


def main():
    assert not OUTPUT.exists(),'Existing package preserved; build a new version instead.'
    DEST.mkdir(parents=True,exist_ok=True);(DEST/'images').mkdir(exist_ok=True);package=DEST/'spatialforge_v30';package.mkdir(exist_ok=True)
    (package/'__init__.py').write_text('')
    source=(ROOT/'spatialforge_v14/fresh_routes.py').read_text();tree=ast.parse(source)
    names={'capped','integrate','resampled','decode','score'}
    functions=[ast.get_source_segment(source,node) for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    (package/'geometry.py').write_text('import numpy as np\n\n'+'\n\n'.join(functions)+'\n')
    source=(ROOT/'tools/probe_training_route_energy.py').read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='RouteEnergy')
    (package/'models.py').write_text('import torch\nfrom torch import nn\n\n'+ast.get_source_segment(source,node)+'\n')
    shutil.copyfile(ROOT/'spatialforge_v30/pilot.py',package/'pilot.py');shutil.copyfile(ROOT/'vendor/worldnav_metrics.py',package/'worldnav_metrics.py')
    all_train,public,raw,hashes=inputs();pilot,_=selected_rows(2048);n=len(pilot);rows=pilot+public
    all_ids=[r['id'] for r in all_train+public];mapping={rid:i for i,rid in enumerate(all_ids)};indices=[mapping[r['id']] for r in rows]
    prior=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False)
    query=np.clip((raw[indices]-prior['mean'])/prior['scale'],-8,8).astype('f4');del raw
    image_sha=[str(hashes[i]) for i in indices];held=np.array([int(h[:8],16)%20==0 for h in image_sha[:n]])
    assert not set(np.array(image_sha[:n])[~held])&set(np.array(image_sha[:n])[held])
    assert not set(image_sha[:n])&set(image_sha[n:])
    with np.load(ROOT/'.cache/training_route_energy_inputs.npz') as z:
        assert z['ids'].tolist()==all_ids
        train_paths=z['candidates'][indices[:n]];train_counts=z['counts'][indices[:n]];train_anchor=z['anchor'][indices[:n]];labels=z['labels'][indices[:n]]
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:public_paths=z['paths'];public_counts=z['counts']
    np.savez_compressed(DEST/'data.npz',query=query,training_count=n,fit=~held,held=held,train_paths=train_paths,train_counts=train_counts,train_anchor=train_anchor,labels=labels,public_paths=public_paths,public_counts=public_counts)
    torch.save(dict(states=prior['states'],dimensions=prior['dimensions']),DEST/'prior.pt')
    original=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:public_current=[np.asarray(a).tolist() for a in pickle.load(f)['base']]
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:logits=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:logits=logits+z['prediction']
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);prototypes=book['prototypes'].numpy();counts=book['counts'].numpy()
    public_parent=[apply_route_blend(a,prototypes[k],counts[k],.5).tolist() for a,k in zip(original['actions'],logits.argmax(1))]
    simplified=[dict(id=r['id'],instruction=r['instruction'],image_sha=h) for r,h in zip(rows,image_sha)]
    metadata=dict(rows=simplified,public=public,tune=original['tune'],audit=original['audit'],public_parent=public_parent,public_incumbent=public_current)
    (DEST/'records.json').write_text(json.dumps(metadata,separators=(',',':'),allow_nan=False))
    wanted={r['id']:h for r,h in zip(rows,image_sha)}
    for split in ['train','val_seen']:
        for path in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts'/split).glob('*.zip')):
            with zipfile.ZipFile(path) as z:
                for part in json.loads(z.read('_manifest.json'))['parts']:
                    rid=part['parent'].rsplit('/',1)[-1]
                    if part['name']=='0.jpg' and rid in wanted:
                        assert part['sha256']==wanted[rid]
                        output=DEST/'images'/(wanted[rid]+'.jpg')
                        if not output.exists():output.write_bytes(z.read(part['key']))
        print('Portable pilot image files',split,len(list((DEST/'images').glob('*.jpg'))),flush=True)
    with np.load(ROOT/'spatialforge_v15/assets/test_words.npz') as z:test_ids=z['ids'].tolist()
    basic=build_test_features_base(test_ids,ROOT/'.cache/test_navigation_inputs.npz')
    with np.load(ROOT/'.cache/omnivla_test_grounding_inputs.npz') as z:
        lookup={rid:i for i,rid in enumerate(z['ids'].tolist())};positions=[lookup[rid] for rid in test_ids]
        ground=z['features'][positions].astype('f4');test_hashes=z['hashes'][positions].tolist()
    raw=np.c_[basic,ground];test_query=np.clip((raw-prior['mean'])/prior['scale'],-8,8).astype('f4')
    base_weights=torch.load(ROOT/'.cache/navigation_pretrained_routes.pt',map_location='cpu',weights_only=False)
    goal_weights=torch.load(ROOT/'.cache/navigation_pretrained_routes_omnivla.pt',map_location='cpu',weights_only=False)
    logits=(predict(base_weights,basic)+predict(goal_weights,raw))/2
    with zipfile.ZipFile(ROOT/'submission_v19_omni_base_verified_experimental.zip') as z:parent={e['episode_id']:e['actions'] for e in json.loads(z.read('test.json'))['episodes']}
    pools=[candidates(parent[rid],prototypes,counts,top) for rid,top in zip(test_ids,np.argsort(logits,axis=1)[:,-8:])]
    np.savez_compressed(DEST/'test_inputs.npz',query=test_query,paths=np.stack([p for p,_ in pools]),counts=np.stack([n for _,n in pools]))
    test_wanted=dict(zip(test_ids,test_hashes));test_records={}
    from spatialforge_v14 import fresh_routes as c
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        for name in z.namelist():
            p=Path(name);rid=p.parent.name
            if rid not in test_wanted:continue
            if p.name=='0.jpg':
                blob=z.read(name);assert hashlib.sha256(blob).hexdigest()==test_wanted[rid]
                output=DEST/'images'/(test_wanted[rid]+'.jpg')
                if not output.exists():output.write_bytes(blob)
            elif p.name=='traj_data.pkl':
                d=c.RestrictedNumpy(io.BytesIO(z.read(name))).load();test_records[rid]=dict(id=rid,instruction=d['instruction'].strip(),image_sha=test_wanted[rid])
    assert set(test_records)==set(test_ids)
    assert all(set(r)=={'id','instruction','image_sha'} for r in test_records.values())
    (DEST/'test_records.json').write_text(json.dumps(dict(rows=[test_records[rid] for rid in test_ids],parent=[parent[rid] for rid in test_ids]),separators=(',',':')))
    shutil.copyfile(ROOT/'submission_v21_grounded_route_energy_experimental.zip',DEST/'incumbent_v21.zip')
    for r in [*simplified,*test_records.values()]:assert sha(DEST/'images'/(r['image_sha']+'.jpg'))==r['image_sha']
    manifest=dict(version='v30-t4-grounded-pilot-1',v21_sha256=sha(DEST/'incumbent_v21.zip'),confirmed_live_score=53.323692,training_instructions=n,training_fit=int((~held).sum()),training_image_holdout=int(held.sum()),public_instructions=len(public),test_walking_instructions=len(test_ids),test_uses_initial_rgb_and_instruction_only=True,large_model='Qwen/Qwen3-VL-4B-Instruct',sources=['https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct','https://huggingface.co/docs/transformers/v4.57.1/quantization/bitsandbytes'],limitation='Pilot not run on a T4 here. No gain or 61 score has been established. Old public comparator is reconstructed on common older parent; audit historically reused.',files={str(p.relative_to(DEST)):sha(p) for p in DEST.rglob('*') if p.is_file() and p.name!='manifest.json'})
    (DEST/'manifest.json').write_text(json.dumps(manifest,indent=2))
    with zipfile.ZipFile(OUTPUT,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(DEST.rglob('*')):
            if p.is_file():z.write(p,str(p.relative_to(DEST)))
    with zipfile.ZipFile(OUTPUT) as z:assert z.testzip() is None
    bundle_sha=sha(OUTPUT)
    cells=[markdown('# SpatialForge V30 — T4 large-grounding pilot\n\nPreserves the confirmed V21 submission (53.323692). This experiment is **unmeasured**. A frozen, quantized 4B vision-language model supplies richer initial-image/instruction grounding; a navigation residual is trained on released training labels. It does not fine-tune the 4B model.\n\nUse a fresh Colab **T4 GPU** runtime and any Drive account with room for this bundle and small caches. Run cells in order. The pilot must gain at least **2 walking audit points**, with a positive grouped confidence interval, before test inference/export. No 54–61 score is promised.\n\nDownloads of model weights remain in Colab temporary storage. Features and checkpoints resume from Drive. If disconnected, rerun from the top. Do not change the resolution or bundle in the same persisted run folder.'),
    code_cell("!pip -q install 'transformers==4.57.6' 'accelerate>=1.10,<2' 'bitsandbytes>=0.47,<0.50' safetensors\nimport torch\nassert torch.cuda.is_available(), 'Runtime → Change runtime type → T4 GPU'\nprint(torch.cuda.get_device_name(0), 'GPU GB', round(torch.cuda.get_device_properties(0).total_memory/2**30,1))\n"),
    code_cell("from google.colab import drive, files\nfrom pathlib import Path\nimport hashlib, shutil, zipfile, json, sys\ndrive.mount('/content/drive')\nPERSIST=Path('/content/drive/MyDrive/SpatialForge_v30_grounded_pilot')\nPERSIST.mkdir(parents=True,exist_ok=True)\nBUNDLE=PERSIST/'bootstrap.zip'\n"+f"EXPECTED_SHA={bundle_sha!r}\n"+"if not BUNDLE.exists():\n    print('Upload SpatialForge_v30_T4_GroundedPilot.zip downloaded from Codex.')\n    uploaded=files.upload()\n    assert len(uploaded)==1, 'Upload only the pilot ZIP.'\n    name=next(iter(uploaded)); blob=uploaded[name]\n    assert hashlib.sha256(blob).hexdigest()==EXPECTED_SHA, 'Wrong or incomplete bundle.'\n    staged=BUNDLE.with_suffix('.upload'); staged.write_bytes(blob); staged.replace(BUNDLE)\n    del uploaded, blob\nassert hashlib.sha256(BUNDLE.read_bytes()).hexdigest()==EXPECTED_SHA\nROOT=Path('/content/spatialforge_v30_bundle'); ROOT.mkdir(exist_ok=True)\nwith zipfile.ZipFile(BUNDLE) as z:\n    for member in z.infolist():\n        target=(ROOT/member.filename).resolve()\n        assert target.is_relative_to(ROOT.resolve()), 'Unsafe archive path'\n    z.extractall(ROOT)\nmanifest=json.loads((ROOT/'manifest.json').read_text())\nfor relative, expected in manifest['files'].items():\n    assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected, relative\nsys.path.insert(0,str(ROOT))\nfrom spatialforge_v30 import pilot\nprint({k:manifest[k] for k in ['confirmed_live_score','training_fit','training_image_holdout','public_instructions']})\n"),
    code_cell("import numpy as np, time\nrecords=json.loads((ROOT/'records.json').read_text())\nCONFIG=pilot.initialize(ROOT,PERSIST,max_pixels=384*384)\n# Measured after the first 64 uncached queries; stops if projected remaining time exceeds this budget.\nPILOT_FEATURE_HOUR_BUDGET=0.75\nFEATURES=pilot.encode(ROOT,PERSIST,records['rows'],CONFIG,'pilot',hour_budget=PILOT_FEATURE_HOUR_BUDGET)\nprint('Contextual feature matrix:',FEATURES.shape)\n"),
    code_cell("WEIGHTS=pilot.train(ROOT,PERSIST,FEATURES,epochs=12)\nREPORT=pilot.validate(ROOT,PERSIST,FEATURES,WEIGHTS,minimum_gain=2.0)\nprint('Pilot improvement gate passed:', REPORT['pilot_passed'])\n"),
    markdown('## Optional test export after a successful pilot\n\nThis cell does not start test inference if the pilot failed. Test feature caching uses initial RGB and instruction only. The same model revision, prompt, pooling and camera processing are used throughout. A measured runtime budget prevents an unexpectedly long test run. The vehicle branch remains exactly V21. Hidden-test score remains unknown.'),
    code_cell("OUTPUT=None\nif REPORT['pilot_passed']:\n    test_records=json.loads((ROOT/'test_records.json').read_text())\n    TEST_FEATURE_HOUR_BUDGET=1.5\n    TEST_FEATURES=pilot.encode(ROOT,PERSIST,test_records['rows'],CONFIG,'test',hour_budget=TEST_FEATURE_HOUR_BUDGET)\n    OUTPUT=pilot.export(ROOT,PERSIST,TEST_FEATURES,WEIGHTS,REPORT)\n    print('Experimental submission:',OUTPUT)\nelse:\n    print('No sufficiently supported improvement. V21 is preserved; download the report below.')\n"),
    code_cell("files.download(str(PERSIST/'validation_v30.json'))\nif OUTPUT is not None:\n    files.download(str(OUTPUT))\n")]
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(colab=dict(name='SpatialForge_v30_T4_GroundedPilot.ipynb'),accelerator='GPU',kernelspec=dict(display_name='Python 3',language='python',name='python3')),cells=cells)
    path=ROOT/'notebooks/SpatialForge_v30_T4_GroundedPilot.ipynb';path.write_text(json.dumps(notebook,indent=2))
    evidence=dict(bundle=str(OUTPUT),bytes=OUTPUT.stat().st_size,sha256=bundle_sha,notebook=str(path),manifest=manifest|{'files':f'{len(manifest["files"])} checksummed files'},t4_execution_tested=False)
    (ROOT/'reports/v30_t4_pilot_package.json').write_text(json.dumps(evidence,indent=2))
    print(json.dumps({k:v for k,v in evidence.items() if k!='manifest'},indent=2),flush=True)


if __name__=='__main__':main()
