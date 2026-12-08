"""Refresh the unshared V57 draft after QA without rebuilding feature inputs."""
import ast
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    stage = ROOT / '.cache/v57_portable'
    for source in (ROOT / 'spatialforge_v57').glob('*.py'):
        ast.parse(source.read_text())
        shutil.copyfile(source, stage / 'spatialforge_v57' / source.name)
    qa = stage / 'qa'
    qa.mkdir(exist_ok=True)
    for name in ['v57_joint_model_qa.json', 'v57_identity_pipeline_qa.json']:
        shutil.copyfile(ROOT / 'reports' / name, qa / name)
    manifest = json.loads((stage / 'manifest.json').read_text())
    manifest['version'] = 'v57-joint-lora-2'
    manifest['files'] = {str(p.relative_to(stage)): sha(p) for p in sorted(stage.rglob('*'))
                         if p.is_file() and p.name != 'manifest.json'}
    (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    output = ROOT / 'SpatialForge_v57_JointLoRA_T4.zip'
    temporary = output.with_suffix('.building')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for path in sorted(stage.rglob('*')):
            if path.is_file():
                z.write(path, str(path.relative_to(stage)))
    with zipfile.ZipFile(temporary) as z:
        assert z.testzip() is None
    temporary.replace(output)
    digest = sha(output)
    notebook = ROOT / 'notebooks/SpatialForge_v57_JointLoRA_FreshDrive.ipynb'
    nb = json.loads(notebook.read_text())
    for cell in nb['cells']:
        text = ''.join(cell['source'])
        if 'EXPECTED_SHA=' in text:
            lines = text.splitlines(keepends=True)
            text = ''.join(f"EXPECTED_SHA={digest!r}\n" if line.startswith('EXPECTED_SHA=') else line for line in lines)
        if cell['cell_type'] == 'markdown' and text.startswith('# V57'):
            text += '\n\nCheckpoints are saved every 256 examples at optimizer boundaries, with an image-held check every 1,024 examples. Two checks more than 0.5 utility points below the initial policy stop training early. Public-model downloads need no HF token. The quantized CUDA execution is not locally tested; the notebook checks both visual and language gradients before sustained training.\n'
        cell['source'] = text.splitlines(keepends=True)
        if cell['cell_type'] == 'code' and '!pip' not in text:
            ast.parse(text)
    notebook.write_text(json.dumps(nb, indent=1))
    report = dict(bundle=str(output), sha256=digest, size_bytes=output.stat().st_size,
                  notebook=str(notebook), manifest=manifest, t4_measured=False)
    (ROOT / 'reports/v57_joint_lora_package.json').write_text(json.dumps(report, indent=2))
    assert sha(ROOT / 'submission_v54_highres_vehicle_experimental.zip') == manifest['incumbent_sha256']
    print(json.dumps({k: v for k, v in report.items() if k != 'manifest'}, indent=2))

if __name__ == '__main__':
    main()
