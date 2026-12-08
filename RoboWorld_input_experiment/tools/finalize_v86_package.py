"""Refresh task-owned V86 code/QA and keep notebook and bundle checksums aligned."""
import ast,hashlib,json,re,shutil,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    dest=ROOT/'.cache/v86_portable';output=ROOT/'SpatialForge_v86_FullSpatial_T4.zip'
    for p in (ROOT/'spatialforge_v86').glob('*.py'):
        ast.parse(p.read_text());shutil.copy2(p,dest/'spatialforge_v86'/p.name)
    (dest/'qa').mkdir(exist_ok=True);shutil.copy2(ROOT/'reports/v86_local_qa.json',dest/'qa/local_qa.json')
    qa=json.loads((dest/'qa/local_qa.json').read_text());assert qa['passed'] and not qa['cuda_tested']
    manifest=json.loads((dest/'manifest.json').read_text());manifest['local_validation']=qa
    manifest['files']={str(p.relative_to(dest)):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(dest.rglob('*')) if p.is_file() and p.name!='manifest.json' and '__pycache__' not in p.parts}
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
    staged=output.with_suffix('.upload')
    with zipfile.ZipFile(staged,'w') as z:
        for p in sorted(dest.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                method=zipfile.ZIP_STORED if p.suffix in ['.jpg','.npz','.zip'] else zipfile.ZIP_DEFLATED
                z.write(p,str(p.relative_to(dest)),compress_type=method,compresslevel=None if method==zipfile.ZIP_STORED else 3)
    with zipfile.ZipFile(staged) as z:
        assert z.testzip() is None
        for name,expected in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==expected,name
    staged.replace(output);expected=hashlib.sha256(output.read_bytes()).hexdigest()
    notebook=ROOT/'notebooks/SpatialForge_v86_FullSpatial_T4.ipynb';nb=json.loads(notebook.read_text())
    for i,cell in enumerate(nb['cells']):
        cell['id']=f'v86-{i:02d}'
        if cell['cell_type']=='code':
            source=''.join(cell['source']);source=re.sub(r"EXPECTED_SHA='[0-9a-f]{64}'",f"EXPECTED_SHA={expected!r}",source)
            if "TOKENIZERS_PARALLELISM" not in source and "HF_HUB_DISABLE_XET" in source:
                source=source.replace("os.environ['HF_HUB_DISABLE_XET']='1'", "os.environ['HF_HUB_DISABLE_XET']='1'\nos.environ['TOKENIZERS_PARALLELISM']='false'")
            ast.parse('\n'.join(line for line in source.splitlines() if not line.startswith('!')))
            cell['source']=source.splitlines(keepends=True)
    notebook.write_text(json.dumps(nb,indent=1))
    report=json.loads((ROOT/'reports/v86_full_spatial_package.json').read_text())
    report.update(sha256=expected,bytes=output.stat().st_size,manifest=manifest,local_qa=qa,finalized_after_qa=True)
    (ROOT/'reports/v86_full_spatial_package.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(bundle=str(output),bytes=output.stat().st_size,sha256=expected,
                         notebook=str(notebook),files=len(manifest['files'])+1,cuda_tested=False),indent=2))


if __name__=='__main__':main()
