"""Retrieve the publicly released navigation checkpoint linked by its official authors."""
from pathlib import Path
import json,hashlib
import gdown

ROOT=Path(__file__).resolve().parents[1]
FOLDER='1a9yWR2iooXFAqjQHetz263--4_2FFggg'

def main():
    destination=ROOT/'.cache/model_weights/nomad.pth'
    if destination.exists():print('NoMaD checkpoint already available',destination,flush=True);return
    listing=gdown.download_folder(id=FOLDER,output=str(ROOT/'.cache/nomad_listing'),skip_download=True,quiet=True,use_cookies=False)
    assert listing,'Official public model folder could not be listed'
    candidates=[item for item in listing if 'nomad' in item.path.lower() and item.path.lower().endswith(('.pth','.pt'))]
    print('Official navigation checkpoint files',[item.path for item in listing],flush=True)
    assert len(candidates)==1, f'Expected one NoMaD checkpoint, found {len(candidates)}'
    item=candidates[0];temporary=destination.with_suffix('.download')
    assert gdown.download(id=item.id,output=str(temporary),quiet=False,use_cookies=False,resume=True)
    assert temporary.stat().st_size>10_000_000,'Downloaded file is too small to be the navigation model'
    digest=hashlib.sha256(temporary.read_bytes()).hexdigest();temporary.replace(destination)
    destination.with_suffix('.provenance.json').write_text(json.dumps(dict(source_repository='https://github.com/robodhruv/visualnav-transformer',official_folder=FOLDER,source_name=item.path,sha256=digest,bytes=destination.stat().st_size),indent=2))
    print('NoMaD public checkpoint ready',destination,'SHA256',digest,flush=True)

if __name__=='__main__':main()
