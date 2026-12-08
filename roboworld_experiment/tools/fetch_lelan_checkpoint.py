"""Inspect and download officially linked LeLaN policy weights."""
import argparse,json,hashlib,requests
from pathlib import Path
import gdown

ROOT=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--download',action='store_true');parser.add_argument('--huggingface',action='store_true');parser.add_argument('--inspect-new',action='store_true');args=parser.parse_args()
    if args.inspect_new:
        for repo in ['NHirose/MBRA_project_models','NHirose/omnivla-edge','NHirose/LogoNav','NHirose/AsyncVLA_release']:
            response=requests.get('https://huggingface.co/api/models/'+repo+'/tree/main',params={'recursive':'true'},timeout=30);response.raise_for_status()
            print(repo,json.dumps([dict(path=r['path'],size=r.get('size')) for r in response.json()],indent=2),flush=True)
        return
    if args.huggingface:
        response=requests.get('https://huggingface.co/api/models',params={'author':'NHirose','limit':100},timeout=30);response.raise_for_status();models=response.json()
        for item in models:print(item.get('id'),flush=True)
        response=requests.get('https://huggingface.co/api/models/NHirose/omnivla-original/tree/main',params={'recursive':'true'},timeout=30);response.raise_for_status()
        print(json.dumps([dict(path=r['path'],size=r.get('size')) for r in response.json()],indent=2),flush=True);return
    folder='https://drive.google.com/drive/folders/19yJcSJvGmpGlo0X-0owQKrrkPFmPKVt8'
    files=gdown.download_folder(url=folder,skip_download=True,quiet=True,use_cookies=False)
    rows=[dict(id=f.id,name=f.path) for f in files];print(json.dumps(rows,indent=2),flush=True)
    if not args.download:return
    choices=[r for r in rows if Path(r['name']).name=='wo_col_loss_wo_temp.pth'];assert len(choices)==1
    row=choices[0];destination=ROOT/'.cache/model_weights/lelan_wo_col_loss_wo_temp.pth'
    if not destination.exists():
        temporary=destination.with_suffix('.download');assert gdown.download(id=row['id'],output=str(temporary),quiet=False,use_cookies=False);temporary.replace(destination)
    provenance=dict(repository='https://github.com/NHirose/learning-language-navigation',official_folder=folder,drive_id=row['id'],sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    destination.with_suffix('.provenance.json').write_text(json.dumps(provenance,indent=2));print(provenance,flush=True)
if __name__=='__main__':main()
