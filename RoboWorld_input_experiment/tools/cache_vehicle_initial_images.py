"""Stream released vehicle data, retaining only initial RGB; resume at TAR boundaries."""
import json,math,time,tarfile,zipfile,argparse
from pathlib import Path
import requests
from tools.prepare_mobileclip_navigation import ROOT,c

REVISION='ecf02ef425398b3cf5bd76a729fae1edd928ed98'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--inspect',action='store_true');args=parser.parse_args()
    folder=ROOT/'SpatialForge_v11_fresh/raw_parts/val_unseen';folder.mkdir(parents=True,exist_ok=True)
    state_path=folder/'initial_scan_state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else dict(offset=0,shards=0,done=False)
    expected={r['id'] for r in c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen')}
    seen=set()
    for path in folder.glob('initial_*.zip'):
        with zipfile.ZipFile(path) as z:seen.update(p['parent'].rsplit('/',1)[-1] for p in json.loads(z.read('_manifest.json'))['parts'])
    if state['done']:assert seen==expected;print('Vehicle initial RGB cache complete',len(seen),flush=True);return
    base=state['offset'];headers={'Accept-Encoding':'identity'}
    if base:headers['Range']=f'bytes={base}-'
    url=f'https://huggingface.co/datasets/fly1113/LCVN/resolve/{REVISION}/val_unseen.tar'
    if args.inspect:
        response=requests.get(url,headers={'Range':'bytes=0-1048575','Accept-Encoding':'identity'},stream=True,timeout=(30,60));response.raise_for_status()
        print('Archive response',response.status_code,response.headers.get('Content-Length'),response.headers.get('Content-Range'),'expected sample',next(iter(expected)),flush=True)
        with tarfile.open(fileobj=response.raw,mode='r|') as archive:
            for i,member in enumerate(archive):
                print('Archive member',repr(member.name),'size',member.size,'type',member.type,flush=True)
                if i>=1:break
        response.close();return
    response=requests.get(url,headers=headers,stream=True,timeout=(30,120));response.raise_for_status()
    if base:assert response.status_code==206 and response.headers['Content-Range'].startswith(f'bytes {base}-'),'Server did not honor exact TAR resume offset'
    pending=[];blobs={};started=time.monotonic();last_offset=base
    def save(offset,done=False):
        if pending:
            destination=folder/f'initial_{state["shards"]:05d}.zip';temporary=destination.with_suffix('.tmp')
            with zipfile.ZipFile(temporary,'w',zipfile.ZIP_STORED) as z:
                z.writestr('_manifest.json',json.dumps(dict(parts=pending)))
                for key,blob in blobs.items():z.writestr(key,blob)
            temporary.replace(destination);state['shards']+=1
        pending.clear();blobs.clear();state.update(offset=offset,done=done,episodes=len(seen),revision=REVISION);c.atomic_json(state_path,state)
        print('Vehicle initial RGBs',len(seen),'/',len(expected),'archive offset GB',round(offset/1e9,2),'seconds',round(time.monotonic()-started,1),flush=True)
    try:
        with tarfile.open(fileobj=response.raw,mode='r|',bufsize=1024*1024) as archive:
            for member in archive:
                archive.members=[]
                path=Path(member.name);rid=path.parent.name
                is_initial=path.suffix.lower() in ('.jpg','.jpeg') and path.stem.isdigit() and int(path.stem)==0
                if not member.isfile() or not is_initial or rid not in expected or rid in seen:continue
                blob=archive.extractfile(member).read();h=c.digest(blob);key='images/'+h+'.jpg';blobs[key]=blob
                pending.append(dict(parent='val_unseen/'+rid,name='0.jpg',source_name=path.name,key=key,sha256=h));seen.add(rid)
                if len(seen)==1:print('Time-zero image found',rid,path.name,flush=True)
                last_offset=base+member.offset_data+math.ceil(member.size/512)*512
                if len(pending)>=128:
                    save(last_offset)
                    print('Initial seed saved for range-search checks.',flush=True);break
                if seen==expected:save(last_offset,True);break
            else:
                assert seen==expected,f'Incomplete initial image set: {len(seen)}/{len(expected)}';save(last_offset,True)
    except BaseException:
        if pending:save(last_offset)
        raise
    finally:response.close()

if __name__=='__main__':main()
