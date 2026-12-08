"""Sparse parallel TAR search: fetch time-zero images instead of streaming future video."""
import json,tarfile,threading,time,zipfile,math
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import requests
from tools.prepare_mobileclip_navigation import ROOT,c

REVISION='ecf02ef425398b3cf5bd76a729fae1edd928ed98'
TOTAL=20311838720
WINDOW=262144

def main():
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');order={r['id']:i for i,r in enumerate(rows)}
    groups={}
    for r in rows:groups.setdefault(r['group'],[]).append(r['id'])
    folder=ROOT/'SpatialForge_v11_fresh/raw_parts/val_unseen';folder.mkdir(parents=True,exist_ok=True)
    known={};location={};encountered=[];sequential_known={}
    for path in sorted(folder.glob('initial_*.zip')):
        with zipfile.ZipFile(path) as z:
            for part in json.loads(z.read('_manifest.json'))['parts']:
                rid=part['parent'].rsplit('/',1)[-1]
                assert rid not in known or known[rid]==part['sha256'],'Conflicting initial image cache entries'
                known[rid]=part['sha256'];location[rid]=(path,part['key'])
                if not path.name.startswith('initial_range_'):encountered.append(rid);sequential_known[rid]=part['sha256']
    # Verify the ordering premise on the existing sequential sample, before sparse search.
    if encountered:assert [order[r] for r in encountered]==sorted(order[r] for r in encountered),'Archive is not ordered as metadata; sparse binary search is unsafe'
    aliases_verified=0
    for members in groups.values():
        found=[known[r] for r in members if r in known]
        assert len(set(found))<=1,'Instruction variants have different initial RGBs; cannot alias images'
        if sum(r in sequential_known for r in members)>1:aliases_verified+=1
    assert aliases_verified>=8,'Need sequential evidence that instruction styles share time-zero RGB'
    complete={g for g,rs in groups.items() if all(r in known for r in rs)}
    targets=[(order[rs[0]],g) for g,rs in groups.items() if g not in complete]
    local=threading.local();counter=[0];started=time.monotonic();pending=[];blobs={};part_number=1+max([int(p.stem.rsplit('_',1)[1]) for p in folder.glob('initial_range_*.zip')],default=-1)
    resolver=f'https://huggingface.co/datasets/fly1113/LCVN/resolve/{REVISION}/val_unseen.tar'
    handshake=requests.get(resolver,headers={'Range':'bytes=0-511','Accept-Encoding':'identity'},timeout=(30,60),stream=True);handshake.raise_for_status()
    assert handshake.status_code==206 and handshake.headers['Content-Range'].endswith('/'+str(TOTAL));direct=handshake.url;handshake.close()
    def fetch(start,end):
        if not hasattr(local,'session'):local.session=requests.Session()
        for attempt in range(3):
            response=local.session.get(direct if attempt==0 else resolver,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},timeout=(30,60),stream=True)
            if response.status_code==206 and response.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                blob=response.content;response.close();assert len(blob)==end-start+1;return blob
            response.close()
        raise RuntimeError('Remote server did not honor verified sparse byte range')
    def probe(node,force_lo=False):
        lo,hi,items,lower,upper=node
        start=lo if force_lo or hi-lo<=2*WINDOW else ((lo+hi)//1024)*512
        for width in [WINDOW,2*WINDOW,4*WINDOW,8*WINDOW]:
            end=min(TOTAL-1,start+width-1);blob=fetch(start,end);headers=[]
            for at in range(0,len(blob)-511,512):
                block=blob[at:at+512]
                if block[257:262]!=b'ustar':continue
                try:member=tarfile.TarInfo.frombuf(block,'utf-8','surrogateescape')
                except (tarfile.HeaderError,ValueError):continue
                path=Path(member.name);rid=path.parent.name
                if not member.isfile() or rid not in order:continue
                headers.append((start+at,rid,path.name,member.size))
            if headers:
                if not any(lo<=h[0]<hi for h in headers):
                    if not force_lo:return probe(node,True)
                    continue
                images={}
                for offset,rid,name,size in headers:
                    path=Path(name)
                    if rid.rsplit('_',1)[0] in complete or path.suffix.lower() not in ('.jpg','.jpeg') or not path.stem.isdigit() or int(path.stem)!=0:continue
                    begin=offset+512;finish=begin+size
                    available=blob[begin-start:min(finish-start,len(blob))]
                    if len(available)<size:available+=fetch(begin+len(available),finish-1)
                    assert len(available)==size;images[offset]=available
                return node,start,blob,headers,images
        raise RuntimeError(f'No valid TAR header near verified interval {lo}:{hi}')
    def save():
        nonlocal part_number
        if not pending:return
        path=folder/f'initial_range_{part_number:05d}.zip'
        while path.exists():part_number+=1;path=folder/f'initial_range_{part_number:05d}.zip'
        temporary=path.with_suffix('.tmp')
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_STORED) as z:
            z.writestr('_manifest.json',json.dumps(dict(parts=pending)))
            for key,blob in blobs.items():z.writestr(key,blob)
        temporary.replace(path);part_number+=1;pending.clear();blobs.clear()
        print('Sparse vehicle RGBs',len(complete),'/',len(groups),'physical routes; probes',counter[0],'seconds',round(time.monotonic()-started,1),flush=True)
    # Complete partially cached instruction groups using their verified shared initial image.
    for group,rs in groups.items():
        present=[r for r in rs if r in known]
        if present and group not in complete:
            source=present[0];path,key=location[source]
            with zipfile.ZipFile(path) as z:blob=z.read(key)
            h=c.digest(blob);key='images/'+h+'.jpg';blobs[key]=blob
            for rid in rs:
                if rid not in known:pending.append(dict(parent='val_unseen/'+rid,name='0.jpg',source_name='0000.jpg',source_episode=source,key=key,sha256=h));known[rid]=h
            complete.add(group)
    save();queue=[(0,TOTAL,targets,-1,len(rows))];futures={}
    try:
        with ThreadPoolExecutor(max_workers=24) as pool:
            while queue or futures:
                while queue and len(futures)<24:
                    lo,hi,items,lower,upper=queue.pop();items=[v for v in items if v[1] not in complete]
                    if not items:continue
                    assert 0<=lo<hi<=TOTAL,(lo,hi,items[:1]);node=(lo,hi,items,lower,upper);futures[pool.submit(probe,node)]=node
                if not futures:continue
                done,_=wait(futures,return_when=FIRST_COMPLETED)
                for future in done:
                    futures.pop(future);node,start,blob,headers,images=future.result();counter[0]+=1;lo,hi,items,lower,upper=node
                    items=[v for v in items if v[1] not in complete]
                    if not items:continue
                    if counter[0]>25000:raise RuntimeError('Sparse search exceeded its request budget')
                    valid=[h for h in headers if lo<=h[0]<hi]
                    assert valid,'No progress within TAR interval'
                    assert all(lower<=order[rid]<=upper for _,rid,_,_ in valid),'Archive ordering premise failed; refusing an invalid search'
                    for offset,rid,name,size in headers:
                        path=Path(name);group=rid.rsplit('_',1)[0]
                        if group in complete or path.suffix.lower() not in ('.jpg','.jpeg') or not path.stem.isdigit() or int(path.stem)!=0:continue
                        image=images[offset]
                        h=c.digest(image);key='images/'+h+'.jpg';blobs[key]=image
                        for alias in groups[group]:pending.append(dict(parent='val_unseen/'+alias,name='0.jpg',source_name=name,source_episode=rid,key=key,sha256=h));known[alias]=h
                        complete.add(group)
                    if len(pending)>=48:save()
                    pivot=valid[0];offset,rid,_,size=pivot;index=order[rid];remaining=[v for v in items if v[1] not in complete]
                    left=[v for v in remaining if v[0]<=index];right=[v for v in remaining if v[0]>index]
                    if left:
                        assert offset>lo,'Target first frame absent from a closed TAR interval'
                        queue.append((lo,offset,left,lower,index))
                    if right:queue.append((offset+512+math.ceil(size/512)*512,hi,right,index,upper))
                if counter[0]%128==0:print('Sparse search progress',len(complete),'/',len(groups),'probes',counter[0],flush=True)
        save();assert len(complete)==len(groups) and set(known)==set(order)
        state_path=folder/'initial_scan_state.json';state=json.loads(state_path.read_text()) if state_path.exists() else {}
        state.update(done=True,episodes=len(order),method='validated sparse TAR range search',revision=REVISION);c.atomic_json(state_path,state)
        c.atomic_json(ROOT/'reports/vehicle_image_recovery.json',dict(episodes=len(order),physical_images=len(groups),sequential_alias_checks=aliases_verified,probes=counter[0],seconds=time.monotonic()-started,method=state['method']))
        print('Vehicle initial images recovered',len(order),flush=True)
    finally:save()

if __name__=='__main__':main()
