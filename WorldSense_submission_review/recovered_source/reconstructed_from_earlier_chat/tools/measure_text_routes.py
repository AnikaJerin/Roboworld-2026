"""CPU BM25 route retrieval experiment, measured before any Colab recommendation."""
import array
import collections
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import time
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('route_audit',ROOT/'tools/audit_v11_cached_routes.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
STOP={'the','a','an','and','to','of','on','at','in','is','with','you','your','as','by','that','this','it','be','for','from','are','will','should','then','until'}


def terms(text):
    words=[w for w in re.findall(r'[a-z]+|\d+(?:\.\d+)?',text.lower()) if w not in STOP]
    return words+['@'+a+'_'+b for a,b in zip(words,words[1:])]


def turn_signature(text):
    return tuple(re.findall(r'\b(?:turn|veer|bear|take|make|curve|swing|rotate|pivot)(?:\W+\w+){0,4}?\W+(left|right|around)\b',text.lower()))


def read_compact(split):
    records={}
    for path in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts'/split).glob('*.zip')):
        with zipfile.ZipFile(path) as archive:
            manifest=json.loads(archive.read('_manifest.json'))
            for entry in manifest['parts']:
                row=records.setdefault(entry['parent'],{})
                if entry['name']=='0.jpg':row['image_hash']=entry['sha256']
                elif entry['name']=='traj_data.pkl':
                    raw=archive.read(entry['key']);assert hashlib.sha256(raw).hexdigest()==entry['sha256']
                    row['meta']=audit.RestrictedNumpy(io.BytesIO(raw)).load()
    result=[]
    for parent,row in sorted(records.items()):
        if 'meta' not in row or 'image_hash' not in row:continue
        m=row['meta'];actions=audit.local_actions(m)
        result.append(dict(id=parent.rsplit('/',1)[-1],image_hash=row['image_hash'],instruction=m['instruction'].strip(),actions=actions.tolist()))
    return result


class BM25:
    def __init__(self,rows):
        postings={};lengths=[]
        for i,row in enumerate(rows):
            counts=collections.Counter(terms(row['instruction']));lengths.append(sum(counts.values()))
            for word,tf in counts.items():
                if word not in postings:postings[word]=(array.array('I'),array.array('f'))
                postings[word][0].append(i);postings[word][1].append(tf)
        lengths=np.asarray(lengths,dtype=np.float32);average=lengths.mean();n=len(rows)
        self.postings={};self.n=n
        for word,(ids,tf) in postings.items():
            ids=np.frombuffer(ids,dtype=np.uint32);tf=np.frombuffer(tf,dtype=np.float32)
            idf=math.log1p((n-len(ids)+.5)/(len(ids)+.5))
            weight=idf*tf*2.2/(tf+1.2*(.25+.75*lengths[ids]/average))
            self.postings[word]=(ids,weight)
        self.signatures=[turn_signature(r['instruction']) for r in rows]
    def rank(self,row,excluded):
        score=np.zeros(self.n,dtype=np.float32)
        for term in set(terms(row['instruction'])):
            if term in self.postings:
                ids,weight=self.postings[term];score[ids]+=weight
        score[excluded]=-1
        ids=np.argpartition(score,-min(128,len(score)))[-128:]
        ids=ids[np.argsort(score[ids])[::-1]]
        return ids,score[ids]


def coherent(routes):
    routes=np.stack(routes)
    span=max(.25,float(np.linalg.norm(routes[:,:,:2],axis=-1).max(-1).mean()))
    error=np.linalg.norm(routes[:,None,:,:2]-routes[None,:,:,:2],axis=-1).mean(-1)/span
    angles=routes[:,None,:,2]-routes[None,:,:,2]
    error+=.1*np.abs(np.arctan2(np.sin(angles),np.cos(angles))).mean(-1)
    return int(error.mean(-1).argmin())


def evaluate(task):
    row,predictions=task
    return {name:audit.episode_metrics(p,n,row) for name,(p,n) in predictions.items()}


def main():
    started=time.monotonic()
    train=read_compact('train');seen=read_compact('val_seen')
    assert len(train)==86439 and len(seen)==10806
    print('Loaded all training/seen inputs:',len(train),len(seen),flush=True)
    groups=sorted({r['image_hash'] for r in seen},key=lambda h:hashlib.sha256(('v14-cpu-probe:'+h).encode()).hexdigest())[:128]
    selected=set(groups);probe=[r for r in seen if r['image_hash'] in selected]
    index=BM25(train);print('BM25 terms:',len(index.postings),'seconds:',round(time.monotonic()-started,1),flush=True)
    route_cache={};exclusions={h:np.array([i for i,r in enumerate(train) if r['image_hash']==h],dtype=np.int64) for h in selected}
    def route(i):
        if i not in route_cache:route_cache[i]=audit.targets(train[i]['actions'])
        return route_cache[i]
    tasks=[]
    for qi,row in enumerate(probe):
        ids,scores=index.rank(row,exclusions[row['image_hash']]);predictions={}
        i=int(ids[0]);predictions['bm25_top1']=(route(i),len(train[i]['actions']))
        signature=turn_signature(row['instruction'])
        reranked=sorted(zip(ids,scores),key=lambda x:float(x[1])*(1 if not signature or index.signatures[x[0]]==signature else .65),reverse=True)
        unique=[];seen_routes=set()
        for i,_ in reranked:
            key=hashlib.sha256(train[i]['image_hash'].encode()+np.asarray(train[i]['actions'],dtype=np.float32).tobytes()).hexdigest()
            if key in seen_routes:continue
            seen_routes.add(key);unique.append(int(i))
            if len(unique)==5:break
        i=unique[0];predictions['turn_top1']=(route(i),len(train[i]['actions']))
        i=unique[coherent([route(i) for i in unique])];predictions['turn_medoid5']=(route(i),len(train[i]['actions']))
        value=np.mean([route(i) for i in unique],axis=0)
        value[:,2]=np.unwrap(np.arctan2(np.mean([np.sin(route(i)[:,2]) for i in unique],axis=0),np.mean([np.cos(route(i)[:,2]) for i in unique],axis=0)))
        predictions['turn_mean5']=(value,int(np.rint(np.mean([len(train[i]['actions']) for i in unique]))))
        tasks.append((row,predictions))
        if (qi+1)%96==0:print('Retrieved',qi+1,'queries; seconds',round(time.monotonic()-started,1),flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:scores=list(pool.map(evaluate,tasks,chunksize=8))
    tuning=set(groups[:64]);result={}
    for fold in ['tuning','confirmation']:
        use=[i for i,(r,_) in enumerate(tasks) if (r['image_hash'] in tuning)==(fold=='tuning')]
        result[fold]={name:float(np.mean([scores[i][name][0] for i in use])) for name in scores[0]}
    chosen=max(result['tuning'],key=result['tuning'].get)
    report=dict(algorithm='CPU BM25 lexical/turn route retrieval',training_rows=len(train),probe_episodes=len(probe),image_groups=len(groups),seconds=time.monotonic()-started,chosen_on_tuning=chosen,scores=result,limitations='Seen-only pilot. Reference targets are used only for evaluation. Matching train images are excluded. No v9 validation predictions available for a paired v9 comparison. No hidden-test or 60-point claim.')
    (ROOT/'reports/cpu_text_route_probe.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
