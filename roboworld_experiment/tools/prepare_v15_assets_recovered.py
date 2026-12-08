import json,pickle,shutil,textwrap
from pathlib import Path
import numpy as np
from sklearn.decomposition import TruncatedSVD
from tools.probe_combined_walking_calibration import main as combined
from tools.probe_route_modes import ROOT,c
from tools.dino_route_features import load_dino_images

def main():
    out=ROOT/'spatialforge_v15/assets';out.mkdir(parents=True,exist_ok=True)
    rows,paths,counts,tune,audit=combined(return_routes=True)
    def residual(file):
        with np.load(file) as d:
            index={x:i for i,x in enumerate(d['ids'])}
            return d['residual'][[index[r['id']] for r in rows]]
    old=residual('/tmp/spatialforge-corrector-public.npz')
    word=residual('/tmp/spatialforge-word-grounded-public.npz')
    paths+=np.pad(.375*word-.1875*old,((0,0),(1,0),(0,0)))*[2.7,2.7,2]
    baseline=[c.decode(p,int(n)).tolist() for p,n in zip(paths,counts)]
    (out/'validation_baseline.json').write_text(json.dumps(dict(rows=rows,actions=baseline,tune=tune.tolist(),audit=audit.tolist())))
    full=c.records_from_metadata('/tmp/validation_seen.pt','validation_seen')
    groups=sorted({r['group'] for r in full},key=lambda g:c.digest(('grounded-modes:'+g).encode()))[:512]
    full=[r for r in full if r['group'] in groups]
    vi=load_dino_images('val_seen',{r['id'] for r in full},ROOT,grid=4)
    ti=load_dino_images('train',{r['id'] for r in c.records_from_metadata('/tmp/training.pt','training')},ROOT,grid=4,cache_path='/tmp/spatialforge-dino-grid4-train.npz')
    exclude={h for h,_ in vi.values()}
    training=[r for r in c.records_from_metadata('/tmp/training.pt','training') if ti[r['id']][0] not in exclude]
    with open('/tmp/domain_route_bundle.pkl','rb') as f:bundle=pickle.load(f)
    vec,model=bundle[:2]
    svd=TruncatedSVD(128,random_state=23)
    x=svd.fit_transform(vec.transform(r['instruction'] for r in training))
    with (out/'preprocessing.pkl').open('wb') as f:pickle.dump(dict(vectorizer=vec,base=model,svd=svd,scale=x.std(0).clip(.02),excluded_hashes=exclude),f)
    for src,name in [('/tmp/spatialforge-word-grounded-corrector.pt','word.pt'),('/tmp/spatialforge-minilm/tokenizer.json','tokenizer.json'),('/tmp/spatialforge-dino-model.safetensors','dino.safetensors'),('/tmp/spatialforge-dino-config.json','dino_config.json')]:
        shutil.copyfile(src,out/name)
    shutil.copyfile(ROOT/'submission_word_grounded_combined_experimental.zip',out/'baseline.zip')
    s=(ROOT/'tools/probe_word_grounded_corrector.py').read_text()
    cls=textwrap.dedent(s[s.index('    class Corrector(nn.Module):'):s.index('    net=Corrector()')])
    cls=cls.replace("weights=load_file('/tmp/spatialforge-minilm/model.safetensors')['embeddings.word_embeddings.weight']","weights=torch.zeros(30522,384)")
    (ROOT/'spatialforge_v15/head.py').write_text('import torch\nfrom torch import nn\n'+cls)
    print('Assets ready',out)
if __name__=='__main__':main()
