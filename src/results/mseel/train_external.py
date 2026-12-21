"""Two independent external folds. Run one job per source well."""
import sys,json,argparse
from prepare_external import ROOT,D,FEATURES,HASH,sha,write
sys.path.insert(0,str(ROOT))
import pandas as pd
import torch,catboost
from supplement_cv import p,r,build,EXTRA
SEEDS=(17,41,73)
NAMES=p.CANDIDATES+EXTRA
def load(part,*,allow_test=False):
    if part=='blind' and not allow_test:
        raise PermissionError
    name,=r.SPLIT[part]
    f=pd.read_parquet(D/(name+'.parquet'))
    assert set(f.well)=={name.split('_')[0]} and f.depth_ft.is_monotonic_increasing and not f.depth_ft.duplicated().any()
    return f
def setup(source):
    target=next(w for w in HASH if w!=source)
    r.DATA=p.DATA=D
    r.FEATURES=p.FEATURES=FEATURES
    r.SPLIT.update(train=[source+'_train'],validation=[source+'_val'],blind=[target])
    p.load=r.load=load
    p.build=build
    p.CANDIDATES=NAMES
    r.SEEDS=p.SEEDS=SEEDS
    assert set(load('train').well)==set(load('validation').well)=={source}
    assert load('train').depth_bin.max()+128<load('validation').depth_bin.min()
    assert target!=source
    return D/target
def run(source):
    folder=setup(source)
    assert torch.cuda.is_available(), 'Training requires CUDA'
    folder.mkdir(exist_ok=True)
    r.RESULTS=folder
    if not (folder/'training_manifest.json').exists():
        r.train(argparse.Namespace(epochs=100,accelerator='gpu'))
    if not (folder/'manifest.json').exists():
        p.train(folder,24)
    for file in ('training_manifest.json','manifest.json'):
        m=json.loads((folder/file).read_text())
        assert m['split']==r.split_audit() and m['features']==FEATURES and m['seeds']==list(SEEDS)
        assert all(sha(folder/z['file'])==z['sha256'] for z in m['runs'])
    print('DONE',source,folder.name)
if __name__=='__main__':
    run(sys.argv[1])
