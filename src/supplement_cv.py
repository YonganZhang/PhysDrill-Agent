"""One isolated process per test well and seed. Freeze before opening test."""
import argparse
import json
from pathlib import Path
import types
import torch
import catboost
import repro as r
import phase2 as p

OUT = r.RESULTS / 'supplement'
WELLS = ['16A','56','78B','16B']
EXTRA = ('Rigid-matched','Fixed-smooth')
original_build = p.build

def build(name, normalization):
    if name not in EXTRA:
        return original_build(name, normalization)
    model = original_build('Smooth-DCDNN', normalization)
    def predict(self, x, past):
        raw = self.head(x).squeeze(1)
        gap = x[:,:2] + self.control_mean / self.control_std
        if name == 'Rigid-matched':
            return torch.relu(torch.relu(gap).prod(1)*raw).square()
        return torch.nn.functional.softplus(raw)*torch.sigmoid(gap/.3).prod(1)
    model.predict = types.MethodType(predict, model)
    return model

def split(test):
    val = WELLS[WELLS.index(test)-1]
    r.SPLIT.update(train=[w for w in WELLS if w not in (test,val)],validation=[val],blind=[test])
    r.split_audit()

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('test',choices=WELLS)
    parser.add_argument('seed',type=int,choices=r.SEEDS)
    a=parser.parse_args()
    split(a.test)
    assert torch.cuda.is_available(), 'Training requires CUDA'
    assert catboost.__version__=='1.2.10'
    d=OUT/a.test/str(a.seed)
    d.mkdir(exist_ok=True,parents=True)
    import fcntl
    lock=(d/".lock").open("w")
    fcntl.flock(lock,fcntl.LOCK_EX)
    if (d/"blind.json").exists() and (d/"phase1_dcdnn_repro.json").exists():
        print("Previously complete",a.test,a.seed)
        raise SystemExit
    r.RESULTS=d
    p.SEEDS=r.SEEDS=(a.seed,)
    p.CANDIDATES+=EXTRA
    p.build=build
    if not (d/'training_manifest.json').exists():
        r.train(argparse.Namespace(epochs=100,accelerator='gpu'))
    if not (d/'manifest.json').exists():
        p.train(d,24)
    for f in ('training_manifest.json','manifest.json'):
        m=json.loads((d/f).read_text())
        assert m['split']==r.split_audit() and m['seeds']==[a.seed]
        assert all(p.sha(d/run['file'])==run['sha256'] for run in m['runs'])
    print('DONE',a.test,a.seed)
