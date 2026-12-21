"""Process-local frozen setup. Use one well per interpreter."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
import numpy as np
import torch
D=Path(__file__).resolve().parent
R=D.parent
M=R/'mseel'
S=R/'supplement'
TMP=D/'cache'
TMP.mkdir(exist_ok=True)
sys.path[:0]=[str(R.parent),str(M)]
import phase2 as p
import repro as r
read=lambda f:pd.read_csv(f,float_precision='round_trip')
def j(path):return json.loads(path.read_text())
def meter(f):
    f=f.copy()
    f['segment']=(f.well.ne(f.well.shift())|f.bit_run_start_ft.ne(f.bit_run_start_ft.shift())|f.depth_bin.diff().gt(8)).cumsum()
    f['meter']=np.floor(f.depth_m).astype(int)
    f['group']=(f.segment.ne(f.segment.shift())|f.meter.ne(f.meter.shift())).cumsum()-1
    return f
import evaluate as ev
POLICIES=['full','no_scaling','no_uncertainty','no_writeback','static_grid','sequence_unconstrained']
class Setup:
    def __init__(self,well):
        self.well=well
        d,n,info=ev.init(well)
        self.args=(d,n,info)
        self.forge=well=='16B'
        if self.forge:
            from gaia_skill import predict_and_optimize_drilling as g
            self.folder=S/well/'17'

        else:
            import train_external as t
            self.folder=t.setup('well2' if well=='well1' else 'well1')
            import agent_external as g

        p.seed_all(17)
        torch.set_num_threads(1)
        self.g=g
        self.train=r.load('train')
        self.f=meter(r.load('blind',allow_test=True).sort_values(['bit_run_start_ft','depth_bin'],ignore_index=True))
        assert set(self.f.well)=={well} and well not in set(self.train.well)
        self.features=g.FEATURES
        self.raw=self.f[self.features].to_numpy(float)
        self.m=self.f.drop_duplicates('group').copy()
        self.ids=self.m.index.to_numpy()
        self.m.reset_index(drop=True,inplace=True)
        self.x=self.raw[self.ids]
        self.diam=self.m.bit_diameter_m.to_numpy() if self.forge else np.full(len(self.m),g.DIAM)
        self.prev=self.m.segment.eq(self.m.segment.shift()).to_numpy()
        self.adj=self.prev & self.m.meter.diff().eq(1).to_numpy()
        self.full=read(self.trace(1.)) if self.trace(1.).exists() else None
        self.predictor=g.PredictionAgent(n,self.train)
        assert all(np.array_equal(a,b) for a,b in zip(n,self.predictor.normalization))
        self.predictor.models={old:[ev.get(d,n,info,new,seed) for seed in ev.SEEDS]
                               for old,new in [('PhysDrill-Transformer',ev.V3),('Sequence-only',ev.SEQ)]}
        self.predictor.hashes={z['file']:z['sha256'] for z in info.values() if z['model'] in [ev.V3,ev.SEQ]}
        self.per=g.PerceptionAgent(self.train)
        self.dec=g.DecisionAgent(self.per,self.predictor)
        self.q=read(R/'skeleton_checks/thresholds.csv').set_index('well').loc[well]
        tm=meter(self.train).drop_duplicates('group')
        tr=np.log1p(tm[self.features].to_numpy(float)[:,[0,1,5,7,6]])
        self.mu=tr.mean(0)
        self.prec=np.linalg.inv(np.cov(tr.T))
        assert np.isclose(np.percentile(self.distance(tm[self.features].to_numpy(float)),95),self.q.MD95)
    def distance(self,x):
        t=np.log1p(x[:,[0,1,5,7,6]])-self.mu
        return np.sqrt((t*(t@self.prec)).sum(1))
    def jump(self,a):
        diff=np.abs(np.diff(a[:,:2],axis=0,prepend=a[:1,:2]))
        return (diff[:,0]>self.q.wob99)|(diff[:,1]>self.q.rpm99)
    def trace(self,k):
        return TMP/f'{self.well}_{k:.2f}.csv.gz'

    def variant(self,tag):
        if tag=='full':return self.trace(1)
        if tag=='no_uncertainty':return self.trace(0)
        return TMP/f'{self.well}_{tag}.csv.gz'
