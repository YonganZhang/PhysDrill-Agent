"""Isolated, fold-local definitions. No test loading in the training driver."""
import sys,json,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
D=Path(__file__).resolve().parent
R=D.parent
ROOT=R.parent
M=R/'mseel'
sys.path[:0]=[str(ROOT),str(M)]
import phase2 as p
import repro as r
import supplement_cv as cv
WELLS=['16B','well1','well2','16A','56','78B']
SEEDS=[17,41,73]
V2='PhysDrill-v2'
SEQ='Unconstrained-Sequence'
STATIC='Static-Structured'
DEEP=[V2,STATIC,SEQ,'BiLSTM','TCN','PatchTST']
TREE=['RF','XGBoost','LightGBM']
OLD=['CatBoost','DNN','DCDNN','Smooth-DCDNN','PhysDrill-Transformer']
# loss, slope multiplier, adaptive gate, bounded standardization, L2
CONFIGS=[('huber',.18,True,False,.001),('mse',.18,True,False,.001),
         ('huber',.05,False,True,.005),('mse',.05,False,True,.005)]
EPOCHS=24
j=lambda f:json.loads(f.read_text())
write=r.write_json
sha=p.sha
def setup(w):
    if w.startswith('well'):
        import train_external as t
        t.setup('well1' if w=='well2' else 'well2')
    else:
        assert r.DATA==ROOT/'data'
        cv.split(w)
    assert r.SPLIT['blind']==[w]
    assert w not in set(r.load('train').well)|set(r.load('validation').well)
    d=D/w
    d.mkdir(exist_ok=True)
    return d
def olddir(w,s):
    return M/w if w.startswith('well') else R/'supplement'/w/str(s)
def prior(w,s,name):
    d=olddir(w,s)
    src=j(d/('training_manifest.json' if name in ['DNN','DCDNN'] else 'manifest.json'))
    assert src['features']==r.FEATURES and src['split']==r.split_audit()
    for k in ['train_data_sha256','validation_data_sha256','dev_data_sha256']:
        for key,h in src.get(k,{}).items():assert sha(r.DATA/(key+'.parquet'))==h
    run=next(b for b in src['runs'] if b['seed']==s and b['model']==name)
    path=d/run['file']
    assert sha(path)==run['sha256']
    return path,src,run
def build_normalization(m):
    a,b,c=m['normalization']
    return np.array(a,dtype='float32'),np.array(b,dtype='float32'),c
class CausalBlock(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.net=nn.Sequential(nn.ConstantPad1d((2*k,0),0),nn.Conv1d(24,24,3,dilation=k),nn.GELU(),nn.Conv1d(24,24,1))
    def forward(self,x):return x+self.net(x)
class Network(nn.Module):
    def __init__(self,name,norm,cfg):
        super().__init__()
        self.name=name
        self.constrained=False
        self.cfg=cfg
        self.register_buffer('offset',torch.as_tensor(norm[0][:2]/norm[1][:2]))
        size=32
        if name==STATIC:size=0
        if name in [V2,SEQ]:self.encoder=p.PatchEncoder()
        if name=='BiLSTM':
            self.lstm=nn.LSTM(9,16,batch_first=True,bidirectional=True)
        if name=='TCN':
            self.tcn=nn.Sequential(nn.Conv1d(9,24,1),*[CausalBlock(2**i) for i in range(6)])
            size=24
        if name=='PatchTST':
            self.embed=nn.Linear(8,16)
            self.pos=nn.Parameter(torch.zeros(1,16,16))
            self.layer=nn.TransformerEncoderLayer(16,4,32,dropout=0,activation='gelu',batch_first=True,norm_first=True)
            self.pool=nn.Linear(16*16,4)
        self.structured=name in [V2,STATIC]
        self.head=nn.Sequential(nn.Linear((5 if self.structured else 8)+size,96),nn.GELU(),
              nn.Linear(96,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,6 if self.structured else 1))
    def limit(self,x):
        return 4*torch.tanh(x/4) if CONFIGS[self.cfg][3] else x
    def encode(self,h,v):
        if self.name==STATIC:return None
        h=self.limit(h)
        if self.name in [V2,SEQ]:return self.encoder(h,v)
        if self.name=='PatchTST':
            # Shared univariate patch embedding and attention across independent channels.
            z=self.embed(h.transpose(1,2).reshape(-1,16,8))+self.pos
            mask=~v.reshape(-1,16,8).any(2)
            mask[:,-1]=False
            z=self.layer(z,src_key_padding_mask=mask.repeat_interleave(8,0))
            return self.pool(z.flatten(1)).reshape(-1,32)
        x=torch.cat([h,v.unsqueeze(-1)],2)
        if self.name=='TCN':return self.tcn(x.transpose(1,2))[:,:,-1]
        _,(last,_)=self.lstm(x)
        return last.transpose(0,1).reshape(len(h),32)
    def predict(self,x,past):
        u=self.limit(x)
        z=u[:,3:] if self.structured else u
        out=self.head(z if past is None else torch.cat([z,past],1))
        if not self.structured:return out[:,0]
        _,factor,gate,_,_=CONFIGS[self.cfg]
        slope=F.softplus(out[:,1:4])*factor
        val=out[:,0]+(slope[:,:2]*u[:,:2]).sum(1)-slope[:,2]*u[:,2]
        pos=F.softplus(val)+1e-5
        if gate:
            threshold=.08*self.offset*out[:,4:].sigmoid()
            pos=pos*torch.sigmoid((x[:,:2]+self.offset-threshold)/.16).prod(1)
        return pos
def score(net,data,norm):
    net.eval()
    x,y,h,v=p.tensor_rows(data,'cpu')
    pred=[];grad=[]
    for ix in torch.arange(len(x)).split(512):
        with torch.no_grad(): enc=net.encode(x[h[ix]]*v[ix].unsqueeze(-1),v[ix])
        a=x[ix].requires_grad_()
        yp=net.predict(a,enc)
        grad.append(r.signed_gradient(yp,a).detach().numpy()*norm[2]/norm[1][:3])
        pred.append(yp.detach().numpy()*norm[2])
    return np.concatenate(pred),np.concatenate(grad)
def metrics(pred,g,data,norm):
    y=data[1].astype(float)*norm[2]
    return p.metric(pred.astype(float),y,g)|dict(bias_mph=float(np.mean(pred-y)),neg_signed_slope_min=float(g.min()))
def v1(w,s,norm):
    path,meta,_=prior(w,s,'PhysDrill-Transformer')
    assert meta['normalization']==[norm[0].tolist(),norm[1].tolist(),norm[2]]
    model=cv.original_build('PhysDrill-Transformer',norm)
    model.load_state_dict(torch.load(path,weights_only=True))
    return model.eval()
