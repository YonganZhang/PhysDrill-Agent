from pathlib import Path
import sys
BASE=Path(__file__).resolve().parent.parent/'v2_upgrade'
sys.path.append(str(BASE))
import models as old
from models import *
D=Path(__file__).resolve().parent
V3='PhysDrill-v3'
CONFIGS=[dict(gate=False,weight_decay=.005),dict(gate=True,weight_decay=.001)]
def setup(w):
    old.setup(w)
    d=D/w
    d.mkdir(exist_ok=True)
    return d
class V3Net(nn.Module):
    def __init__(self,norm,config):
        super().__init__()
        self.constrained=False
        self.encoder=p.PatchEncoder()
        self.gate=CONFIGS[config]['gate']
        self.register_buffer('offset',torch.as_tensor(norm[0][:2]/norm[1][:2]))
        self.context=nn.Sequential(nn.Linear(37,96),nn.GELU(),nn.Linear(96,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,38))
        self.A1=nn.Parameter(torch.randn(16,3)*.6+torch.tensor([-.2,-.2,-1.8]))
        self.b10=nn.Parameter(torch.linspace(-1.6,1.6,16))
        self.k=nn.Parameter(torch.tensor([.65,.65]))
        with torch.no_grad():
            self.context[-1].bias[17:33].fill_(-4.4)
            self.context[-1].bias[35].fill_(-2.4)
    def encode(self,h,v):
        return self.encoder(h,v)
    def predict(self,x,past):
        u=torch.cat([x[:,:2],-x[:,2:3]],1)
        c=self.context(torch.cat([x[:,3:],past],1))
        h=torch.tanh(F.linear(u,F.softplus(self.A1),self.b10)+c[:,1:17])
        mlp=(F.softplus(c[:,17:33])*h).sum(1)
        g=F.softplus(F.softplus(self.k)*u[:,:2]+c[:,33:35])
        syn=F.softplus(c[:,35])*g[:,0]*g[:,1]
        out=F.softplus(c[:,0]+mlp+syn)+1e-5
        if self.gate:
            threshold=.08*self.offset*c[:,36:].sigmoid()
            out=out*torch.sigmoid((x[:,:2]+self.offset-threshold)/.16).prod(1)
        return out
