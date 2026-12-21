"""Extend the four frozen surrogate checks to every k, retaining each action history."""
import independent as a
from core import *
def run(c):
    mean,std,scale=c.predictor.normalization
    names=['CatBoost','XGBoost','LightGBM','BiLSTM']
    nets={name:[ev.get(*c.args,name,s) for s in ev.SEEDS] for name in names}
    out=[]
    x=c.x
    for k in np.arange(0,2.01,.25):
        z=read(c.trace(k))
        action=x.copy()
        action[:,[0,1,5]]=z[['wob_kn','rpm','torque_knm']].to_numpy()
        inp=((np.stack([x,action],axis=1).reshape(-1,8)-mean)/std).astype('float32')
        for name in names:
            if name=='BiLSTM':y=a.sequence(c,nets[name],z,inp,True)
            else:y=np.mean([ev.tree(t,name,inp).astype(float)*scale for t in nets[name]],0).reshape(-1,2)
            e=np.stack([c.g.energy(xx[:,:2],xx[:,5],y[:,i],c.diam) for i,xx in enumerate([x,action])],1)
            for scope,m in [('all',np.ones(len(x),bool)),('accepted',z.recommended.to_numpy())]:
                v=m&np.isfinite(e).all(1)&(e[:,0]>0)
                out.append(dict(well=c.well,k=k,scope=scope,model=name,n=m.sum(),valid_energy_n=v.sum(),
                    rop_loss_pct=100*(y[m,1]<y[m,0]).mean(),nonpositive_pct=100*(y[m,1]<=0).mean(),
                    bmse_spike50_pct=100*(e[v,1]>1.5*e[v,0]).mean(),rop_change_pct=100*(y[m,1].mean()/y[m,0].mean()-1),
                    bmse_change_pct=100*(e[v,1].mean()/e[v,0].mean()-1)))
    pd.DataFrame(out).to_csv(TMP/f'{c.well}_sweep_rescore.csv',index=False)
    print(c.well,'complete')
if __name__=='__main__':run(Setup(sys.argv[1]))
