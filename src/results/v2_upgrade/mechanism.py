"""Fixed measured context, controlled single-point sweeps and empirical multi-row partial dependence."""
from core import *
PHYS='PhysDrill-Transformer'
MODELS=[PHYS,'Sequence-only','DCDNN','DNN']
class Inference:
    def __init__(self,c):
        self.c=c
        self.models=dict(c.predictor.models)
        self.normalization={n:c.predictor.normalization for n in MODELS[:2]}
        for name in MODELS[2:]:
            self.models[name]=[]
            for seed in ev.SEEDS:
                path,old,run=ev.prior(c.well,seed,name)
                self.normalization[name]=(np.array(old['feature_mean'],'float32'),np.array(old['feature_std'],'float32'),old['target_scale_mph'])
                self.models[name].append(r.Model.load_from_checkpoint(path,map_location='cpu').eval())
            assert len(self.models[name])==3
    @torch.no_grad()
    def contexts(self,indices):
        c=self.c
        mean,std,_=c.predictor.normalization
        h=indices[:,None]+np.arange(-128,0)
        seg=c.f.segment.to_numpy()
        mask=(h>=0)&(seg[h]==seg[indices,None])
        x=((c.raw.astype('float32')-mean)/std)
        v=torch.from_numpy(mask)
        b=torch.from_numpy(x[h])*v.unsqueeze(-1)
        return {name:[model.encode(b,v) for model in self.models[name]] for name in MODELS[:2]}
    def forward(self,name,x,contexts,ref,derivative=None):
        mean,std,scale=self.normalization[name]
        t=torch.from_numpy((x.astype('float32')-mean)/std)
        preds=[];grads=[]
        with torch.set_grad_enabled(derivative is not None):
            t.requires_grad_(derivative is not None)
            for i,net in enumerate(self.models[name]):
                y=net.predict(t,contexts[name][i][ref]) if name in MODELS[:2] else net(t)
                if derivative is not None:
                    grad=torch.autograd.grad(y.sum(),t)[0][:,derivative]
                    grads.append(grad.detach().numpy().astype(float)*scale/std[derivative])
                preds.append(y.detach().numpy().astype(float)*scale)
        return np.array(preds),np.array(grads)

def profiles(c):
    f=c.f
    out=f[['well','bit_run_start_ft','segment','depth_bin','depth_m','footage_m','rop_mph']].copy()
    pred=read(D/c.well/'predictions.csv.gz')
    for model in pred.model.unique():
        sub=pred[pred.model==model]
        assert len(sub)==len(f)*3
        code={ev.V2:'phys',ev.SEQ:'sequence','DCDNN':'dcdnn','DNN':'dnn','PhysDrill-Transformer':'v1'}.get(model,model)
        v=[]
        for seed in ev.SEEDS:
            z=sub[sub.seed==seed]
            assert np.allclose(z.depth_m,f.depth_m,rtol=0,atol=.00001) and np.allclose(z.rop_mph,f.rop_mph)
            v.append(z.prediction_mph.to_numpy())
        out[code+'_mean_mph']=np.mean(v,axis=0)
        out[code+'_sd_mph']=np.std(v,axis=0,ddof=1)
    out[['wob_kn','rpm','torque_knm']]=f[['wob_kn','rpm','torque_knm']]
    out['zoom_id']=0
    out['zoom_left_m']=np.nan
    anchors=[]
    # Pre-specified window score only uses variability of observed operating controls.
    windows=[]
    for b,z in f.groupby(np.floor(f.depth_m/100)):
        score=sum(z[key].std()/c.train[key].std() for key in ('wob_kn','rpm'))
        windows.append(dict(well=c.well,left_m=100*b,n=len(z),occupied_m=z.meter.nunique(),
             span_m=z.depth_m.max()-z.depth_m.min(),score=score,mid_depth_m=100*b+50))
    tab=pd.DataFrame(windows)
    tab['tercile']=np.searchsorted(f.depth_m.quantile([1/3,2/3]),tab.mid_depth_m)+1
    tab['selected']=False
    for k in (1,2,3):
        pool=tab[(tab.tercile==k)&(tab.occupied_m>=70)&(tab.span_m>=85)]
        if pool.empty:pool=tab[tab.tercile==k].nlargest(1,'occupied_m')
        win=pool.score.idxmax()
        tab.loc[win,'selected']=True
        left=tab.left_m[win]
        mask=(f.depth_m>=left)&(f.depth_m<left+100)
        idx=(f.depth_m[mask]-left-50).abs().idxmin()
        out.loc[mask,'zoom_id']=k
        out.loc[mask,'zoom_left_m']=left
        anchors.append(idx)
        tab.loc[win,'anchor_m']=f.depth_m[idx]
    tab.to_csv(TMP/f'{c.well}_zooms.csv',index=False)
    out.to_csv(TMP/f'{c.well}_fig2.csv',index=False)
    return out,np.array(anchors)

def run(c):
    profile,idx=profiles(c)
    pred=Inference(c)
    context=pred.contexts(idx)
    lo,hi=c.train[c.features[:3]].quantile([.01,.99]).to_numpy()
    axes=[np.linspace(a,b,41) for a,b in zip(lo[:2],hi[:2])]
    edges=[np.r_[x[0],(x[1:]+x[:-1])/2,x[-1]] for x in axes]
    counts=np.histogram2d(c.train.wob_kn,c.train.rpm,bins=edges)[0].T.ravel().astype(int)
    a,b=np.meshgrid(*axes)
    acts=np.column_stack([a.ravel(),b.ravel()])
    surfaces=[]
    for ix,index in enumerate(idx):
        row=c.raw[index]
        diam=row[4] if c.forge else .2159
        x=np.repeat(row[None,:],len(acts),axis=0)
        x[:,:2]=acts
        for torque_mode in ['fixed','proxy']:
            if torque_mode=='proxy':x[:,5]=c.predictor.torque(row,acts)
            for name,code in zip(MODELS,['phys','sequence','dcdnn','dnn']):
                ref=np.full(len(x),ix)
                v,_=pred.forward(name,x,context,ref)
                y=v.mean(0)
                e=c.g.energy(acts,x[:,5],y,diam)
                base,_=pred.forward(name,row[None,:],context,[ix])
                assert np.isclose(base.mean(),profile[code+'_mean_mph'].iat[index],atol=.001,rtol=1e-4)
                surfaces.append(pd.DataFrame(dict(well=c.well,zoom_id=ix+1,depth_m=c.f.depth_m.iat[index],
                   bit_run_start_ft=c.f.bit_run_start_ft.iat[index],model={PHYS:ev.V2,'Sequence-only':ev.SEQ}.get(name,name),torque_mode=torque_mode,
                   ref_wob_kn=row[0],ref_rpm=row[1],ref_torque_knm=row[5],bit_diameter_m=diam,
                   wob_kn=acts[:,0],rpm=acts[:,1],torque_knm=x[:,5],rop_mean_mph=y,rop_sd_mph=v.std(0,ddof=1),
                   bmse_mpa=e,bmse_per_rop=np.divide(e,y,out=np.full_like(e,np.nan),where=y>0),
                   nonpositive_seed_n=(v<=0).sum(0),train_cell_n=counts,train_cell_fraction=counts/len(c.train),
                   supported=counts>0)))
    pd.concat(surfaces).to_csv(TMP/f'{c.well}_surface.csv',index=False)
    # One central row from each of 100 equiprobable observed-depth strata.
    ids=np.floor((np.arange(100)+.5)*len(c.f)/100).astype(int)
    assert len(np.unique(ids))==100
    ctx=pred.contexts(ids)
    tables=[]
    for col,key in enumerate(c.features[:3]):
        axis=np.linspace(lo[col],hi[col],51)
        ref=np.repeat(np.arange(len(ids)),51)
        inp=c.raw[ids][ref].copy()
        inp[:,col]=np.tile(axis,len(ids))
        for name in MODELS:
            y,gradient=pred.forward(name,inp,ctx,ref,col)
            ice=y.mean(0).reshape(len(ids),51)
            marginal=y.reshape(3,len(ids),51).mean(1)
            der=gradient.mean(0).reshape(len(ids),51)
            q=np.percentile(ice,[10,50,90],axis=0)
            dq=np.percentile(der,[10,50,90],axis=0)
            tables.append(pd.DataFrame(dict(well=c.well,model={PHYS:ev.V2,'Sequence-only':ev.SEQ}.get(name,name),feature=key,value=axis,n_background=len(ids),
                   pdp_mph=ice.mean(0),pdp_seed_sd_mph=marginal.std(0,ddof=1),
                   ice_p10_mph=q[0],ice_p50_mph=q[1],ice_p90_mph=q[2],derivative_mean=der.mean(0),
                   derivative_p10=dq[0],derivative_p50=dq[1],derivative_p90=dq[2],
                   ice_violation_pct=100*((-1 if col==2 else 1)*der < -1e-6).mean(0))))
    pd.concat(tables).to_csv(TMP/f'{c.well}_pdp.csv',index=False)
    print(c.well,'mechanism done')
if __name__=='__main__': run(Setup(sys.argv[1]))
