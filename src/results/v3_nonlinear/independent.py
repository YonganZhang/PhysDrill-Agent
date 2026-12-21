"""Paired rescoring under four independent predictors. Do not feed these scores into the policy."""
from core import *
import stats
@torch.no_grad()
def sequence(c,models,z,inp,writeback):
    # Recreate the counterfactual history independently from the chosen metre-level actions.
    raw=c.raw.copy()
    mean,std,scale=c.predictor.normalization
    if writeback:
        group=c.f.group.to_numpy()
        switched=z.recommended.to_numpy()[group]
        act=z[['wob_kn','rpm']].to_numpy()[group][switched]
        raw[switched,5]*=np.exp(np.log(np.maximum(act,.01)/raw[switched,:2])@c.predictor.elasticity)
        raw[switched,:2]=act
    h=c.ids[:,None]+np.arange(-128,0)
    valid=np.arange(128)[None,:]>=128-z.history_bins.to_numpy()[:,None]
    assert np.all(h[valid]>=0)
    assert (c.f.segment.to_numpy()[h[valid]]==np.broadcast_to(c.m.segment.to_numpy()[:,None],h.shape)[valid]).all()
    data=torch.from_numpy(((raw-mean)/std).astype('float32'))
    pair=torch.from_numpy(inp.reshape(-1,2,8))
    out=[]
    for ix in np.array_split(np.arange(len(c.ids)),int(np.ceil(len(c.ids)/256))):
        mask=torch.from_numpy(valid[ix])
        past=data[h[ix]]*mask.unsqueeze(-1)
        pred=[]
        for model in models:
            enc=model.encode(past,mask)
            pred.append(model.predict(pair[ix].flatten(0,1),enc.repeat_interleave(2,0)).numpy().reshape(-1,2).astype(float)*scale)
        out.extend(np.mean(pred,0))
    return np.array(out)
def run(c):
    stats.init(c)
    mean,std,scale=c.predictor.normalization
    names=['CatBoost','XGBoost','LightGBM','BiLSTM']
    nets={name:[ev.get(*c.args,name,s) for s in ev.SEEDS] for name in names}
    risks=[];sur=[];raw=[];abls=[]
    x=c.x
    for tag in ['field']+POLICIES:
        field=tag=='field'
        z=read(c.variant('no_writeback' if field else tag))
        a=x.copy()
        if field:
            z['recommended']=False
            z[['wob_kn','rpm','torque_knm']]=a[:,[0,1,5]]
            z['rop_mph']=c.m.rop_mph
            z['bmse_mpa']=c.g.energy(a[:,:2],a[:,5],z.rop_mph.to_numpy(),c.diam)
        else:
            a[:,[0,1,5]]=z[['wob_kn','rpm','torque_knm']].to_numpy()
            assert np.array_equal(a[~z.recommended],x[~z.recommended])
            abls.extend(stats.summary(c,z,policy=tag))
        rec=z.recommended.to_numpy()
        masks={'all':np.ones(len(z),bool),'full_mask':c.full.recommended.to_numpy()}
        if not field:masks['accepted']=rec
        for scope,m in masks.items():
            link=m&c.adj
            def pct(mask,base):return 100*mask[base].mean() if base.any() else np.nan
            risks.append(dict(well=c.well,policy=tag,scope=scope,n=m.sum(),n_links=link.sum(),
                coverage_pct=100*rec.mean(),md95_pct=pct(c.distance(a)>c.q.MD95,m),md99_pct=pct(c.distance(a)>c.q.MD99,m),
                jump99_pct=pct(c.jump(a),link),torque95_pct=pct(a[:,5]>c.q.torque95,m),torque99_pct=pct(a[:,5]>c.q.torque99,m),
                bmse95_pct=pct(z.bmse_mpa>c.q.bmse95,m&np.isfinite(z.bmse_mpa)),bmse99_pct=pct(z.bmse_mpa>c.q.bmse99,m&np.isfinite(z.bmse_mpa)),
                invalid_bmse_pct=pct(~np.isfinite(z.bmse_mpa),m),nonpositive_pct=pct(z.rop_mph<=0,m)))
        inp=((np.stack([x,a],axis=1).reshape(-1,8)-mean)/std).astype('float32')
        for name in names:
            if name=='BiLSTM':
                y=sequence(c,nets[name],z,inp,tag not in ('field','no_writeback'))
            else:
                y=np.mean([ev.tree(t,name,inp).astype(float)*scale for t in nets[name]],0).reshape(-1,2)
            assert np.isfinite(y).all() and np.allclose(y[~rec,0],y[~rec,1])
            e=np.stack([c.g.energy(xx[:,:2],xx[:,5],y[:,i],c.diam) for i,xx in enumerate([x,a])],1)
            raw.append(pd.DataFrame(dict(well=c.well,policy=tag,model=name,depth_m=c.m.depth_m,recommended=rec,
                    ref_rop=y[:,0],action_rop=y[:,1],ref_bmse=e[:,0],action_bmse=e[:,1])))
            for scope,m in masks.items():
                valid=m&np.isfinite(e).all(1)&(e[:,0]>0)
                def change(t,u):
                    return 100*(t[u,1].mean()/t[u,0].mean()-1) if u.any() else np.nan
                with np.errstate(divide='ignore',invalid='ignore'): ratio=e/y
                sur.append(dict(well=c.well,policy=tag,model=name,scope=scope,n=m.sum(),valid_energy_n=valid.sum(),
                    rop_loss_pct=pct(y[:,1]<y[:,0],m),nonpositive_pct=pct(y[:,1]<=0,m),
                    bmse_spike50_pct=pct(e[:,1]>e[:,0]*1.5,valid),bmse99_pct=pct(e[:,1]>c.q.bmse99,valid),
                    rop_change_pct=change(y,m),bmse_change_pct=change(e,valid),ratio_change_pct=change(ratio,valid)))
    pd.concat(raw).to_csv(TMP/f'{c.well}_rescored.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    for name,table in [('risks',risks),('surrogates',sur),('ablation',abls)]:
        pd.DataFrame(table).to_csv(TMP/f'{c.well}_{name}.csv',index=False)
    print(c.well,'rescored')
if __name__=='__main__':run(Setup(sys.argv[1]))
