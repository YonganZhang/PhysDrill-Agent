"""Common-denominator checks and paired block intervals for sweeps and matched controls."""
from core import *
from catboost import CatBoostRegressor
def init(c):
    c.trees=[ev.get(*c.args,'CatBoost',seed) for seed in ev.SEEDS]
    assert len(c.trees)==3
    c.blocks=np.floor(c.m.depth_m.to_numpy()/100)
    n=len(np.unique(c.blocks))
    c.weights=np.random.default_rng(170417).multinomial(n,np.ones(n)/n,5000)

def diagnostics(c,z):
    assert np.array_equal(z.depth_m.to_numpy(),c.m.depth_m.to_numpy())
    x=c.x
    a=x.copy()
    a[:,[0,1,5]]=z[['wob_kn','rpm','torque_knm']].to_numpy()
    mask=z.recommended.to_numpy(bool)
    assert np.array_equal(a[~mask],x[~mask])
    mean,std,scale=c.predictor.normalization
    inp=((np.stack([x,a],axis=1).reshape(-1,8)-mean)/std).astype('float32')
    pred=np.mean([t.predict(inp,thread_count=1)*scale for t in c.trees],0).reshape(-1,2)
    e=np.stack([c.g.energy(xx[:,:2],xx[:,5],pred[:,i],c.diam) for i,xx in enumerate([x,a])],1)
    valid=np.isfinite(e).all(1)&(e[:,0]>0)
    return pd.DataFrame(dict(coverage=mask,common_fail=z.common_violation.to_numpy(bool),
        md95=c.distance(a)>c.q.MD95,jump99=c.jump(a)&c.adj,cat_rop_loss=pred[:,1]<pred[:,0],
        cat_energy_valid=valid,cat_bmse_spike50=valid&(e[:,1]>1.5*e[:,0]),cat_nonpositive=pred[:,1]<=0))
def summary(c,z,**labels):
    vals=diagnostics(c,z)
    rows=[]
    for scope in ('all','accepted'):
        m=np.ones(len(z),bool) if scope=='all' else vals.coverage.to_numpy()
        rec=vals.coverage.to_numpy()
        # Coverage always refers to the full trajectory.
        arr={'total':np.ones(len(m)), 'n':m, 'links':c.adj&m}
        for key in vals:
            arr[key]=vals[key].to_numpy() & (True if key=='coverage' else m)
        for key in c.g.METRICS:
            finite=m&np.isfinite(z[key])&np.isfinite(z['paired_ref_'+key])
            arr[key+'_pairs']=finite
            for prefix in ('','paired_ref_'):
                arr[prefix+key]=np.where(finite,z[prefix+key],0.)
        sums=pd.DataFrame(arr).groupby(c.blocks).sum()
        boot=pd.DataFrame(np.vstack([sums.sum().values,c.weights@sums.to_numpy()]),columns=sums.columns)
        measures={}
        for col in vals:
            den='links' if col=='jump99' else ('total' if col=='coverage' else 'n')
            if col=='cat_bmse_spike50':den='cat_energy_valid'
            measures[col+'_pct']=100*boot[col]/boot[den].replace(0,np.nan)
        for key in c.g.METRICS:
            measures[key+'_pct']=100*(boot[key]/boot['paired_ref_'+key].replace(0,np.nan)-1)
        out=dict(well=c.well,**labels,scope=scope,total=len(z),accepted=int(rec.sum()),n=int(m.sum()),links=int((c.adj&m).sum()),
                 blocks=len(sums),finite_link_draws=int((boot.links.iloc[1:]>0).sum()),finite_point_draws=int((boot.n.iloc[1:]>0).sum()))
        for key in c.g.METRICS:out[key+'_pairs']=int(boot[key+'_pairs'].iloc[0])
        for key,t in measures.items():
            out[key]=t.iloc[0]
            out[key+'_low95'],out[key+'_high95']=np.nanpercentile(t.iloc[1:],[2.5,97.5])
        rows.append(out)
    return rows
def run(c):
    init(c)
    sweep=[];ctrl=[]
    for k in np.arange(0,2.01,.25):
        z=read(c.trace(k))
        sweep.extend(summary(c,z,k=k))
    x=read(TMP/f'{c.well}_control.csv.gz')
    for (scale,reject),group in x.groupby(['scaling','rejection']):
        z=group.reset_index(drop=True)
        assert np.array_equal(z.matched,c.full.recommended)
        assert (z.recommended|~z.matched).all()
        for protocol in ['natural','matched']:
            w=z.copy()
            if protocol=='matched':
                outside=~z.matched
                w.loc[outside,['wob_kn','rpm','torque_knm']]=c.x[outside][:,[0,1,5]]
                w.loc[outside,'recommended']=False
                w.loc[outside,'common_violation']=c.full.loc[outside,'common_violation']
                for col in c.g.METRICS:
                    w.loc[outside,col]=w.loc[outside,'paired_ref_'+col]
            ctrl.extend(summary(c,w,protocol=protocol,scaling=scale,rejection=reject,
                    different_anchor_count=int(z.loc[z.matched,'changed_vs_anchor'].sum())))
    for name,rows in [('sweep',sweep),('matched',ctrl)]:
        pd.DataFrame(rows).to_csv(TMP/f'{c.well}_{name}.csv',index=False)
if __name__=='__main__': run(Setup(sys.argv[1]))
