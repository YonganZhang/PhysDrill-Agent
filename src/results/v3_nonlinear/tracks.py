"""Vertical tracks. Classify adjacent 1m transitions on each policy and on the shared full mask."""
from core import *
def run(c):
    channels=['wob_kn','rpm','torque_knm','rop_mph','bmse_mpa']
    records={tag:read(c.variant(tag)) for tag in POLICIES[1:]}
    field=c.m.copy()
    field['bmse_mpa']=c.g.energy(c.x[:,:2],c.x[:,5],field.rop_mph.to_numpy(),c.diam)
    field['regime']=records['no_writeback'].regime.to_numpy()
    field['recommended']=False
    records={'field':field,'full':c.full,**records}
    out=[];rows=[]
    def transition(rec):
        return np.select([~c.adj,rec&~np.roll(rec,1),~rec&np.roll(rec,1),rec],
                         ['reset_or_gap','entry','exit','continued'],'retained')
    for policy,z in records.items():
        assert np.allclose(z.depth_m,c.m.depth_m,atol=1e-5,rtol=0)
        assert np.array_equal(z.bit_run_start_ft,c.m.bit_run_start_ft)
        df=c.m[['well','segment','bit_run_start_ft','depth_m','meter']].copy()
        df['policy']=policy
        df[channels]=z[channels]
        df['regime']=z.regime
        df['recommended']=z.recommended.astype(bool)
        df['bit_diameter_m']=c.diam
        df['positive_bmse']=df.bmse_mpa.gt(0)&np.isfinite(df.bmse_mpa)
        df['full_mask']=c.full.recommended
        df['own_transition']=transition(df.recommended.to_numpy()) if policy!='field' else 'not_applicable'
        df['full_transition']=transition(df.full_mask.to_numpy())
        for key in ['wob_kn','rpm']:
            df['abs_delta_'+key]=df[key].diff().abs().where(c.adj)
        jump=c.jump(df[['wob_kn','rpm']].to_numpy())
        df['jump99']=pd.Series(jump).where(c.adj)
        out.append(df)
        for basis in (['full'] if policy in ('field','full') else ['own','full']):
            b=df[basis+'_transition']
            for event in ['entry','exit','continued','retained','all']:
                use=c.adj.copy()
                if event!='all':use &=b.eq(event).to_numpy()
                result=dict(well=c.well,policy=policy,mask=basis,transition=event,n=int(use.sum()),
                     jump_n=int(jump[use].sum()),jump_pct=100*jump[use].mean() if use.any() else np.nan,
                     train_wob99_kn=c.q.wob99,train_rpm99=c.q.rpm99)
                for key in ['wob_kn','rpm']:
                    x=df.loc[use,'abs_delta_'+key]
                    result['mean_abs_'+key]=x.mean()
                    result['p95_abs_'+key]=x.quantile(.95)
                    result['max_abs_'+key]=x.max()
                rows.append(result)
    pd.concat(out).to_csv(TMP/f'{c.well}_tracks.csv',index=False)
    pd.DataFrame(rows).to_csv(TMP/f'{c.well}_jumps.csv',index=False)
if __name__=='__main__':run(Setup(sys.argv[1]))
