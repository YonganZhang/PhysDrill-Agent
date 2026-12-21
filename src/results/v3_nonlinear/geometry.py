"""Full-grid plane residuals and nonadditivity using raw predicted m/h. No interpolation or smoothing."""
import pandas as pd, numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
BASE=D.parent/'v2_upgrade'
def measure():
    rows=[]
    for root,model in [(BASE,'PhysDrill-v2'),(D,'PhysDrill-v3')]:
        for w in ('16B','well1','well2'):
            f=pd.read_csv(root/'cache'/f'{w}_surface.csv')
            for (zoom,torque),z in f[f.model==model].groupby(['zoom_id','torque_mode']):
                z=z.sort_values(['rpm','wob_kn'])
                y=z.rop_mean_mph.values.reshape(41,41)
                u=z.wob_kn.to_numpy();v=z.rpm.to_numpy()
                a=np.c_[np.ones(len(z)),u,v]
                def rmse(t):return np.sqrt(np.mean(t**2))
                def plane(mask):
                    b=np.linalg.lstsq(a[mask],y.ravel()[mask],rcond=None)[0]
                    t=y.ravel()[mask]
                    return rmse(t-a[mask]@b),100*rmse(t-a[mask]@b)/np.ptp(t)
                residual,pct=plane(np.ones(len(z),bool))
                sub,spct=plane(z.supported.to_numpy(bool))
                # Double centering exactly removes any arbitrary additive f(WOB)+g(RPM) on this product grid.
                mixed=y-y.mean(0)-y.mean(1,keepdims=True)+y.mean()
                step=np.diff(np.diff(y,axis=1),axis=0)
                delta=np.ptp(y)
                rows.append(dict(well=w,model=model,zoom_id=zoom,depth_m=z.depth_m.iloc[0],torque_mode=torque,
                    range_mph=delta,plane_rmse_mph=residual,plane_rmse_pct_range=pct,supported_n=z.supported.sum(),
                    supported_rmse_mph=sub,supported_rmse_pct_range=spct,interaction_rmse_mph=rmse(mixed),
                    interaction_pct_range=100*rmse(mixed)/delta,interaction_corner_mph=y[-1,-1]-y[0,-1]-y[-1,0]+y[0,0],
                    mixed_positive_pct=100*np.mean(step>0),min_wob_step=np.diff(y,axis=1).min(),
                    min_rpm_step=np.diff(y,axis=0).min()))
    g=pd.DataFrame(rows)
    assert len(g)==36 and np.isfinite(g.select_dtypes('number')).all().all()
    for key,z in g.groupby(['well','zoom_id','torque_mode']):
        assert len(z)==2 and z.depth_m.nunique()==1
    g.to_csv(D/'curvature.csv',index=False)
    print(g[g.torque_mode=='fixed'].groupby(['well','model'])[['plane_rmse_pct_range','interaction_pct_range']].mean().round(4))
    return g
if __name__=='__main__':measure()
