"""Recompute training-only reference percentiles used by the independent audit."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def compute(well):
    forge=well=='16B'
    if forge:
        f=pd.concat([pd.read_parquet(ROOT/'data'/f'{w}.parquet') for w in ['16A','56']])
    else:
        source='well1' if well=='well2' else 'well2'
        f=pd.read_parquet(HERE.parent/'mseel'/f'{source}_train.parquet')
    cols=['wob_kn','rpm','torque_knm','spp_mpa','flow_lpm' if forge else 'hook_kn']
    f=f.dropna(subset=cols+['rop_mph']).sort_values(['well','bit_run_start_ft','depth_bin']).reset_index(drop=True)
    start=f.well.ne(f.well.shift())|f.bit_run_start_ft.ne(f.bit_run_start_ft.shift())|f.depth_bin.diff().gt(8 if forge else 6)
    f['segment']=start.cumsum()
    f['meter']=np.floor(f.depth_m)
    t=f.loc[start|f.meter.ne(f.meter.shift())]
    adj=t.segment.eq(t.segment.shift())&t.meter.diff().eq(1)
    def distance(keys):
        x=np.log1p(t[keys].to_numpy(float))
        x-=x.mean(0)
        return np.sqrt((x*(x@np.linalg.inv(np.cov(x.T)))).sum(1))
    diam=t.bit_diameter_m if forge else .2159
    energy=(t.wob_kn+120*np.pi*t.rpm*t.torque_knm/t.rop_mph)/(1000*np.pi*diam**2/4)
    q=dict(well=well,train_meter=len(t),train_links=int(adj.sum()))
    for key,z in [('MD',distance(cols)),('MD2',distance(cols[:2])),('torque',t.torque_knm),
                  ('bmse',energy),('wob',t.wob_kn.diff().abs()[adj]),('rpm',t.rpm.diff().abs()[adj])]:
        for p in (95,99):
            q[key+str(p)]=round(np.percentile(z,p),10)
    return q

if __name__=='__main__':
    out=pd.DataFrame([compute(w) for w in ['16B','well1','well2']])
    pd.testing.assert_frame_equal(out,pd.read_csv(HERE/'thresholds.csv'),atol=1e-7,rtol=1e-7)
    print('PASS training-only thresholds')
