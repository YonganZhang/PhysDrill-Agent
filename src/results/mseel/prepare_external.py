"""Read-only audit of the public CSVs. Preserve physical well IDs across development subsets."""
import hashlib,json
from pathlib import Path
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
SRC=ROOT/'data/mseel'
HASH={'well1':'ebe846eab40626c95f4cdb5388847948b06e8e9f0cb4692c8444c6e1100d67f8','well2':'7085f487cd0c327555ad27ecafe9eb265174e4d33e1441c59f598752dbe0ffb4'}
FEATURES=['wob_kn','rpm','footage_m','depth_m','diff_mpa','torque_knm','hook_kn','spp_mpa']
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def write(path,x):
    path.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def clean(w):
    path=SRC/(w+'.csv')
    assert sha(path)==HASH[w]
    raw=pd.read_csv(path)
    z=raw.replace(-999.25,np.nan)
    md=z['Hole Depth']
    q=z.quantile([0,.01,.5,.99,1]).T
    q['sentinel']=(raw==-999.25).sum()
    q['nonpositive_valid']=(z<=0).sum()
    q.to_csv(D/(w+'_channels.csv'))
    audit=dict(sha256=HASH[w],rows=len(z),columns=len(z.columns),initial_na=int(raw.isna().sum().sum()),
               duplicate_md=int(md.duplicated().sum()),reversals=int((md.diff()<0).sum()),
               off_bottom=int((abs(md-z['Bit Depth'])>1).sum()),depth_ft=[float(md.min()),float(md.max())],
               top_rop_product_median=float((z['Time Of Penetration']*z['Rate Of Penetration']).median()))
    branches=md.diff().lt(-100).cumsum()
    assert branches.max()==int(w=='well2')
    keep=branches==branches.max()
    audit['excluded_earlier_branch']=int((~keep).sum())
    for col,cond in [('on_bottom',(md-z['Bit Depth']).abs()<=1)]+[(k,z[k]>0) for k in ['Hole Depth','Weight on Bit','Rotary RPM','Rotary Torque','Standpipe Pressure','Rate Of Penetration','Hook Load']]+[('diff_valid',z['Differential Pressure'].notna())]:
        audit['removed_'+col]=int((keep&~cond).sum())
        keep &= cond
    audit['qualified']=int(keep.sum())
    t=z[keep].groupby('Hole Depth').median()
    assert (t.index.to_numpy()%1==0).all()
    f=pd.DataFrame(dict(depth_ft=t.index,wob_kn=t['Weight on Bit']*4.448221615,rpm=t['Rotary RPM'],
         depth_m=t.index*.3048,inclination_deg=t.Inclination,torque_knm=t['Rotary Torque']*1.355817948,
         hook_kn=t['Hook Load']*4.448221615,spp_mpa=t['Standpipe Pressure']*.006894757293,
         rop_mph=t['Rate Of Penetration']*.3048,gamma=t['Gamma at Bit'],line_wear=t['Line Wear'],
         bit_rpm=t['Bit RPM'],diff_mpa=t['Differential Pressure']*.006894757293)).reset_index(drop=True)
    f['well']=w
    f['depth_bin']=f.depth_ft.astype(int)
    f['bit_run_start_ft']=f.depth_ft.where(f.depth_m.diff().gt(2)|f.index.to_series().eq(0)).ffill()
    f['footage_m']=(f.depth_ft-f.bit_run_start_ft)*.3048
    assert f[FEATURES+['rop_mph']].notna().all().all()
    f.to_parquet(D/(w+'.parquet'),index=False)
    audit.update(n=len(f),merged=len(t) and int(keep.sum()-len(f)),segments=int(f.bit_run_start_ft.nunique()),
                 retained_ft=[int(f.depth_ft.min()),int(f.depth_ft.max())],gamma_valid=int(f.gamma.notna().sum()),
                 gamma_over_1000=int((f.gamma>1000).sum()),inclination_lt10_10to80_ge80=[int((f.inclination_deg<10).sum()),int(f.inclination_deg.between(10,80,inclusive='left').sum()),int((f.inclination_deg>=80).sum())],
                 large_angle_jumps=int((f.inclination_deg.diff().abs()>30).sum()),line_wear_decreases=int((f.line_wear.diff()<0).sum()))
    f.select_dtypes('number').quantile([0,.01,.5,.99,1]).T.to_csv(D/(w+'_profile.csv'))
    return f,audit
if __name__=='__main__':
    data={w:clean(w) for w in HASH}
    report={w:item[1] for w,item in data.items()}
    report['common_depths_ft']=len(set(data['well1'][0].depth_ft)&set(data['well2'][0].depth_ft))
    for source,(f,a) in data.items():
        cut=int(.8*len(f))
        train,val=f.iloc[:cut-128].copy(),f.iloc[cut:].copy()
        assert train.depth_ft.max()+128<val.depth_ft.min()
        for part,x in [('train',train),('val',val)]:
            name=source+'_'+part
            x.to_parquet(D/(name+'.parquet'),index=False)
            a[part]=dict(n=len(x),range_ft=[int(x.depth_ft.min()),int(x.depth_ft.max())],sha256=sha(D/(name+'.parquet')))
    write(D/'audit.json',report)
    print(json.dumps(report))
