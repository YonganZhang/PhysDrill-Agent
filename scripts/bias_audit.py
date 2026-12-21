"""Distinguish measured, reference and action means for a full V3 replay."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

def audit(source):
    tracks=pd.read_csv(source/'fig_packets/fig5_vertical_tracks.csv')
    rows=[]
    for w in ['16B','well1','well2']:
        y=tracks[(tracks.well==w)&(tracks.policy=='field')]
        v=pd.read_csv(source/'cache'/f'{w}_1.00.csv.gz')
        test=pd.read_csv(source/w/'test.csv').query("model=='PhysDrill-v3'")
        assert np.allclose(y.depth_m,v.depth_m) and len(test)==3
        field=y.rop_mph.mean()
        ref=v.paired_ref_rop_mph.mean()
        action=v.rop_mph.mean()
        row=dict(well=w,version='v3',n_bins=test.n.iloc[0],n_meters=len(y),
                 bin_bias_pct=test.bias_pct.mean(),meter_field_mean=field,
                 meter_ref_mean=ref,meter_action_mean=action,ref_vs_field_pct=100*(ref/field-1),
                 action_vs_field_pct=100*(action/field-1),coverage_pct=100*v.recommended.mean())
        for scope,part in [('all',v),('accepted',v[v.recommended])]:
            for key in ('rop_mph','bmse_mpa','bmse_per_rop'):
                row[scope+'_'+key+'_paired_pct']=100*(part[key].mean()/part['paired_ref_'+key].mean()-1)
        rows.append(row)
    return pd.DataFrame(rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    audit(args.source).to_csv(args.output,index=False)
