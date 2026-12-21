"""Make a display-only export from private replication output."""
from pathlib import Path
import argparse, gzip, hashlib, json
import numpy as np
import pandas as pd

def export(src, dest, manifest):
    dest.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, meta in json.loads((src/'manifest.json').read_text()).items():
        payload = (src/name).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == meta['sha256']
        f = pd.read_csv(src/name)
        assert list(f.columns) == meta['columns'] and len(f) == meta['rows']
        ext = f.well.isin(['well1','well2'])
        if name == 'fig2_depth_profiles.csv':
            # Only retain display medians for the two published external windows.
            f.loc[ext, ['wob_kn','rpm','torque_knm']] = np.nan
            f['display_mae_mph'] = np.nan
            for well, zoom in [('well1',3), ('well2',2)]:
                i = f[(f.well == well) & (f.zoom_id == zoom)].sort_values('depth_m').index
                assert len(i) > 100
                obs = f.loc[i,'rop_mph']
                f.loc[i,'display_mae_mph'] = (obs-f.loc[i,'phys_mean_mph']).abs().mean()
                f.loc[i,'rop_mph'] = obs.rolling(5,center=True,min_periods=1).median().round(2)
            f.loc[ext & f.display_mae_mph.isna(),'rop_mph'] = np.nan
        elif name == 'fig5_vertical_tracks.csv':
            # Aggregate controls for every policy, including abstentions.
            f.loc[ext,['torque_knm','abs_delta_wob_kn','abs_delta_rpm']] = np.nan
            for _, g in f[ext].groupby(['well','policy']):
                i = g.sort_values('depth_m').index
                for key in ['wob_kn','rpm','rop_mph','bmse_mpa']:
                    x = f.loc[i,key]
                    if key == 'bmse_mpa':
                        x = np.log10(x.clip(lower=1))
                    x = x.rolling(13, center=True, min_periods=1).mean()
                    f.loc[i,key] = (10**x if key=='bmse_mpa' else x).round(2)
        if name in ('fig2_depth_profiles.csv','fig5_vertical_tracks.csv'):
            payload = f.to_csv(index=False).encode()
        path = name+'.gz' if len(payload)>5_000_000 else name
        (dest/path).write_bytes(gzip.compress(payload,compresslevel=6,mtime=0) if path!=name else payload)
        records[name] = dict(path=path,rows=len(f),columns=list(f.columns),
                             sha256=hashlib.sha256(payload).hexdigest())
    assert len(records)==13
    manifest.write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['src','dest','manifest']:
        parser.add_argument(key,type=Path)
    export(**vars(parser.parse_args()))
