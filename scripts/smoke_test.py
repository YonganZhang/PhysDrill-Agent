"""CPU-only inference and integrity checks, without network access."""
import argparse
import os,sys,gzip,json,hashlib,io
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/results/v3_nonlinear'))
import numpy as np
import pandas as pd
import torch
from model3 import V3Net,V3,build_normalization,score,p,r,cv
from comparison import combine

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    if not __debug__:
        raise RuntimeError('Run Python without -O')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--external-dir',type=Path,help='Locally prepared MSEEL parquet directory')
    args=parser.parse_args()
    folder=ROOT/'checkpoints/v3_nonlinear'
    out=ROOT/'results/v3_nonlinear'
    locks=json.loads((folder/'selection.json').read_text())
    assert len(locks)==6 and len(list(folder.rglob('*.pt')))==18
    assert digest(ROOT/'src/results/v3_nonlinear/model3.py')==locks['16B']['code']
    p.seed_all(17)
    torch.set_num_threads(1)
    r.DATA=p.DATA=ROOT/'data'
    results=pd.read_csv(out/'test_matrix.csv')
    pooled=combine(ROOT/'results/v2_test_matrix.csv',out/'test_matrix.csv')
    assert len(pooled)==270 and pooled.model.nunique()==15
    total=0
    for well,lock in sorted(locks.items(), key=lambda pair:pair[0].startswith("well")):
        d=folder/well
        for key in ['choice','neural']:
            assert digest(d/(key+'.json'))==lock[key]
        meta=json.loads((d/'choice.json').read_text())
        runs=json.loads((d/'neural.json').read_text())['runs']
        assert [t['seed'] for t in runs]==[17,41,73]
        norm=build_normalization(meta)
        forge=not well.startswith('well')
        if forge:
            cv.split(well)
            assert lock['split']==r.SPLIT and meta['features']==r.FEATURES
            for key,value in meta['dev'].items():
                assert digest(r.DATA/(key+'.parquet'))==value
        elif args.external_dir:
            import train_external as ext
            ext.D=args.external_dir
            ext.setup('well2' if well=='well1' else 'well1')
            assert lock['split']==r.SPLIT and meta['features']==r.FEATURES
            for key,value in meta['dev'].items():
                assert digest(r.DATA/(key+'.parquet'))==value
        if forge or args.external_dir:
            data,_=p.rows('blind',*norm,allow_test=True)
        for run in runs:
            path=d/run['file']
            assert digest(path)==run['sha256'] and run['config']==lock['config']
            net=V3Net(norm,run['config'])
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            if not forge and not args.external_dir:
                continue
            pred,grad=score(net,data,norm)
            assert np.isfinite(pred).all() and (pred>0).all()
            assert np.isfinite(grad).all() and (grad>=0).all()
            err=pred-data[1]*norm[2]
            ref=results[(results.well==well)&(results.model==V3)&(results.seed==run['seed'])]
            assert len(ref)==1
            np.testing.assert_allclose([abs(err).mean(),np.sqrt((err**2).mean())],
                ref[['mae_mph','rmse_mph']].values[0],atol=.0005,rtol=.0001)
            total+=len(pred)
    assert total==(176346 if args.external_dir else 129309)
    scope='six-well' if args.external_dir else 'FORGE'
    print(f'PASS 18 state dictionaries, {total} {scope} predictions, positive 100%, signed gradient violations 0')
    v=results[results.model==V3]
    assert (v.monotonic_any_pct==0).all() and (v.positive_rop_pct==100).all()
    macro=pd.read_csv(out/'macro.csv').query("model=='PhysDrill-v3'").set_index('site')
    for site,mae in [('FORGE',28.0094632),('MSEEL',9.1627597)]:
        assert np.isclose(v[v.site==site].mae_mph.mean(),mae)
        assert np.isclose(macro.loc[site,'mae_mph'],mae)
    manifest=json.loads((out/'fig_packets/manifest.json').read_text())
    assert len(manifest)==13 and sum(m['rows'] for m in manifest.values())==206595
    for name,m in manifest.items():
        path=ROOT/'data/fig_packets'/m['path']
        raw=gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==m['sha256']
        f=pd.read_csv(io.BytesIO(raw))
        assert len(f)==m['rows'] and list(f.columns)==m['columns']
        if name=='policy_ablation.csv':
            a=f.query("policy=='full' and scope=='all'").set_index('well')
            bias=pd.read_csv(out/'bias_audit.csv').set_index('well').loc[a.index]
            assert a.accepted.to_dict()==dict(zip(['16B','well1','well2'],[299,1824,956]))
            for key in ('rop_mph','bmse_mpa','bmse_per_rop'):
                np.testing.assert_allclose(a[key+'_pct'],bias['all_'+key+'_paired_pct'],atol=1e-6)
    print('PASS 15 models, 270 fold-seed results, 13 display packets, 206595 rows, replay checks')

if __name__=='__main__':
    main()
