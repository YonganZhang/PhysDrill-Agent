"""Run the full six-fold experiment in a fresh, private working tree."""
from pathlib import Path
import sys,os,argparse,shutil,subprocess
import pandas as pd
from comparison import combine
from bias_audit import audit
from public_packets import export

ROOT=Path(__file__).resolve().parents[1]
WELLS=['16B','well1','well2','16A','56','78B']

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mseel-dir',type=Path,help='Directory with authorized well1.csv and well2.csv')
    parser.add_argument('--run',default='replication',help='New folder name under runs/')
    parser.add_argument('--download-forge',action='store_true',help='Rebuild FORGE from GDR downloads')
    parser.add_argument('--prepare-only',action='store_true',help='Stage inputs and stop before fitting')
    args=parser.parse_args()
    if not __debug__ or not args.run.isidentifier():
        parser.error('Use normal Python mode and an identifier for --run')
    if not args.mseel_dir and not args.prepare_only:
        parser.error('Full training requires --mseel-dir')
    work=ROOT/'runs'/args.run
    if work.exists():
        parser.error('Use a new run name to avoid mixing experiments')
    if not args.prepare_only:
        import torch
        if not torch.cuda.is_available():
            parser.error('Full training requires CUDA')
    shutil.copytree(ROOT/'src',work,ignore=shutil.ignore_patterns('__pycache__'))
    data=work/'data'
    data.mkdir()
    results=work/'results'
    v2=results/'v2_upgrade'
    v3=results/'v3_nonlinear'
    mseel=results/'mseel'
    env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def run(script,*args):
        print(script.name,*args,flush=True)
        subprocess.run([sys.executable,'-u',str(script),*map(str,args)],cwd=work,env=env,check=True)
    shutil.copyfile(ROOT/'data/bit_runs.csv',data/'bit_runs.csv')
    if args.download_forge:
        run(work/'prepare.py','--download')
    else:
        for w in WELLS:
            if not w.startswith('well'):
                shutil.copyfile(ROOT/'data'/f'{w}.parquet',data/f'{w}.parquet')
    if args.mseel_dir:
        (data/'mseel').mkdir()
        for w in ['well1','well2']:
            shutil.copyfile(args.mseel_dir/f'{w}.csv',data/'mseel'/f'{w}.csv')
        run(mseel/'prepare_external.py')
    if args.mseel_dir:
        run(results/"skeleton_checks/thresholds.py")
    if args.prepare_only:
        return
    for source in ['well1','well2']:
        run(mseel/'train_external.py',source)
    for w in WELLS:
        if not w.startswith('well'):
            for seed in [17,41,73]:
                run(work/'supplement_cv.py',w,seed)
        run(v2/'train.py',w,'full')
        run(v2/'trees.py',w)
        run(v3/'train.py',w)
    run(v3/'freeze.py')
    for w in WELLS:
        for d in (v2,v3):
            run(d/'evaluate.py',w)
            if w in WELLS[:3]:
                run(d/'mechanism.py',w)
    old=pd.concat([pd.read_csv(v2/w/'test.csv',dtype={'well':str}) for w in WELLS])
    old.insert(0,'site',old.well.str.startswith('well').map({True:'MSEEL',False:'FORGE'}))
    old.to_csv(v2/'test_matrix.csv',index=False)
    run(v3/'collect.py')
    combine(v2/'test_matrix.csv',v3/'test_matrix.csv').to_csv(results/'comparison_15.csv',index=False)
    for w in WELLS[:3]:
        for stage in ['main','sensitivity','stats']:
            run(v3/'work.py',w,stage)
    run(v3/'aggregate.py')
    run(v3/'geometry.py')
    run(v3/'verify.py')
    audit(v3).to_csv(v3/'bias_audit.csv',index=False)
    export(v3/'fig_packets',results/'display',results/'display_manifest.json')

if __name__=='__main__':
    main()
