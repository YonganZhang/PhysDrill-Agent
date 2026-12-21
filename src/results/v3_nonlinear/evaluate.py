import os
from model3 import *
import joblib
from catboost import CatBoostRegressor
def init(w):
    lock=j(D/'selection.json')[w]
    d=setup(w)
    p.seed_all(17)
    torch.set_num_threads(1)
    assert lock['code']==sha(D/'model3.py') and lock['neural']==sha(d/'neural.json') and lock['choice']==sha(d/'choice.json')
    meta=j(d/'choice.json')
    assert meta['features']==r.FEATURES and meta['split']==r.split_audit() and all(sha(r.DATA/(key+'.parquet'))==v for key,v in meta['dev'].items())
    ref=j(BASE/w/'freeze.json')
    assert sha(r.DATA/(w+'.parquet'))==ref['test_sha']
    info={(z['model'],z['seed']):dict(z,file=os.path.relpath(BASE/w/z['file'],d)) for z in ref['runs'] if z['model']!=V2}
    info.update({(z['model'],z['seed']):z for z in j(d/'neural.json')['runs']})
    assert len(info)==42
    return d,build_normalization(meta),info
def get(d,n,info,name,s):
    z=info[name,s]
    file=d/z['file']
    assert sha(file)==z['sha256']
    if name in TREE:
        net=joblib.load(file)
        net.set_params(n_jobs=1)
        return net
    if name=='CatBoost':return CatBoostRegressor(thread_count=1).load_model(str(file))
    net=V3Net(n,z['config']) if name==V3 else Network(name,n,z['config'])
    net.load_state_dict(torch.load(file,weights_only=True))
    return net.eval()
def tree(net,name,x):
    if name=='CatBoost':return net.predict(x,thread_count=1)
    if name=='LightGBM':return net.booster_.predict(x,num_threads=1)
    return net.predict(x)
def run(w):
    d,n,info=init(w)
    data,_=p.rows('blind',*n,allow_test=True)
    frame=r.load('blind',allow_test=True).sort_values(['well','bit_run_start_ft','depth_bin'],ignore_index=True)
    assert set(frame.well)=={w} and np.allclose(data[1]*n[2],frame.rop_mph)
    base=frame[['well','bit_run_start_ft','depth_bin','depth_m','rop_mph']].copy()
    tensor=p.tensor_rows(data,'cpu')
    ix=torch.arange(len(frame)).split(512)
    rows=[];out=[];diagnostics=[]
    for s in SEEDS:
        net=get(d,n,info,V3,s)
        with torch.no_grad():
            times=[]
            for _ in range(4):
                t=time.perf_counter()
                pred=torch.cat([p.predictions(net,tensor,i) for i in ix]).numpy()*n[2]
                times.append(time.perf_counter()-t)
        check,g=score(net,data,n)
        assert np.allclose(check,pred,atol=.0002,rtol=.0001)
        assert np.isfinite(g).all() and np.isfinite(pred).all() and (pred>0).all() and (g>=0).all()
        a=metrics(pred,g,data,n)
        timing=np.median(times[1:])
        rows.append(dict(well=w,model=V3,seed=s,n=len(pred),train_s=info[V3,s]['train_s'],inference_s=timing,
            inference_us_row=timing*1e6/len(pred),bias_pct=100*a['bias_mph']/frame.rop_mph.mean(),**a))
        out.append(base.assign(model=V3,seed=s,prediction_mph=pred,violation=(g < -1e-6).any(1)))
        diagnostics.append(dict(well=w,seed=s,n=len(pred),minimum_rop=pred.min(),minimum_dw=g[:,0].min(),minimum_dr=g[:,1].min(),maximum_dbf=-g[:,2].min(),strict_violations=(g<0).any(1).sum()))
    def merge(f,df):
        prior=pd.read_csv(BASE/w/f,float_precision='round_trip',dtype={'well':str})
        assert prior.columns.tolist()==df.columns.tolist()
        assert len(prior)==14*len(df)
        if 'depth_m' in prior:
            for key in ['depth_m','rop_mph','depth_bin','bit_run_start_ft']:
                assert np.allclose(prior[key],np.tile(base[key].to_numpy(),42),rtol=1e-6,atol=1e-6)
        pd.concat([df,prior[prior.model!=V2]]).to_csv(d/f,index=False,compression={'method':'gzip','mtime':0,'compresslevel':1} if f.endswith('.gz') else None)
    merge('test.csv',pd.DataFrame(rows))
    merge('predictions.csv.gz',pd.concat(out))
    pd.DataFrame(diagnostics).to_csv(d/'strict.csv',index=False)
    write(d/'freeze.json',dict(test_sha=sha(r.DATA/f'{w}.parquet'),runs=list(info.values()),choice=sha(d/'choice.json')))
    print(w,pd.DataFrame(rows)[['mae_mph','rmse_mph','r2','monotonic_any_pct','bias_pct']].mean())
if __name__=='__main__':run(sys.argv[1])
