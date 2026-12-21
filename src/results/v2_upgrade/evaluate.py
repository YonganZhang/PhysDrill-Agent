import os
from models import *
import joblib
from catboost import CatBoostRegressor
def init(w):
    d=setup(w)
    p.seed_all(17)
    torch.set_num_threads(1)
    meta=j(d/'choice.json')
    trees=j(d/'trees.json')
    assert trees['split']==meta['split']==r.split_audit()
    assert meta['features']==r.FEATURES and all(sha(r.DATA/(key+'.parquet'))==v for key,v in meta['dev'].items())
    assert trees['normalization']==meta['normalization']
    net=j(d/'neural.json')
    assert net['choice']==sha(d/'choice.json')
    info={(z['model'],z['seed']):z for z in net['runs']+trees['runs']}
    assert len(info)==27
    assert all(sha(d/z['file'])==z['sha256'] for z in info.values())
    assert all(z['code']==sha(D/'models.py') for z in net['runs'])
    for name in OLD:
        for seed in SEEDS:
            path,src,z=prior(w,seed,name)
            if name not in ['DNN','DCDNN']:assert src['normalization']==meta['normalization']
            info[name,seed]=dict(z,file=os.path.relpath(path,d),train_s=z.get('wall_s',z.get('training_s')))
    assert len(info)==42
    for a in WELLS: assert (D/a/'validation.json').exists()
    return d,build_normalization(meta),info
def get(d,n,info,name,s):
    z=info[name,s]
    file=d/z['file']
    if name in TREE:
        net=joblib.load(file)
        net.set_params(n_jobs=1)
        return net
    if name=='CatBoost':return CatBoostRegressor(thread_count=1).load_model(str(file))
    if name in ['DNN','DCDNN']:return r.Model.load_from_checkpoint(file,map_location='cpu').eval()
    net=Network(name,n,z['config']) if name in DEEP else cv.original_build(name,n)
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
    rows=[];out=[]
    for (name,s),item in info.items():
        net=get(d,n,info,name,s)
        if name in TREE+['CatBoost']:
            def f():return tree(net,name,data[0])*n[2]
        elif name in ['DNN','DCDNN']:
            scale=prior(w,s,name)[1]['target_scale_mph']
            x=r.dataset(frame,net.mean.numpy(),net.std.numpy(),scale).tensors[0]
            def f():return net(x).numpy()*scale
        else:
            def f():return torch.cat([p.predictions(net,tensor,i) for i in ix]).numpy()*n[2]
        with torch.no_grad():
            f()
            times=[]
            for _ in range(3):
                t=time.perf_counter()
                pred=f()
                times.append(time.perf_counter()-t)
        if name in TREE+['CatBoost']:
            cols=[]
            for i,step in enumerate([1.,1.,.25]):
                plus=data[0].copy()
                plus[:,i]+=step/n[1][i]
                cols.append((tree(net,name,plus)*n[2]-pred)/step*(-1 if i==2 else 1))
            grad=np.stack(cols,1)
        elif name in ['DNN','DCDNN']:
            x.requires_grad_()
            g=r.signed_gradient(net(x),x)
            grad=g.detach().numpy()*scale/net.std.numpy()[:3]
        else:
            check,grad=score(net,data,n)
            assert np.allclose(check,pred,atol=.0002,rtol=.0001)
        assert np.isfinite(pred).all() and np.isfinite(grad).all()
        a=metrics(pred,grad,data,n)
        if name in [V2,STATIC]:assert a['monotonic_any_pct']==0 and a['positive_rop_pct']==100
        rows.append(dict(well=w,model=name,seed=s,n=len(pred),train_s=item['train_s'],inference_s=np.median(times),
             inference_us_row=np.median(times)*1e6/len(pred),bias_pct=100*a['bias_mph']/frame.rop_mph.mean(),**a))
        out.append(base.assign(model=name,seed=s,prediction_mph=pred,violation=(grad < -1e-6).any(1)))
    table=pd.DataFrame(rows)
    assert table.train_s.notna().all()
    table.to_csv(d/'test.csv',index=False)
    pd.concat(out).to_csv(d/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':2})
    write(d/'freeze.json',dict(test_sha=sha(r.DATA/f'{w}.parquet'),runs=list(info.values()),choice=sha(d/'choice.json')))
    print(w,table.groupby('model')[['mae_mph','rmse_mph','r2','monotonic_any_pct','bias_pct']].mean().round(3))
if __name__=='__main__':run(sys.argv[1])
