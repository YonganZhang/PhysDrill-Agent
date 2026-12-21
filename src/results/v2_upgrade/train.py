from models import *
def fit(name,seed,cfg,d,tr,val,norm,va):
    file=d/f'{name}-{seed}-{cfg}.pt'
    log=file.with_suffix('.json')
    if log.exists():
        z=j(log)
        assert sha(file)==z['sha256'] and z['code']==sha(D/'models.py')
        return z
    p.seed_all(seed)
    net=Network(name,norm,cfg).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=CONFIGS[cfg][4],fused=False)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00005)
    gen=torch.Generator().manual_seed(seed)
    best=np.inf
    start=time.perf_counter()
    for ep in range(EPOCHS):
        net.train()
        for idx in torch.randperm(len(tr[0]),generator=gen).split(512):
            idx=idx.cuda()
            yp=p.predictions(net,tr,idx)
            y=tr[1][idx]
            loss=F.huber_loss(yp,y,delta=.5) if CONFIGS[cfg][0]=='huber' else F.mse_loss(yp,y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            pred=torch.cat([p.predictions(net,val,i) for i in torch.arange(len(val[0]),device='cuda').split(1024)])
            mse=float((pred-val[1]).square().mean())
            if mse<best:
                best=mse;epoch=ep+1
                torch.save({k:t.cpu() for k,t in net.state_dict().items()},file)
    elapsed=time.perf_counter()-start
    net.cpu().load_state_dict(torch.load(file,weights_only=True))
    metric=metrics(*score(net,va,norm),va,norm)
    item=dict(model=name,seed=seed,config=cfg,file=file.name,train_s=elapsed,best_epoch=epoch,validation=metric,sha256=sha(file),code=sha(D/'models.py'))
    write(log,item)
    print(d.name,name,seed,cfg,round(elapsed,1),metric['mae_mph'],metric['rmse_mph'],flush=True)
    return item
def run(w,stage):
    d=setup(w)
    assert torch.cuda.is_available(), 'Training requires CUDA'
    p.seed_all(17)
    tr,norm=p.rows('train')
    va,_=p.rows('validation',*norm)
    dev={key:sha(r.DATA/(key+'.parquet')) for k in ('train','validation') for key in r.SPLIT[k]}
    args=(d,p.tensor_rows(tr,'cuda'),p.tensor_rows(va,'cuda'),norm,va)
    if not (d/'choice.json').exists():
        base=[metrics(*score(v1(w,s,norm),va,norm),va,norm) for s in SEEDS]
        trials=[fit(V2,17,cfg,*args) for cfg in range(len(CONFIGS))]
        def obj(row):
            return sum(row['validation'][k]/base[0][k] for k in ['mae_mph','rmse_mph'])
        cfg=min(trials,key=obj)['config']
        write(d/'choice.json',dict(test=w,split=r.split_audit(),features=r.FEATURES,dev=dev,config=cfg,configs=CONFIGS,
            v1_validation=base,trial=trials,normalization=[norm[0].tolist(),norm[1].tolist(),norm[2]],gpu=torch.cuda.get_device_name(),torch=torch.__version__))
    choice=j(d/'choice.json')
    assert choice['dev']==dev and choice['split']==r.split_audit()
    cfg=choice['config']
    selected=[fit(V2,s,cfg,*args) for s in SEEDS]
    write(d/'validation.json',dict(test=w,v1=choice['v1_validation'],v2=[q['validation'] for q in selected],selected=cfg))
    if stage=='validate':return
    # Match selected config in both ablations. Sequence baselines use shared default Huber training.
    for name in DEEP[1:]:
        for s in SEEDS:
            selected.append(fit(name,s,cfg if name in [SEQ,STATIC] else 0,*args))
    write(d/'neural.json',dict(choice=sha(d/'choice.json'),runs=selected))
    print('DONE',w)
if __name__=='__main__':run(*sys.argv[1:])
