from models import *
import joblib, lightgbm as lgb, xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
def train(w):
    d=setup(w)
    tr,n=p.rows('train')
    va,_=p.rows('validation',*n)
    runs=[]
    for s in SEEDS:
        for name in TREE:
            f=d/f'{name}-{s}.joblib'
            if f.with_suffix('.json').exists():
                item=j(f.with_suffix('.json'))
                assert sha(f)==item['sha256']
            else:
                params=dict(random_state=s,n_jobs=2)
                if name=='RF':net=RandomForestRegressor(n_estimators=180,min_samples_leaf=5,max_features=.8,**params)
                if name=='XGBoost':net=xgb.XGBRegressor(n_estimators=800,max_depth=6,learning_rate=.05,subsample=.85,colsample_bytree=.9,early_stopping_rounds=70,**params)
                if name=='LightGBM':net=lgb.LGBMRegressor(n_estimators=800,num_leaves=40,learning_rate=.05,subsample=.85,subsample_freq=1,colsample_bytree=.9,verbosity=-1,deterministic=True,force_col_wise=True,**params)
                t=time.perf_counter()
                kw=dict(eval_set=[va[:2]])
                if name=='RF':net.fit(*tr[:2])
                elif name=='XGBoost':net.fit(*tr[:2],**kw,verbose=False)
                else:net.fit(*tr[:2],**kw,callbacks=[lgb.early_stopping(70,verbose=False)])
                elapsed=time.perf_counter()-t
                joblib.dump(net,f,compress=1)
                item=dict(model=name,seed=s,train_s=elapsed,file=f.name,sha256=sha(f))
                write(f.with_suffix('.json'),item)
            print(w,name,s,item['train_s'])
            runs.append(item)
    write(d/'trees.json',dict(runs=runs,split=r.split_audit(),code=sha(Path(__file__)),normalization=[n[0].tolist(),n[1].tolist(),n[2]]))
if __name__=='__main__':train(sys.argv[1])
