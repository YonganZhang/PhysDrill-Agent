from model3 import *
P=D/'fig_packets'
def validation():
    rows=[];trials=[]
    for w in WELLS:
        d=D/w
        a=j(d/'choice.json')
        for z in j(d/'neural.json')['runs']:rows.append(dict(well=w,version='v3',seed=z['seed'],**z['validation']))
        for z in a['trial']:trials.append(dict(well=w,config=z['config'],selected=z['config']==a['config'],**z['validation']))
    pd.DataFrame(rows).to_csv(D/'validation.csv',index=False)
    pd.DataFrame(trials).to_csv(D/'trials.csv',index=False)
    pd.concat([pd.read_csv(D/w/'strict.csv') for w in WELLS]).to_csv(D/'strict.csv',index=False)
def compute_ci(w):
    raw=pd.read_csv(D/w/'predictions.csv.gz')
    original=pd.read_csv(BASE/w/'predictions.csv.gz')
    raw=pd.concat([raw,original[original.model==V2]],ignore_index=True)
    raw['err']=raw.prediction_mph-raw.rop_mph
    raw['abs']=raw.err.abs()
    raw['squared']=raw.err**2
    raw['viol']=raw.violation*100.
    raw['n']=1.
    grp=raw.groupby(['model','seed',np.floor(raw.depth_m/100)])[['abs','squared','viol','n']].sum()
    n=grp.index.get_level_values(-1).nunique()
    b=np.random.default_rng(170417).multinomial(n,np.ones(n)/n,5000)
    weights=np.vstack([np.ones(n),b])
    results={}
    for name,z in grp.groupby(level=0):
        zz=z.to_numpy().reshape(3,n,4)
        a=weights@zz
        results[name]=np.stack([(a[:,:,0]/a[:,:,3]).mean(0),np.sqrt(a[:,:,1]/a[:,:,3]).mean(0),(a[:,:,2]/a[:,:,3]).mean(0)],axis=1)
    out=[]
    for name,arr in results.items():
        for title,t in [(name,arr)]+([(V3+' minus '+name,results[V3]-arr)] if name!=V3 else []):
            for i,metric in enumerate(['mae_mph','rmse_mph','monotonic_any_pct']):
                lo,hi=np.quantile(t[1:,i],[.025,.975])
                out.append(dict(well=w,comparison=title,metric=metric,blocks=n,estimate=t[0,i],lo95=lo,hi95=hi))
    return pd.DataFrame(out)
def aggregate():
    raw=pd.concat([pd.read_csv(D/w/'test.csv',dtype={'well':str}) for w in WELLS],ignore_index=True)
    assert len(raw)==252 and not raw.duplicated(['well','model','seed']).any()
    assert set(raw.model)==(set(DEEP+TREE+OLD)-{V2})|{V3}
    keys=['mae_mph','rmse_mph','r2','monotonic_any_pct','positive_rop_pct']
    raw.insert(0,'site',np.where(raw.well.str.startswith('well'),'MSEEL','FORGE'))
    raw.to_csv(D/'test_matrix.csv',index=False)
    folds=raw.drop(columns=['seed']).groupby(['site','well','model']).mean().reset_index()
    folds.to_csv(D/'fold_means.csv',index=False)
    folds.drop(columns=['well','n']).groupby(['site','model']).mean().to_csv(D/'macro.csv')
    ci=pd.concat([compute_ci(w) for w in WELLS])
    ci[ci.comparison.str.contains(V2)].to_csv(D/'v3_vs_v2_ci.csv',index=False)
    ci=ci[~ci.comparison.str.contains(V2)]
    ci.to_csv(D/'prediction_ci.csv',index=False)
    prior=pd.read_csv(BASE/'test_matrix.csv')
    assert len(prior[prior.model!=V2])==234
    pd.testing.assert_frame_equal(raw[raw.model!=V3].reset_index(drop=True),prior[prior.model!=V2].reset_index(drop=True))

    for k in ['mae_mph','rmse_mph','monotonic_any_pct']:
        m=ci[ci.metric==k].merge(folds,left_on=['well','comparison'],right_on=['well','model'])
        assert len(m)==84 and np.allclose(m.estimate,m[k],atol=1e-4)
def assemble():
    P.mkdir(exist_ok=True)
    checks={}
    for key,dest in dict(fig2='fig2_depth_profiles',zooms='zoom_windows',tracks='fig5_vertical_tracks',jumps='fig5_transition_jumps',
        anatomy='candidate_anatomy',surface='response_surface_2d',pdp='pdp_curves',sweep='k_sweep',matched='matched_coverage_control',
        sweep_rescore='k_sweep_surrogates',risks='operational_risk',surrogates='surrogate_scores',ablation='policy_ablation').items():
        files=[D/'cache'/f'{w}_{key}.csv' for w in WELLS[:3]]
        f=pd.concat([pd.read_csv(file,float_precision='round_trip') for file in files if file.exists()],ignore_index=True)
        if key=='anatomy':assert f.groupby(['well','depth_m']).size().eq(81).all()
        if key=='pdp':assert f[f.model==V3].ice_violation_pct.eq(0).all()
        if key=='surface':assert len(f)==41*41*4*2*3*3
        if key=='matched':assert len(f)==48
        if key=='sweep':assert len(f)==54
        if key=='ablation':assert len(f)==36
        if key=='surrogates':assert len(f)==240
        if key=='zooms':assert f.selected.sum()==9
        path=P/(dest+'.csv')
        assert not f.empty and not f.columns.duplicated().any()
        f.to_csv(path,index=False)
        checks[path.name]=dict(rows=len(f),columns=list(f.columns),sha256=sha(path))
    write(P/'manifest.json',checks)
if __name__=='__main__':
    validation()
    if '--validation' not in sys.argv:aggregate();assemble()
