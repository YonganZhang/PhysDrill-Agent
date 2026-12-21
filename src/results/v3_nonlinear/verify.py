from model3 import *
from scipy.stats import spearmanr
P=D/'fig_packets'
read=lambda f:pd.read_csv(f,float_precision='round_trip')
def verify():
    means=read(D/'fold_means.csv')
    out=[];ens=[];checks={}
    for w in WELLS:
        d=D/w
        freeze=j(d/'freeze.json')
        assert len(freeze['runs'])==42
        assert all(sha(d/run['file'])==run['sha256'] for run in freeze['runs'])
        assert freeze['choice']==sha(d/'choice.json')==j(D/'selection.json')[w]['choice']
        raw=read(d/'predictions.csv.gz')
        assert len(raw)==len(raw.drop_duplicates(['model','seed','bit_run_start_ft','depth_bin']))
        for name,f in raw.groupby('model'):
            arr=f.sort_values(['seed','bit_run_start_ft','depth_bin']).prediction_mph.to_numpy().reshape(3,-1)
            b=f[f.seed==17].sort_values(['bit_run_start_ft','depth_bin'])
            y=b.rop_mph.to_numpy()
            yp=arr.mean(0)
            diff=yp-y
            sd=arr.std(0,ddof=1)
            err=abs(diff)
            ens.append(dict(well=w,model=name,n=len(y),mae_mph=err.mean(),rmse_mph=np.sqrt(np.mean(diff**2)),
                     r2=1-np.mean(diff**2)/np.var(y),mean_mph=yp.mean(),observed_mph=y.mean(),bias_pct=100*diff.mean()/y.mean()))
            if name in [V3,'PhysDrill-Transformer']:
                quintiles=np.array_split(sd.argsort(kind='stable'),5)
                out.append(dict(well=w,model=name,n=len(y),mae_mph=err.mean(),rho=spearmanr(sd,err).statistic,
                       mean_sd_mph=sd.mean(),cover1_pct=100*np.mean(err<=sd),cover2_pct=100*np.mean(err<=2*sd),
                       **{f'q{k}_mae_mph':err[ix].mean() for k,ix in enumerate(quintiles,1)}))
        checks[w]={'rows':len(raw)//42,'verified_models':42,'test_hash':freeze['test_sha']}
    pd.DataFrame(out).to_csv(D/'uncertainty.csv',index=False)
    pd.DataFrame(ens).to_csv(D/'ensemble.csv',index=False)
    assert len(means)==84
    for m in (V3,STATIC):
        part=means[means.model==m]
        assert (part.monotonic_any_pct==0).all() and (part.positive_rop_pct==100).all()
    for name,m in j(P/'manifest.json').items():
        assert sha(P/name)==m['sha256']
    ab=read(P/'policy_ablation.csv')
    scores=read(P/'surrogate_scores.csv')
    sy=read(P/'k_sweep.csv')
    ks=read(P/'k_sweep_surrogates.csv')
    assert len(ks)==216
    for tag,k in [('full',1.),('no_uncertainty',0.)]:
        v=ks[ks.k==k].merge(scores[scores.policy==tag],on=['well','model','scope'])
        assert len(v)==24
        for key in ['rop_loss_pct','bmse_spike50_pct','rop_change_pct','bmse_change_pct','nonpositive_pct']:
            assert np.allclose(v[key+'_x'],v[key+'_y'],equal_nan=True)
    tr=read(P/'fig5_vertical_tracks.csv')
    profile=read(P/'fig2_depth_profiles.csv')
    for w in WELLS[:3]:
        f=tr[tr.well==w]
        ma=f[f.policy=='full'].recommended.to_numpy()
        assert len(f)==len(ma)*7
        assert len(ma)==sy[sy.well==w].total.iloc[0]
        assert np.array_equal(f[f.policy=='field'].full_mask,ma)
        t=ab[(ab.well==w)&(ab.policy=='full')]
        assert t.accepted.eq(ma.sum()).all()
        assert np.allclose(t.coverage_pct,ma.mean()*100)
        assert t[t.scope=='accepted'].common_fail_pct.eq(0).all()
        for tag,k in [('full',1.),('no_uncertainty',0.)]:
            aa=ab[(ab.well==w)&(ab.policy==tag)].sort_values('scope')
            ss=sy[(sy.well==w)&(sy.k==k)].sort_values('scope')
            for key in ['rop_mph_pct','bmse_mpa_pct','bmse_per_rop_pct','cat_rop_loss_pct','common_fail_pct','jump99_pct','md95_pct']:
                assert np.allclose(aa[key],ss[key],equal_nan=True)
        # Logged no-writeback controls reproduce point ensemble predictions (same raw rows).
        z=read(D/'cache'/f'{w}_no_writeback.csv.gz')
        pf=profile[profile.well==w].copy()
        pf['meter']=np.floor(pf.depth_m)
        pf=pf.drop_duplicates(['segment','meter'])
        assert np.allclose(z.depth_m,pf.depth_m)
        diff=abs(z.paired_ref_rop_mph.to_numpy()-pf.phys_mean_mph.to_numpy())
        assert diff.max()<.01,(w,diff.max())
        checks[w].update(meters=len(ma),recommendations=int(ma.sum()),max_no_writeback_delta=float(diff.max()))
        for _,a in ab[ab.well==w].iterrows():
            b=scores[(scores.well==w)&(scores.model=='CatBoost')&(scores.policy==a.policy)&(scores.scope==a.scope)].iloc[0]
            for key in ['rop_loss_pct','bmse_spike50_pct','nonpositive_pct']:
                assert np.isclose(b[key],a['cat_'+key],equal_nan=True)
    write(D/'verification.json',checks)
    print('PASS',checks)
if __name__=='__main__':verify()
