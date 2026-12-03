# Source: QUESTAR_EmoFilm_v23_6_1_3_2_Statistical_Artifact_Utility_Audit_executed.ipynb
# Converted from executed notebook; cell outputs omitted. Run as a script.

# %% Source cell 1
import os,sys,json,hashlib,itertools,time,re,gc,random
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
# Set QRS_ROOT to the local artifact workspace before running.
ROOT=Path(os.getenv('QRS_ROOT',os.getcwd()))
SOURCE=Path(os.getenv('QUESTAR_V2353_OUT',str(ROOT/'QRS_fMRI_Colab_Results/v23_5_3_expanded_preparation')))
BENCH_OUT=Path(os.getenv('QUESTAR_V2361_R1_OUT',str(ROOT/'QRS_fMRI_Colab_Results/v23_6_1_R1_verified_repair')))
PREVIOUS=ROOT/'QRS_fMRI_Colab_Results/v23_6_1_3_independent_artifact_quality'
RECOVERY=ROOT/'QRS_fMRI_Colab_Results/v23_6_1_3_1_quality_metadata_recovery'
OUT=ROOT/'QRS_fMRI_Colab_Results/v23_6_1_3_2_statistical_artifact_utility'
assert OUT.resolve()!=PREVIOUS.resolve()
assert OUT.resolve() not in (SOURCE.resolve(),BENCH_OUT.resolve())
RESTORE_MISSING=False # Set True only to restore missing verified artifacts from recovery.
REPLAY_CORRUPTIONS=False
REPLAY_ATOL=2e-5
for d in ['audit','models','metrics','reports','folds']: (OUT/d).mkdir(parents=True,exist_ok=True)
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:',DEVICE,'Output:',OUT)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def atomic_json(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,default=lambda z:z.item() if isinstance(z,np.generic) else (_ for _ in ()).throw(TypeError(type(z).__name__))));os.replace(tmp,p)
protocol=json.loads((SOURCE/'protocol.json').read_text());assert digest(protocol['config'])==protocol['sha256']
summary_source=json.loads((SOURCE/'reports/dataset_preparation_summary.json').read_text());assert summary_source['protocol_hash']==protocol['sha256']
assert summary_source['verified_acquisitions']==319 and summary_source['compat_windows']==25520
assert not summary_source['reserved_values_opened'] and not summary_source['training_performed']
manifest_path=SOURCE/'audit/feature_manifest.csv'
manifest=pd.read_csv(manifest_path,dtype={'viewer':str,'film':str,'session':str,'run':str},keep_default_na=False)
manifest=manifest.loc[manifest['status'].eq('verified')].sort_values(['film','viewer']).reset_index(drop=True)
TEST=['BetweenViewings','Spaceman','ToClaireFromSonny']
assert len(manifest)==319 and not manifest.duplicated(['viewer','film']).any()
assert not set(manifest['film'])&set(TEST)
assert manifest['viewer'].nunique()==29 and manifest['film'].nunique()==11
assert set(manifest['compat_windows'].astype(int))=={80}
assert protocol['config']['window']==15 and protocol['config']['lag_s']==5. and protocol['config']['grid']==[4,4,3]
CFG=dict(version='23.6.1',window=15,lag_s=5.,max_windows_per_run=80,split_seed=177,film_split_seed=178,alphas=[1.,10.,100.],epochs=6,seeds=[1930,1947,2903],batch_size=128,learning_rate=.0008,weight_decay=.01,quality_quantile=.9,variants=['questar_sparse_proxy','without_sparse_mask','without_gate','without_position','without_attention_pool','direct_regression'],training_corruption_seeds=[31001,31002,31003,31004,31005,31006],validation_corruption_seeds=[41001],evaluation_corruption_seeds=[51001,51002,51003,51004,51005])
ROB=dict(levels={'gaussian':[.1,.25,.5,1.], 'spikes':[1.,2.,4.,8.], 'dropout':[.05,.1,.2,.4], 'discontinuity':[1,2,4,6]},spike_fraction=.01,discontinuity_fraction=.05)
SOURCE_CFG_HASH=digest({'preparation':protocol['sha256'],'manifest':sha(manifest_path),'config':CFG,'robustness':ROB})
print('[PASS] source protocol and 319 verified acquisition records',SOURCE_CFG_HASH)


# %% Source cell 2
SEQ=[];raw_index={};verified_hashes=[]
for row in manifest.to_dict('records'):
    p=Path(row['cache_path']); p=SOURCE/'cache'/p.name
    assert p.is_file() and p.resolve().is_relative_to((SOURCE/'cache').resolve())
    assert sha(p)==row['cache_sha256'],p
    with np.load(p,allow_pickle=False) as a:
        g=a['grid'];idx=a['compat_indices'];ends=a['anchor'][idx];t=a['target_seconds'][idx];y=a['y'][idx]
        tr=float(a['tr']);on=float(a['onset']);dur=float(a['duration'])
        assert hashlib.sha256(g.tobytes()).hexdigest()==row['grid_sha256']
        assert g.ndim==2 and g.shape[1]==48 and np.isfinite(g).all()
        assert len(idx)==len(ends)==len(t)==len(y)==80 and np.all(np.diff(ends)>0)
        assert np.isfinite(y).all() and np.isfinite(t).all() and ends.min()>=14 and ends.max()<len(g)
        np.testing.assert_allclose(t,ends*tr-on-5.,atol=1e-4,rtol=0)
        assert np.array_equal(idx,np.unique(np.linspace(0,len(a['anchor'])-1,80).astype(int)))
    key=(row['film'],row['viewer']);raw_index[key]=dict(grid=g,ends=ends,time=t,y=y)
    w=np.stack([g[e-14:e+1] for e in ends]).astype('float32')
    q=np.abs(np.diff(w,axis=1)).mean((1,2))
    SEQ.append(dict(film=key[0],viewer=key[1],y=y,time=t,windows=w,quality=q))
    verified_hashes.append(dict(film=key[0],viewer=key[1],cache_sha256=row['cache_sha256'],windows=len(y)))
assert len(SEQ)==319 and sum(len(r['y']) for r in SEQ)==25520
pd.DataFrame(verified_hashes).to_csv(OUT/'audit/cache_verification.csv',index=False)
SEQ_INDEX={(r['film'],r['viewer']):r for r in SEQ}
print('[PASS] cache hashes, anchors and 25,520 windows')


# %% Source cell 3
def build_folds(seq):
    viewers=sorted({r['viewer'] for r in seq});films=sorted({r['film'] for r in seq})
    assert len(viewers)==29 and len(films)==11
    vg=[a.tolist() for a in np.array_split(np.random.default_rng(CFG['split_seed']).permutation(viewers),5)]
    fg=[a.tolist() for a in np.array_split(np.random.default_rng(CFG['film_split_seed']).permutation(films),4)]
    folds=[];audit=[]
    for i in range(5):
        vs={'evaluation':set(vg[i]),'validation':set(vg[(i+1)%5])};vs['train']=set(viewers)-vs['evaluation']-vs['validation']
        for j in range(4):
            fs={'evaluation':set(fg[j]),'validation':set(fg[(j+1)%4])};fs['train']=set(films)-fs['evaluation']-fs['validation']
            fid=f'p{i+1}_f{j+1}'
            roles={k:[r for r in seq if r['viewer'] in vs[k] and r['film'] in fs[k]] for k in vs}
            for a,b in itertools.combinations(vs,2):assert vs[a].isdisjoint(vs[b]) and fs[a].isdisjoint(fs[b])
            for k,rr in roles.items():
                assert len(rr)==len(vs[k])*len(fs[k])
                audit.extend(dict(fold=fid,role=k,viewer=r['viewer'],film=r['film']) for r in rr)
            folds.append(dict(id=fid,roles=roles))
    a=pd.DataFrame(audit);e=a[a['role'].eq('evaluation')]
    assert len(folds)==20 and len(e)==319 and not e.duplicated(['viewer','film']).any()
    assert set(zip(e['viewer'],e['film']))==set((r['viewer'],r['film']) for r in seq)
    return folds,audit,vg,fg
FOLDS,roles_audit,GROUPS,FILM_GROUPS=build_folds(SEQ)
audit=pd.DataFrame(roles_audit);audit.to_csv(OUT/'audit/expanded_fold_assignments.csv',index=False)
print('Participant groups',GROUPS,'Film groups',FILM_GROUPS)
print(audit.groupby(['fold','role']).size().unstack().to_string())


# %% Source cell 4
def time_feat(t):
 z=np.asarray(t,dtype=np.float64)/600.0
 return np.column_stack([np.ones(len(z)),z,z*z,np.sin(2*np.pi*z),np.cos(2*np.pi*z),np.sin(4*np.pi*z),np.cos(4*np.pi*z)])
def rows_for(fold,role):return [SEQ_INDEX[(r['film'],r['viewer'])] for r in fold['roles'][role]]
def flat_pack(rows):
 return np.concatenate([r['windows'] for r in rows]),np.concatenate([r['y'] for r in rows]),np.concatenate([time_feat(r['time']) for r in rows]),np.concatenate([r['quality'] for r in rows])
def run_mae(rows,p):
 at=0;out=[]
 for r in rows:
  n=len(r['y']);out.append(float(np.mean(np.abs(r['y']-p[at:at+n]))));at+=n
 assert at==len(p)
 return float(np.mean(out))


# %% Source cell 5
COMPARATORS=['bolt_inspired','tsception_adapted','heat_alignment_adapted','dfc_gcnn_adapted','cnn_lstm_adapted']

# %% Source cell 6
BETAS=[0.,.1,.25,.5,.75,1.]
CAL=dict(version='23.3',source_hash=SOURCE_CFG_HASH,training_seeds=[61001,61002],validation_seed=62001,evaluation_seeds=CFG['evaluation_corruption_seeds'],betas=BETAS,ridge_alpha=10.,clean_mae_tolerance=.001,min_validation_gain=.0001,selection='half clean MAE plus half mean corrupted MAE; beta zero default; no evaluation tuning',scope='exploratory development only')
CAL_HASH=hashlib.sha256(json.dumps(CAL,sort_keys=True).encode()).hexdigest()
(OUT/'audit/calibration_protocol.json').write_text(json.dumps(dict(config=CAL,sha256=CAL_HASH),indent=2))
print('[PASS] calibration policy locked',CAL_HASH)


# %% Source cell 7
BENCH=dict(version='23.6.1',source_hash=SOURCE_CFG_HASH,calibration_hash=CAL_HASH,models=['questar_original','questar_adaptive','questar_constant',*COMPARATORS,'time_only','bold_time_ridge'],epochs=CFG['epochs'],seeds=CFG['seeds'],groups=GROUPS,film_groups=FILM_GROUPS,fold_assignments=roles_audit,selection='equal clean and corrupted validation MAE; no Ridge fallback',heat_domain_loss=.05,bold_ridge_alphas=CFG['alphas'],scope='319 acquisition expanded development cross-validation; no independent external test; reserved films excluded',source_manifest_sha256=sha(manifest_path))
BENCH_HASH=hashlib.sha256(json.dumps(BENCH,sort_keys=True).encode()).hexdigest()
(OUT/'audit/benchmark_protocol.json').write_text(json.dumps(dict(config=BENCH,sha256=BENCH_HASH),indent=2))


# %% Source cell 8
import shutil
original_protocol=json.loads((BENCH_OUT/'audit/benchmark_protocol.json').read_text())
assert original_protocol['sha256']==BENCH_HASH and original_protocol['config']==BENCH
MODEL_NAMES=['questar_original',*COMPARATORS]
RECORDS={}; PATHS={}; integrity=[]; plans=[]
for fold in FOLDS:
    fid=fold['id']; active=BENCH_OUT/'folds'/f'{fid}.json'
    assert active.is_file(), active
    candidates=[active]
    valid=[]
    expected={f'{fid}_bold_time_ridge.npz'}|{f'{fid}_{seed}_{name}.pt' for seed in CFG['seeds'] for name in MODEL_NAMES}|{f'{fid}_{seed}_calibration.json' for seed in CFG['seeds']}
    for path in candidates:
        try:
            rec=json.loads(path.read_text()); assert rec['protocol_hash']==BENCH_HASH
            assert set(rec['artifact_hashes'])==expected and len(expected)==22
            ev=rows_for(fold,'evaluation'); assert len(rec['RESULTS'])==len(ev)*3*81*10 and len(rec['PREDS'])==len(ev)*3*80*10
            assert len(rec['FITS'])==18 and len(rec['MANIFEST'])==3
            assert {(int(f['seed']),f['model']) for f in rec['FITS']}==set(itertools.product(CFG['seeds'],MODEL_NAMES))
            assert {int(x['seed']) for x in rec['MANIFEST']}==set(CFG['seeds'])
            paths={}
            for name,h in rec['artifact_hashes'].items():
                dst=BENCH_OUT/'models'/name
                src=dst
                assert src.is_file() and sha(src)==h, name
                paths[name]=src
            for f in rec['FITS']:
                assert f['sha256']==rec['artifact_hashes'][f"{fid}_{f['seed']}_{f['model']}.pt"]
            for c in rec['MANIFEST']:
                seed=c['seed']; assert c==json.loads(paths[f'{fid}_{seed}_calibration.json'].read_text())
                assert c['protocol_hash']==BENCH_HASH and c['source_sha256']==rec['artifact_hashes'][f'{fid}_{seed}_questar_original.pt']
            valid.append((path,rec,paths))
        except Exception as e:
            print('[REJECT]',path,repr(e)); raise
    assert valid, f'No verified record for {fid}; inspect source files before proceeding'
    assert len({sha(v[0]) for v in valid})==1, f'Conflicting valid records for {fid}'
    path,rec,paths=valid[0]; RECORDS[fid]=rec; PATHS.update(paths)
    for name,src in paths.items():
        dst=BENCH_OUT/'models'/name
        integrity.append(dict(fold=fid,artifact=name,sha256=rec['artifact_hashes'][name],source=str(src),active=dst.exists()))
        if not dst.exists():plans.append((src,dst,rec['artifact_hashes'][name]))
    if not active.exists():plans.append((path,active,sha(path)))
    print('[PASS]',fid,'22 artifacts', 'active' if path==active else 'recovery')
assert len(RECORDS)==20 and len(integrity)==440
pd.DataFrame(integrity).to_csv(OUT/'audit/artifact_integrity.csv',index=False)
print('Verified artifacts: 440; missing active files:',len(plans))
if RESTORE_MISSING:
    for src,dst,h in plans:
        assert sha(src)==h
        if not dst.exists():
            with src.open('rb') as a,dst.open('xb') as b:shutil.copyfileobj(a,b)
        assert sha(dst)==h,dst
    print('[PASS] Restoration verified')
else: print('Read-only mode: no source files written')


# %% Source cell 10
keys=['viewer','film','sample_index','end_volume']
prev=json.loads((PREVIOUS/'reports/summary.json').read_text())
assert prev['benchmark_hash']==BENCH_HASH and prev['unique_windows']==25520 and prev['replayed_predictions']==3828 and prev['verified_artifacts']==440
assert prev['max_replay_delta']<=REPLAY_ATOL and not prev['reserved_values_opened']
inputs=[PREVIOUS/'metrics'/f for f in ['window_signals.csv','window_signals_by_seed.csv.gz','clean_replay.csv']]
input_hashes={str(p):sha(p) for p in inputs}
w=pd.read_csv(inputs[0],dtype={'viewer':str,'film':str}); ws=pd.read_csv(inputs[1],dtype={'viewer':str,'film':str}); replay=pd.read_csv(inputs[2])
assert len(w)==25520 and len(ws)==76560 and len(replay)==3828
assert not w.duplicated(keys).any() and not ws.duplicated(keys+['seed']).any()
assert ws.groupby(keys).seed.apply(lambda x:set(x)==set(CFG['seeds'])).all()
assert np.isfinite(replay.max_delta).all() and replay.max_delta.max()<=REPLAY_ATOL
signals=[col for col in w if col not in keys]
assert np.isfinite(w[signals]).all().all() and np.isfinite(ws[signals]).all().all()
mean=ws.groupby(keys,as_index=False)[signals].mean().merge(w,on=keys,suffixes=('_a','_b'),validate='one_to_one');assert len(mean)==25520
for col in signals:np.testing.assert_allclose(mean[col+'_a'],mean[col+'_b'],atol=1e-7,rtol=1e-7)
for (film,viewer),d in w.groupby(['film','viewer']):
    raw=raw_index[(film,viewer)];d=d.sort_values('sample_index');assert list(d.sample_index)==list(range(80))
    np.testing.assert_array_equal(d.end_volume,raw['ends']);np.testing.assert_allclose(d.raw_proxy,SEQ_INDEX[(film,viewer)]['quality'],atol=1e-6,rtol=1e-6)
assert set(zip(w.film,w.viewer))==set(raw_index)
for fid,rec in RECORDS.items():
    saved=pd.DataFrame(rec['PREDS']);sub=ws[ws.fold.eq(fid)]
    for model,col in [('questar_original','original_error'),('questar_constant','constant_error'),('questar_adaptive','adaptive_error'),('time_only','time_error')]:
        d=saved[saved.model.eq(model)].merge(sub,on=keys+['seed'],validate='one_to_one');assert len(d)==len(sub)
        np.testing.assert_allclose(abs(d.target-d.prediction),d[col],atol=REPLAY_ATOL,rtol=0)
for col in ['gate','fidelity','adaptive_weight','constant_weight']:assert ws[col].between(0,1).all()
np.testing.assert_allclose(ws.gate,1-.5/(1+np.exp(-2*(ws.normalized_proxy-1))),atol=1e-6,rtol=0)
for pol in ['adaptive','constant']:np.testing.assert_allclose(ws[pol+'_gain'],ws.time_error-ws[pol+'_error'],atol=1e-6,rtol=0)
atomic_json(OUT/'audit/reused_signal_provenance.json',dict(hashes_observed_now=input_hashes,historical_hash_available=False,errors_and_anchors_crosschecked=True,fidelity_independently_recomputed=False))
print('[PASS] 25,520 windows and 76,560 seed records cross-checked; no inference')

# %% Source cell 12
from scipy.stats import rankdata, spearmanr, binomtest
from collections import defaultdict
REC_SUM=json.loads((RECOVERY/'reports/summary.json').read_text())
assert REC_SUM['benchmark_hash']==BENCH_HASH and REC_SUM['scalar_acquisitions']==319
assert not REC_SUM['reserved_values_opened']
K=['viewer','session','film','run']
M=manifest[K].astype(str)
quality_path=RECOVERY/'audit/acquisition_quality.csv'
recovery_path=RECOVERY/'audit/public_recovery.csv'
S=pd.read_csv(quality_path,dtype=str,keep_default_na=False)
R=pd.read_csv(recovery_path,dtype=str,keep_default_na=False)
assert not S.duplicated(K+['metric']).any()
assert set(map(tuple,S[K].values))==set(map(tuple,M.values))
assert not set(S.film)&set(TEST)
assert REC_SUM['public_commit']=='cdf68fe448ad180a476fa2371473a1a6ed063774'
public_path=ROOT/'QRS_fMRI_Colab_Results/v23_5_2_dataset_audit/public_manifest.csv'
P=pd.read_csv(public_path,dtype=str,keep_default_na=False)
P=P[P.dataset.eq('ds004892')];assert set(P.commit)=={REC_SUM['public_commit']}
PSET=set(P.path)
rr=R[R.status.eq('official_bytes_retrieved')].set_index('public_path',verify_integrity=True)
for path,g in S.groupby('public_path'):
    assert path in PSET and path in rr.index and 'mriqc' in path.lower() and path.endswith('_bold.json')
    p=RECOVERY/'official_metadata'/path
    assert p.resolve().is_relative_to((RECOVERY/'official_metadata').resolve())
    h=sha(p); assert set(g.sha256)=={h} and rr.loc[path,'sha256']==h
    for k in K: assert set(g[k])=={rr.loc[path,k]}
    obj=json.loads(p.read_text())
    for row in g.itertuples(): assert np.isclose(float(row.value),float(obj[row.metric]),rtol=0,atol=1e-12)
S['value']=pd.to_numeric(S.value,errors='raise');assert np.isfinite(S.value).all()
Q=S.pivot(index=['viewer','film'],columns='metric',values='value').reset_index()
assert len(Q)==319 and Q.shape[1]==15 and Q.notna().all().all()
A=w.groupby(['viewer','film'],as_index=False)[signals].mean().merge(Q,on=['viewer','film'],validate='one_to_one')
assert len(A)==319 and A.groupby('viewer').film.nunique().eq(11).all()
assert A.groupby('film').viewer.nunique().eq(29).all()
A['adaptive_vs_constant']=A.constant_error-A.adaptive_error
A['original_gain']=A.time_error-A.original_error
A['constant_vs_original']=A.original_error-A.constant_error
A['adaptive_vs_original']=A.original_error-A.adaptive_error
for pol in ['constant','adaptive','original']:
    np.testing.assert_allclose(A[pol+'_gain'],A.time_error-A[pol+'_error'],atol=2e-6,rtol=0)
A.to_csv(OUT/'metrics/acquisition_analysis.csv',index=False)
for p in [quality_path,recovery_path,public_path,RECOVERY/'reports/summary.json']:
    input_hashes[str(p)]=sha(p)
print('[PASS] 319 acquisitions, 13 MRIQC fields and paired errors reverified')
print(A[['fd_mean','fd_perc','tsnr','adaptive_vs_constant']].describe().to_string())

# %% Source cell 14
N_BOOT=5000
BOOT_SEED=236132
VIEWERS=sorted(A.viewer.unique()); FILMS=sorted(A.film.unique())
NV=len(VIEWERS); NF=len(FILMS)
assert (NV,NF)==(29,11)
RNG=np.random.default_rng(BOOT_SEED)
DRAW=RNG.integers(0,NV,size=(N_BOOT,NV))
QUALITY=['fd_mean','fd_num','fd_perc','dvars_std','dvars_nstd','dvars_vstd','tsnr','aor','aqi','gcor']
MECHANISM=['raw_proxy','normalized_proxy','gate','fidelity','adaptive_weight','constant_weight']
UTILITY=['original_gain','constant_gain','adaptive_gain','adaptive_vs_constant','constant_vs_original','adaptive_vs_original','time_error','original_error','constant_error','adaptive_error']
assert set(QUALITY+MECHANISM+UTILITY)<=set(A)
def matrix(col):
    a=A.pivot(index='viewer',columns='film',values=col).reindex(index=VIEWERS,columns=FILMS).to_numpy(float)
    assert a.shape==(NV,NF) and np.isfinite(a).all(),col
    return a
def ranks(a): return rankdata(a.ravel()).reshape(a.shape)
def demean(a): return a-a.mean(axis=-1,keepdims=True)-a.mean(axis=-2,keepdims=True)+a.mean(axis=(-2,-1),keepdims=True)
def corr(x,y):
    num=(x*y).sum(axis=(-2,-1)); den=np.sqrt((x*x).sum(axis=(-2,-1))*(y*y).sum(axis=(-2,-1)))
    return np.divide(num,den,out=np.full_like(num,np.nan,dtype=float),where=den>0)
def summarize(point,boots):
    b=np.asarray(boots); b=b[np.isfinite(b)]
    if not np.isfinite(point) or len(b)<N_BOOT*.9:return dict(estimate=point,ci_low=np.nan,ci_high=np.nan,p_boot=np.nan,valid_draws=len(b))
    low,high=np.quantile(b,[.025,.975]); p=(1+np.sum(np.abs(b-point)>=abs(point)))/(len(b)+1)
    return dict(estimate=float(point),ci_low=float(low),ci_high=float(high),p_boot=float(p),valid_draws=len(b))
def bh(p):
    p=np.asarray(p,float); out=np.full_like(p,np.nan); ix=np.flatnonzero(np.isfinite(p)); ix=ix[np.argsort(p[ix])]
    if len(ix):out[ix]=np.minimum(1,np.minimum.accumulate((p[ix]*len(ix)/np.arange(1,len(ix)+1))[::-1])[::-1])
    return out
def adjust(frame,groups):
    frame=frame.copy();frame['q_bh']=frame.groupby(groups,dropna=False)['p_boot'].transform(bh);return frame
# Synthetic invariants: additive participant/film effects vanish, positive linear ranks correlate exactly.
z=np.arange(29)[:,None]+np.arange(11)[None,:];assert np.max(abs(demean(z)))<1e-12
z=np.random.default_rng(42).normal(size=(29,11));assert np.isclose(corr(demean(z),demean(2*z)),1)
assert np.allclose(bh([.01,.04,.03]),[.03,.04,.04])
print('[PASS] Statistical helper checks')


# %% Source cell 15
ASSOC=[]; IND=[]
for metric in QUALITY:
    x=matrix(metric); X=ranks(x)
    for sig in MECHANISM+UTILITY:
        y=matrix(sig); Y=ranks(y)
        r=np.array([spearmanr(a,b).statistic if np.ptp(a)>0 and np.ptp(b)>0 else np.nan for a,b in zip(x,y)])
        for viewer,v in zip(VIEWERS,r):IND.append(dict(metric=metric,signal=sig,viewer=viewer,rho=v))
        valid=np.isfinite(r); n=int(valid.sum()); med=float(np.median(r[valid])) if n else np.nan
        # Undefined participant correlations remain missing, not zero.
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning); bm=np.nanmedian(r[DRAW],axis=1)
        # Point and resamples remove both participant and film effects from fixed pooled ranks.
        point=corr(demean(X),demean(Y)); boot=corr(demean(X[DRAW]),demean(Y[DRAW]))
        family=('primary_mechanism' if metric=='fd_mean' and sig in ['raw_proxy','fidelity'] else 'primary_utility' if metric=='fd_mean' and sig in ['constant_gain','adaptive_gain','adaptive_vs_constant'] else 'secondary_mechanism' if sig in MECHANISM else 'secondary_utility')
        base=dict(metric=metric,signal=sig,family=family,n_viewers=NV,n_films=NF,n_acquisitions=NV*NF)
        nonzero=r[valid & (r!=0)]
        signp=binomtest(int((nonzero>0).sum()),len(nonzero),.5).pvalue if len(nonzero) else np.nan
        ASSOC.append(base|dict(method='median_within_viewer_spearman',n_valid_viewers=n,sign_test_p=signp)|summarize(med,bm))
        ASSOC.append(base|dict(method='two_way_adjusted_rank_correlation',n_valid_viewers=NV,sign_test_p=np.nan)|summarize(point,boot))
ass=adjust(pd.DataFrame(ASSOC),['method','family']);ass.to_csv(OUT/'metrics/association_inference.csv',index=False)
pd.DataFrame(IND).to_csv(OUT/'metrics/viewer_correlations.csv',index=False)
print(ass[ass.family.str.startswith('primary')].to_string(index=False))

# %% Source cell 17
B=A.sort_values(['viewer','fd_mean','film']).copy()
B['motion_rank']=B.groupby('viewer').cumcount()
B['stratum']=np.select([B.motion_rank<3,B.motion_rank<7],['low','middle'],default='high')
B.to_csv(OUT/'metrics/motion_stratum_assignments.csv',index=False)
CONTRASTS=['constant_gain','adaptive_gain','original_gain','adaptive_vs_constant','constant_vs_original','adaptive_vs_original']
PM=B.groupby(['viewer','stratum'])[CONTRASTS+['fd_mean','time_error','original_error','constant_error','adaptive_error']].mean().reset_index()
PM.to_csv(OUT/'metrics/viewer_stratum_metrics.csv',index=False)
ST=[]
for contrast in CONTRASTS:
    p=PM.pivot(index='viewer',columns='stratum',values=contrast).reindex(VIEWERS)
    for label,vec in [(s,p[s].to_numpy()) for s in ['low','middle','high']]+[('high_minus_low',(p.high-p.low).to_numpy()),('all',A.groupby('viewer')[contrast].mean().reindex(VIEWERS).to_numpy())]:
        assert np.isfinite(vec).all()
        ST.append(dict(contrast=contrast,stratum=label,n_viewers=NV,positive_viewers=int((vec>0).sum()),family='primary_utility' if contrast in ['constant_gain','adaptive_gain','adaptive_vs_constant'] else 'secondary_utility')|summarize(vec.mean(),vec[DRAW].mean(axis=1)))
st=adjust(pd.DataFrame(ST),['family']);st.to_csv(OUT/'metrics/stratum_inference.csv',index=False)
print(st[st.family.eq('primary_utility')].to_string(index=False))
print('FD strata summary (acquisition counts and mean FD):')
print(B.groupby('stratum').fd_mean.agg(['size','min','median','max']).to_string())

# %% Source cell 19
LO=[]
for film in FILMS:
    d=A[A.film.ne(film)]
    for metric,sig in [('fd_mean','raw_proxy'),('fd_mean','fidelity'),('fd_mean','adaptive_vs_constant'),('fd_mean','adaptive_gain'),('fd_mean','constant_gain')]:
        rs=[spearmanr(g[metric],g[sig]).statistic if g[metric].nunique()>1 and g[sig].nunique()>1 else np.nan for _,g in d.groupby('viewer')]
        LO.append(dict(excluded_film=film,metric=metric,signal=sig,median_viewer_rho=np.nanmedian(rs),mean_signal=d.groupby('viewer')[sig].mean().mean()))
pd.DataFrame(LO).to_csv(OUT/'metrics/leave_one_film_sensitivity.csv',index=False)
def norm(s):return re.sub('[^a-z0-9]','',str(s).lower())
filmmap={norm(f):f for f in FILMS+TEST}
valid_keys=set(map(tuple,M.values))
def path_key(path):
    e=dict(re.findall(r'(sub|ses|task|acq|run)-([A-Za-z0-9]+)',Path(path).name))
    fs={filmmap[norm(e[k])] for k in ('task','acq') if k in e and norm(e[k]) in filmmap}
    return (e.get('sub',''),e.get('ses',''),next(iter(fs)),e.get('run','')) if len(fs)==1 else None
pattern=re.compile(r'confounds?|framewise|dvars|motion|realign|mcflirt|matrices|(?:^|[_/.-])(?:fd|hmc|xfm|rmsd|mot|rp)(?:[_/.-]|$)',re.I)
T=[]
for path in sorted(PSET):
    if any(norm(f) in norm(path) for f in TEST):continue
    if not pattern.search(path):continue
    k=path_key(path)
    if k not in valid_keys:continue
    T.append(dict(zip(K,k))|dict(public_path=path,commit=REC_SUM['public_commit'],status='candidate_path_only_not_aligned'))
T=pd.DataFrame(T,columns=K+['public_path','commit','status']);T.to_csv(OUT/'audit/temporal_metadata_inventory.csv',index=False)
print('Eligible candidate motion-related public paths:',len(T))
if len(T):print(T.head(20).to_string(index=False))
assert all(sha(Path(p))==h for p,h in input_hashes.items())
summary=dict(status='STATISTICAL_AUDIT_COMPLETE',benchmark_hash=BENCH_HASH,public_commit=REC_SUM['public_commit'],n_acquisitions=len(A),n_viewers=NV,n_films=NF,unique_windows=len(w),bootstrap_draws=N_BOOT,bootstrap_seed=BOOT_SEED,temporal_path_candidates=len(T),verified_temporal_mappings=0,training_performed=False,inference_performed=False,reserved_values_opened=False,source_hashes_observed=input_hashes,inference_scope='exploratory participant-clustered conditional on observed films and frozen model fits; no film-population or causal inference')
atomic_json(OUT/'reports/summary.json',summary)
print(json.dumps({k:v for k,v in summary.items() if k!='source_hashes_observed'},indent=2))
print('Outputs:',OUT)
