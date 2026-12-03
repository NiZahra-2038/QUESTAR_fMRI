# Source: QUESTAR_EmoFilm_v23_6_1_3_1_Quality_Metadata_Recovery_executed.ipynb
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
OUT=ROOT/'QRS_fMRI_Colab_Results/v23_6_1_3_1_quality_metadata_recovery'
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
from collections import defaultdict
from scipy.stats import spearmanr
import urllib.request,urllib.parse,concurrent.futures
EMO=Path(os.getenv('QRS_EMOFILM_ROOT',str(ROOT/'fMRI Research/Emo-FilM')))
PREAUDIT=ROOT/'QRS_fMRI_Colab_Results/v23_5_2_dataset_audit'
PUBLIC=pd.read_csv(PREAUDIT/'public_manifest.csv',dtype=str,keep_default_na=False)
PUBLIC=PUBLIC[PUBLIC.dataset.eq('ds004892')].copy()
COMMIT='cdf68fe448ad180a476fa2371473a1a6ed063774'
assert set(PUBLIC.commit)=={COMMIT} and not PUBLIC.path.duplicated().any()
FILMS={re.sub('[^a-z0-9]','',f.lower()):f for f in list(manifest.film.unique())+TEST}
def norm(s):return re.sub('[^a-z0-9]','',str(s).lower())
def entities(p):return dict(re.findall(r'(sub|ses|task|acq|run|echo|rec|dir)-([A-Za-z0-9]+)',Path(p).name))
def locked(p):return any(norm(f) in norm(p) for f in TEST)
def key(p):
    k=entities(p);fs={FILMS[norm(k[x])] for x in ('task','acq') if x in k and norm(k[x]) in FILMS}
    if len(fs)!=1:return None
    return (k.get('sub',''),k.get('ses',''),next(iter(fs)),k.get('run',''))
K=['viewer','session','film','run'];M={tuple(str(r[k]) for k in K):r for r in manifest.to_dict('records')};assert len(M)==319
# Only acquisition-specific functional QC and motion/confound files.
def quality(p):
    s=str(p).lower();return ('mriqc' in s or bool(re.search(r'(^|[_/.-])(fd|dvars|motion|confounds|realignment)([_/.-]|$)',s))) and s.endswith(('.json','.tsv','.tsv.gz','.csv','.txt','.par'))
def eligible(p):return quality(p) and not locked(p) and key(p) in M
PSET=set(PUBLIC.path); pub=[p for p in sorted(PSET) if eligible(p)]
bykey=defaultdict(list)
for p in pub:bykey[key(p)].append(p)
local=defaultdict(list);INV=[];ISSUES=[]
assert EMO.is_dir()
for p in EMO.rglob('*'):
    if not p.is_file():continue
    rel=p.relative_to(EMO).as_posix()
    if not eligible(rel):continue
    assert p.resolve().is_relative_to(EMO.resolve())
    k=key(rel);local[k].append(p)
    candidates=bykey[k];parts=Path(rel).parts
    exact=[x for x in candidates if tuple(Path(x).parts)==parts[-len(Path(x).parts):]]
    named=[x for x in candidates if Path(x).name==p.name]
    status='exact_path' if len(exact)==1 else 'ambiguous_exact' if exact else 'filename_key_candidate' if len(named)==1 else 'ambiguous_filename' if named else 'key_only_candidate' if candidates else 'no_public_key'
    INV.append(dict(zip(K,k))|dict(local_path=rel,status=status,exact_matches=json.dumps(exact),filename_matches=json.dumps(named),key_matches=json.dumps(candidates)))
pd.DataFrame(INV).to_csv(OUT/'audit/local_resolution.csv',index=False)
print(pd.DataFrame(INV).status.value_counts().to_string() if INV else 'No local candidates')
print('Eligible public paths:',len(pub),'eligible acquisition keys:',len(bykey))
DOWNLOAD_PUBLIC=True
MAX_BYTES=8*1024*1024
REMOTE=OUT/'official_metadata';REMOTE.mkdir(exist_ok=True)
def fetch(p):
    assert p in PSET and eligible(p)
    url='https://raw.githubusercontent.com/OpenNeuroDatasets/ds004892/'+COMMIT+'/'+urllib.parse.quote(p,safe='/')
    dest=REMOTE/Path(p);assert dest.resolve().is_relative_to(REMOTE.resolve())
    try:
        if not DOWNLOAD_PUBLIC:raise RuntimeError('public retrieval disabled')
        req=urllib.request.Request(url,headers={'User-Agent':'QUESTAR-quality-audit'})
        with urllib.request.urlopen(req,timeout=30) as response:data=response.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES:raise ValueError('metadata exceeds size limit')
        if data.startswith(b'version https://git-lfs.github.com/spec') or b'.git/annex/objects/' in data[:512] or data.startswith(b'/annex/objects/') or (data.startswith(b'../') and b'annex' in data[:512]):raise ValueError('annex/LFS pointer; content unavailable via raw endpoint')
        h=hashlib.sha256(data).hexdigest();dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert sha(dest)==h,'cached official file conflict'
        else:dest.write_bytes(data)
        assert sha(dest)==h
        matches=[str(q.relative_to(EMO)) for q in local[key(p)] if q.stat().st_size==len(data) and sha(q)==h]
        return dict(zip(K,key(p)))|dict(public_path=p,url=url,sha256=h,bytes=len(data),status='official_bytes_retrieved',local_byte_matches=json.dumps(matches),stored_path=str(dest))
    except Exception as e:return dict(zip(K,key(p)))|dict(public_path=p,url=url,status='unresolved',error=repr(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    results=[]
    for i,r in enumerate(pool.map(fetch,pub),1):
        results.append(r)
        if i%50==0:print('Public paths inspected:',i,'/',len(pub),flush=True)
R=pd.DataFrame(results,columns=list(dict.fromkeys(K+['public_path','url','sha256','bytes','status','local_byte_matches','stored_path','error'])))
R.to_csv(OUT/'audit/public_recovery.csv',index=False)
print(R.status.value_counts().to_string())
CAND=R[R.status.eq('official_bytes_retrieved')].to_dict('records')

# %% Source cell 13
SCALAR_NAMES={'fd_mean','fd_num','fd_perc','dvars_std','dvars_nstd','dvars_vstd','tsnr','aor','aqi','gcor','dummy_trs','size_t','spacing_tr'}
SC=[]; SCHEMA=[]; TEMP=[]
for r in CAND:
    try:
        p=Path(r['stored_path']); h=sha(p); assert h==r['sha256']; base={**r,'sha256':h,'local_path':str(p.relative_to(OUT))}
        if p.name.lower().endswith('.json'):
            obj=json.loads(p.read_text()); assert isinstance(obj,dict)
            SCHEMA.append({**base,'fields':json.dumps(sorted(obj)),'rows':None})
            if 'mriqc' in r['public_path'].lower() and p.name.lower().endswith('_bold.json') and '/func/' in '/'+r['public_path']:
                for col in sorted(SCALAR_NAMES & set(obj)):
                    v=obj[col]
                    if isinstance(v,(int,float)) and not isinstance(v,bool) and np.isfinite(v):SC.append({**base,'metric':col,'value':float(v)})
        elif p.name.lower().endswith(('.tsv','.tsv.gz','.csv')):
            d=pd.read_csv(p,sep=',' if p.name.endswith('.csv') else '\t')
            SCHEMA.append({**base,'fields':json.dumps(list(d.columns)),'rows':len(d)})
            for col in d.columns:
                if norm(col) in {'framewisedisplacement','fd','dvars','stddvars','dvarsstd','rmsd'}:
                    x=pd.to_numeric(d[col],errors='coerce'); TEMP.append({**base,'column':col,'rows':len(d),'finite':int(np.isfinite(x).sum()),'missing':int(x.isna().sum()),'min':x.min(),'max':x.max(),'volume_count':len(raw_index[(r['film'],r['viewer'])]['grid'])})
        else:SCHEMA.append({**base,'fields':'unparsed motion candidate','rows':None})
    except Exception as e:ISSUES.append({'path':r['public_path'],'stage':'schema','error':repr(e)})
S=pd.DataFrame(SC,columns=list(dict.fromkeys(K+['local_path','public_path','sha256','metric','value']+list(SC[0]) if SC else K+['local_path','public_path','sha256','metric','value'])))
SC_OK=[]
for k,g in S.groupby(K+['metric']):
    if g.sha256.nunique()==1:SC_OK.append(g.iloc[0].to_dict())
    else:ISSUES.append({'path':str(k),'stage':'scalar','error':'conflicting source files; excluded'})
S=pd.DataFrame(SC_OK,columns=S.columns)
S.to_csv(OUT/'audit/acquisition_quality.csv',index=False)
pd.DataFrame(SCHEMA).to_csv(OUT/'audit/quality_schemas.csv',index=False)
T=pd.DataFrame(TEMP,columns=list(TEMP[0]) if TEMP else K+['local_path','public_path','sha256','column','rows','finite','missing','min','max','volume_count'])
T.to_csv(OUT/'audit/temporal_candidates.csv',index=False)
print('MRIQC scalar acquisition counts:');print(S.groupby('metric').size().to_string());print('Temporal metric candidates:',len(T))


# %% Source cell 15
APP=OUT/'audit/approved_temporal_mappings.csv'
cols=['local_path','sha256','column','metric','units','first_volume_index','evidence_path','evidence_sha256','evidence_note','approved']
review=T.copy()
for c in cols:
    if c not in review:review[c]=''
review['approved']='no'
review.to_csv(OUT/'audit/temporal_mapping_review.csv',index=False)
if not APP.exists():pd.DataFrame(columns=cols).to_csv(APP,index=False)
approved=pd.read_csv(APP,dtype=str,keep_default_na=False)
WQ=[]; used=set()
for a in approved.to_dict('records'):
    if a['approved'].lower()!='yes':continue
    try:
        match=T[(T.local_path==a['local_path'])&(T.column==a['column'])&(T.sha256==a['sha256'])];assert len(match)==1,'candidate mismatch'
        r=match.iloc[0]; p=(OUT/a['local_path']).resolve();assert p.is_relative_to(REMOTE.resolve()) and sha(p)==a['sha256']
        ev=Path(a['evidence_path']).resolve();assert (ev.is_relative_to(OUT.resolve()) or ev.is_relative_to(EMO.resolve())) and not locked(str(ev)) and ev.is_file();assert sha(ev)==a['evidence_sha256'] and len(a['evidence_note'].strip())>=20,'mapping evidence missing'
        metric=a['metric']; units=a['units']; assert (metric,units) in {('fd','mm'),('std_dvars','unitless'),('dvars','documented_intensity_units'),('rmsd','mm')}
        assert norm(r['column']) in {'fd':{'fd','framewisedisplacement'},'std_dvars':{'stddvars','dvarsstd'},'dvars':{'dvars'},'rmsd':{'rmsd'}}[metric]
        offset=int(a['first_volume_index']); assert offset in (0,1)
        keypair=(r['film'],r['viewer']); raw=raw_index[keypair]; n=len(raw['grid'])
        d=pd.read_csv(p,sep=',' if p.name.endswith('.csv') else '\t'); x=pd.to_numeric(d[a['column']],errors='coerce').to_numpy(float)
        assert len(x)+offset==n and np.all(x[np.isfinite(x)]>=0),'invalid volume count or values'
        uid=(keypair,metric); assert uid not in used,'duplicate approved temporal metric';used.add(uid)
        v=np.full(n,np.nan);v[offset:]=x
        for j,e in enumerate(raw['ends']):
            z=v[e-13:e+1];assert len(z)==14
            if not np.isfinite(z).all():continue
            WQ.append(dict(film=keypair[0],viewer=keypair[1],sample_index=j,end_volume=int(e),metric=metric,quality_mean=float(z.mean()),quality_max=float(z.max()),fd_gt_05_fraction=float(np.mean(z>.5)) if metric=='fd' else np.nan,source_sha256=a['sha256']))
    except Exception as e:ISSUES.append({'path':a.get('local_path',''),'stage':'temporal_mapping','error':repr(e)})
Q=pd.DataFrame(WQ,columns=['film','viewer','sample_index','end_volume','metric','quality_mean','quality_max','fd_gt_05_fraction','source_sha256'])
Q.to_csv(OUT/'metrics/verified_window_quality.csv',index=False)
print('Reviewed temporal window metrics:',len(Q),'mapped acquisition/metric pairs:',len(used))


# %% Source cell 16
def rho(x,y,min_n=5):
    x=np.asarray(x,float);y=np.asarray(y,float);ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok]
    if len(x)<min_n or len(np.unique(x))<2 or len(np.unique(y))<2:return np.nan
    return float(spearmanr(x,y).statistic)
a=w.groupby(['viewer','film'],as_index=False)[signals].mean()
sj=S.merge(a,on=['viewer','film'],how='inner',validate='many_to_one');sj.to_csv(OUT/'metrics/acquisition_join.csv',index=False)
AR=[]; VR=[]
for metric,d in sj.groupby('metric'):
    for sig in signals:
        AR.append(dict(metric=metric,signal=sig,n_acquisitions=len(d),n_viewers=d.viewer.nunique(),n_films=d.film.nunique(),rho=rho(d.value,d[sig])))
        for viewer,v in d.groupby('viewer'):
            VR.append(dict(metric=metric,signal=sig,viewer=viewer,n=len(v),rho=rho(v.value,v[sig])))
pd.DataFrame(AR,columns=['metric','signal','n_acquisitions','n_viewers','n_films','rho']).to_csv(OUT/'metrics/acquisition_associations.csv',index=False)
v=pd.DataFrame(VR,columns=['metric','signal','viewer','n','rho']);v.to_csv(OUT/'metrics/within_viewer_associations.csv',index=False)
if len(v):print(v.groupby(['metric','signal']).rho.agg(['count','median']).loc[lambda z:z.index.get_level_values('signal').isin(['raw_proxy','gate','fidelity','adaptive_weight'])].to_string())
j=Q.merge(w,on=keys,how='inner',validate='many_to_one');j.to_csv(OUT/'metrics/temporal_join.csv',index=False)
TR=[]
for (metric,viewer,film),d in j.groupby(['metric','viewer','film']):
    for stat in ['quality_mean','quality_max']:
        for sig in signals:
            TR.append(dict(metric=metric,viewer=viewer,film=film,quality_stat=stat,signal=sig,n_windows=len(d),rho=rho(d[stat],d[sig],10)))
t=pd.DataFrame(TR,columns=['metric','viewer','film','quality_stat','signal','n_windows','rho']);t.to_csv(OUT/'metrics/within_acquisition_associations.csv',index=False)
tv=t.groupby(['metric','quality_stat','signal','viewer'],as_index=False).rho.median();ts=tv.groupby(['metric','quality_stat','signal']).rho.agg(['count','median']).reset_index();ts.to_csv(OUT/'metrics/temporal_viewer_balanced_summary.csv',index=False)
# Descriptive FD stratification only, predeclared threshold .5 mm per transition.
fd=j[j.metric.eq('fd')].copy();fd['stratum']=np.where(fd.quality_max>.5,'any_internal_FD_gt_0.5mm','no_internal_FD_gt_0.5mm')
strata=fd.groupby(['viewer','film','stratum'],as_index=False).agg(n_windows=('sample_index','size'),adaptive_gain=('adaptive_gain','mean'),constant_gain=('constant_gain','mean'),fidelity=('fidelity','mean'),gate=('gate','mean'))
strata.to_csv(OUT/'metrics/fd_strata.csv',index=False)
pd.DataFrame(ISSUES,columns=['path','stage','error']).to_csv(OUT/'audit/issues.csv',index=False)
summary=dict(status='QUALITY_RECOVERY_COMPLETE_REVIEW_REQUIRED' if len(S) else 'NO_VERIFIED_SCALAR_METADATA_RECOVERED',benchmark_hash=BENCH_HASH,public_commit=COMMIT,verified_acquisitions=319,verified_artifacts=440,unique_windows=len(w),prior_replay_checks=len(replay),public_candidates=len(pub),public_recovered=len(CAND),local_candidates=len(INV),scalar_acquisitions=int(S[K].drop_duplicates().shape[0]),scalar_metrics=S.groupby('metric').size().to_dict(),temporal_candidates=len(T),aligned_window_metric_records=len(Q),aligned_unique_windows=int(Q[keys].drop_duplicates().shape[0]),issues=len(ISSUES),training_performed=False,inference_performed=False,reserved_values_opened=False,real_artifact_detection_established=False)
assert all(sha(Path(p))==h for p,h in input_hashes.items()),'prior inputs changed during audit'
atomic_json(OUT/'reports/summary.json',summary);print(json.dumps(summary,indent=2))
print('Acquisition-level correlations are descriptive, not proof of artifact detection. No temporal mapping is automatically approved.')
